"""1C identifiers are no persons (Metobe): glued words, query parameters, lower camelCase keys.

Every name here is made up.
"""

from __future__ import annotations

import pytest

from pii_guard.detect.ner_context import guard_spans, sweep_vetoed
from pii_guard.types import EntityType, Span

E = EntityType


def _kept(text: str, value: str) -> bool:
    start = text.index(value)
    span = Span(start, start + len(value), E.PERSON, value, 0.9, "ner")
    return guard_spans(text, [span], "ru") == [span]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Обороты(&НачалоПериода, &КонецПериода, , )", "НачалоПериода"),
        ("ВЫБРАТЬ\\n\\tНачалоПериода(Т.Период, ГОД)", "НачалоПериода"),
        ("поле ВоронкаПродаж в отчёте", "ВоронкаПродаж"),
        ("Параметр &Период задан", "Период"),
        ('{"isError": false}', "isError"),
        ('{"byMetadata": true}', "byMetadata"),
    ],
)
def test_an_identifier_is_no_person(text: str, value: str) -> None:
    assert not _kept(text, value)
    start = text.index(value)
    assert sweep_vetoed(text, start, start + len(value), E.PERSON, "ru")


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Отчёт подготовил Иванов Пётр Сергеевич.", "Иванов Пётр Сергеевич"),
        ("Передай Марии Ивановой", "Марии Ивановой"),
        ("ИВАНОВ И.И., бухгалтер", "ИВАНОВ"),
        ("Встреча с Ronald McDonald", "Ronald McDonald"),
        ("Ответственный: Петрова-Водкина Анна", "Петрова-Водкина Анна"),
    ],
)
def test_a_name_stays_a_person(text: str, value: str) -> None:
    assert _kept(text, value)


def test_a_cyrillic_value_after_a_json_escape_is_swept() -> None:
    # In JSON a tab before a Cyrillic word is "\t": the lookalike fold read "tСумм" as one
    # mixed-script word and folded "С" to Latin, so the sweep missed the value there, while
    # the outbound check reads the unescaped text and refused the request.
    from pii_guard.vault import Vault

    session = Vault(b"k" * 32).session()
    session.mask("Сумм пишет", [Span(0, 4, E.PERSON, "Сумм", 0.9, "ner")], language="ru")
    escaped = '{"text": "ВЫБРАТЬ\\n\\tСумм(Х.Поле)"}'
    masked = session.mask(escaped, [], language="ru")
    assert "Сумм" not in masked
    assert session.unmasked([masked], "ru") == []
