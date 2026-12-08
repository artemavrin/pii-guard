"""Amounts in a Russian tab-separated query result are no identity numbers (Metobe, a 1C report).

No model is loaded: the backend is a fake that tags the given values. Every value is made up.
"""

from __future__ import annotations

from pii_guard.detect.ner import NerDetector, RawEntity, model_view
from pii_guard.detect.ner_numbers import cue_before
from pii_guard.types import EntityType

E = EntityType


class TagBackend:
    """Tags every occurrence of each ``(value, label)`` pair, as the model sees the text."""

    def __init__(self, tags: list[tuple[str, str]]) -> None:
        self.tags = tags

    def predict(self, text: str) -> list[RawEntity]:
        out = []
        for value, label in self.tags:
            value = model_view(value)[0]
            start = text.find(value)
            while start >= 0:
                out.append(RawEntity(label, start, start + len(value), 0.9))
                start = text.find(value, start + 1)
        return out


def detect(text: str, *tags: tuple[str, str]) -> list[tuple[EntityType, str]]:
    det = NerDetector(backend=TagBackend(list(tags)), number_checks=True)
    return [(s.entity_type, s.text) for s in det.detect(text, "ru")]


def test_the_tsv_column_header_is_the_cue() -> None:
    text = (
        '{"rowCount":3}\n'
        "Контрагент\tСуммаПродаж\n"
        "Ромашка#1\t6384125.7\n"
        "Лютик#2\t2875300\n"
        "Василёк#3\t1536844.28\n"
    )
    tags = [("6384125.7", "ID_DOCUMENT"), ("2875300", "ID_DOCUMENT"), ("1536844", "ID_DOCUMENT")]
    assert detect(text, *tags) == []
    assert cue_before(text, text.index("2875300")) is False


def test_a_tsv_identity_column_keeps_its_numbers() -> None:
    text = "Сотрудник\tПаспорт\nМария Иванова\t4510123456\n"
    assert cue_before(text, text.index("4510123456")) is True
    assert detect(text, ("4510123456", "ID_DOCUMENT")) == [(E.ID_DOCUMENT, "4510123456")]


def test_an_amount_word_in_prose_is_still_no_negative_cue() -> None:
    text = "Сумма 858761608507"
    assert cue_before(text, text.index("858761608507")) is None


def test_an_amount_with_one_decimal_is_an_amount() -> None:
    assert detect("Итог 6384125.7 за январь", ("6384125.7", "ID_DOCUMENT")) == []


def test_a_bare_number_is_no_address() -> None:
    text = "Ландыш#3\t1536844.28\nул. Ленина, 28"
    tags = [("1536844", "ADDRESS"), ("28", "ADDRESS"), ("ул. Ленина, 28", "ADDRESS")]
    assert detect(text, *tags) == [(E.ADDRESS, "ул. Ленина, 28")]


def test_an_amount_in_groups_of_three_is_no_phone() -> None:
    text = "| Колокольчик | 2 875 300,00 |\nЛандыш — 1 536 844.28 ₽\nОдуванчик: 2 875 300\n"
    tags = [("2 875 300,00", "PHONE"), ("536 844.28", "PHONE"), ("2 875 300", "PHONE")]
    assert detect(text, *tags) == []


def test_a_phone_stays_a_phone() -> None:
    phones = [
        ("телефон 916 123 456", "916 123 456"),  # a phone cue keeps groups of three
        ("+7 916 123-45-67", "+7 916 123-45-67"),
        ("8 916 123 45 67", "8 916 123 45 67"),
        ("тел. 495 123 4567", "495 123 4567"),
    ]
    for text, value in phones:
        assert detect(text, (value, "PHONE")) == [(E.PHONE, value)], text


def test_an_uncued_short_number_in_russian_prose_is_no_document() -> None:
    text = "Итоги:\nКолокольчик 2875300\nРомашка 2 875 300\nЛютик 1536844.28"
    tags = [("2875300", "ID_DOCUMENT"), ("2 875 300", "ID_DOCUMENT"), ("1536844", "BANK_ACCOUNT")]
    assert detect(text, *tags) == []


def test_russian_document_lengths_stay_masked() -> None:
    cases = [
        ("Ромашка 4510123456", "4510123456"),  # a passport: 10 digits, no cue
        ("Ромашка 751234567", "751234567"),  # a foreign passport: 9 digits
        ("паспорт 2875300", "2875300"),  # a cue keeps any length
    ]
    for text, value in cases:
        assert detect(text, (value, "ID_DOCUMENT")) == [(E.ID_DOCUMENT, value)], text


def test_a_name_before_an_amount_is_no_address() -> None:
    text = "Одуванчик 1240905.62\nг. Москва, ул. Ленина, д. 5, кв. 12"
    tags = [("Одуванчик 1240905.62", "ADDRESS"), ("г. Москва, ул. Ленина, д. 5, кв. 12", "ADDRESS")]
    assert detect(text, *tags) == [(E.ADDRESS, "г. Москва, ул. Ленина, д. 5, кв. 12")]
