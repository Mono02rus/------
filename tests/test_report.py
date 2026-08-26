"""Расчётная записка из шаблона: что в неё обязано попасть и что нет.

Записка — конечный продукт, и проверять её надо не «сгенерировалось»,
а по содержанию: каждое автоматическое число приходит со ссылкой на
пункт, граница расчёта названа явно, ненаписанный инженером раздел
виден заглушкой, а не выпадает молча.
"""

from pathlib import Path

import pytest

from angar import loads, mass, report, run as run_mod

INPUT = "objects/2026-chelny-12x20/входные.yaml"
OBJECT_DIR = Path("objects/2026-chelny-12x20")


@pytest.fixture(scope="module")
def note() -> str:
    p = loads.read_input(INPUT)
    s, results, picked = run_mod.iterate(p)
    mr = mass.report(p, loads.dead_load(p), s)
    return report.build(OBJECT_DIR, p, s, results, picked, mr)


def test_all_sections_are_present(note):
    """Все десять разделов на месте, включая ненаписанные инженером."""
    for number in range(1, 11):
        assert f"## {number}. " in note or f"### {number}." in note or \
            f"## {number} " in note, f"нет раздела {number}"


def test_unwritten_manual_section_is_a_stub_not_a_hole(note):
    """Раздел, который инженер не написал, виден заглушкой с путём."""
    assert "Раздел не заполнен" in note
    assert "manual/01-схема.md" in note


def test_every_load_number_carries_a_source(note):
    """Разделы 2 и 4 — таблицы «величина | значение | источник».

    Пустая колонка источника означала бы число из воздуха: главное
    правило репозитория запрещает такому попадать в расчёт.
    """
    rows = [ln for ln in note.splitlines()
            if ln.startswith("|") and ln.count("|") >= 4
            and "---" not in ln and "Величина" not in ln
            and "Позиция" not in ln and "Проверка" not in ln
            and "РСН |" not in ln]
    assert rows, "таблиц в записке не нашлось"
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        if len(cells) == 3:
            assert cells[2], f"нет источника: {row}"


def test_key_norm_references_are_quoted(note):
    """Ключевые пункты видны в записке дословно, а не подразумеваются."""
    for ref in ("СП 20.13330.2016", "СП 16.13330.2017", "ГОСТ 27751-2014",
                "ГОСТ 30245-2012", "табл. К.1", "формула (10.1)"):
        assert ref in note, f"в записке нет ссылки на {ref}"


def test_snow_has_no_hidden_factor_of_0_7(note):
    """Запись про исчезнувший множитель 0,7 обязана быть в записке.

    Ровно на этом ред. 2 занизила снег в 1,43 раза; читатель записки
    должен видеть, что действующая редакция его не содержит.
    """
    assert "0,7" in note and "Изм. № 2" in note


def test_report_states_the_boundary_of_the_calculation(note):
    """Масса — не полная масса каркаса, и это сказано прямо."""
    assert "не является полной массой каркаса" in note
    assert "Прогоны" in note


def test_open_issues_are_generated_not_typed(note):
    """Оговорки собраны движком: провисшая затяжка, высота помещения, марки."""
    assert "[Не проверено]" in note
    assert "[Вывод]" in note
    assert "Затяжка провисает в РСН-5" in note
    assert "высоту помещения" in note.lower() or "Высота помещения" in note
    assert "С255" in note


def test_engineer_decisions_are_named_as_decisions(note):
    """Решения инженера из `схема:` печатаются как решения, а не как норма."""
    assert "назначена инженером" in note
    assert "принята 3 решением инженера" in note


def test_report_is_not_a_copy_of_the_log(note):
    """Записка собрана из структуры, а не из готового текста журнала.

    В `result.yaml` лежит ключ `источники` со всем логом одной строкой;
    если шаблон подхватит его, записка станет копией лога.
    """
    assert "итерация 1:" not in note
    assert "Прогон объекта" not in note


def test_manual_text_is_inserted_verbatim(tmp_path):
    """Написанный инженером раздел подставляется как есть."""
    obj = tmp_path / "объект"
    (obj / "manual").mkdir(parents=True)
    (obj / "manual" / "01-схема.md").write_text(
        "Схема принята арочной по требованию заказчика.", encoding="utf-8")
    manual = report.manual_sections(obj)
    first = next(m for m in manual if m["number"] == 1)
    assert first["text"] == "Схема принята арочной по требованию заказчика."
    assert all(m["text"] == "" for m in manual if m["number"] != 1)
