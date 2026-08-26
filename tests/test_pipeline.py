"""Прогон всех РСН: обвязка обязана донести до схемы то, что записано
в сочетании, и ничего не потерять по дороге.

Тест существует из-за конкретной ошибки: `run_all` искал в сочетании
только загружение `С1`, и РСН-2 — «Момент от одностороннего снега» —
считалась по одной постоянной нагрузке. Ошибка была тихой: результат
на месте, имя РСН на месте, все прочие тесты зелёные, а момент в арке
занижен на 20 % и поперечная сила на 34 %. Поэтому здесь сверяется не
«прогон не упал», а совпадение с прямым вызовом `run_case`.
"""

import pytest

from angar import frame, loads, norms, pipeline

INPUT = "objects/2026-chelny-12x20/входные.yaml"


@pytest.fixture(scope="module")
def chelny():
    p = loads.read_input(INPUT)
    s = frame.Sections(chord=norms.find_profile(80, 80, 4),
                       lattice=norms.find_profile(50, 50, 3),
                       column=norms.find_profile(140, 140, 5),
                       truss_h=0.700, n_panel=12, tie_diameter=0.030)
    return p, s, pipeline.run_all(p, s)


def test_every_combination_is_run(chelny):
    """Результатов ровно столько, сколько сочетаний, и имена совпадают."""
    _, _, results = chelny
    assert [r.name for r in results] == [c.name for c in loads.combinations()]


def test_rsn2_carries_the_one_sided_snow(chelny):
    """РСН-2 обязана совпасть с прямым прогоном по загружению С2.

    Именно это равенство ловит потерю загружения: без снега РСН-2 даёт
    реакцию 21,3 кН вместо 182,5 и момент 4,0 вместо 48,2 кН*м.
    """
    p, s, results = chelny
    c2 = {c.name: c for c in loads.snow_cases(p)}["С2"]
    direct = frame.run_case(p, s, dead=True, dead_factor=1.0,
                            snow=c2, snow_factor=norms.psi_short(1).value,
                            name="прямой прогон С2")
    r2 = next(r for r in results if r.name == "РСН-2")
    assert r2.reaction_v == pytest.approx(direct.reaction_v, rel=1e-9)
    assert r2.arch_m_max == pytest.approx(direct.arch_m_max, rel=1e-9)
    assert r2.arch_q_max == pytest.approx(direct.arch_q_max, rel=1e-9)


def test_one_sided_snow_governs_moment_and_shear(chelny):
    """С2 обязан перебить С1 по моменту и поперечной силе.

    Вариант 2 рисунка Б.2 даёт mu_2 = 2sin(3alpha) на одной половине —
    он и есть определяющий для изгиба. Если РСН-2 мягче РСН-1, снега в
    ней нет.
    """
    _, _, results = chelny
    by_name = {r.name: r for r in results}
    assert by_name["РСН-2"].arch_m_max > by_name["РСН-1"].arch_m_max
    assert by_name["РСН-2"].arch_q_max > by_name["РСН-1"].arch_q_max


def test_unknown_load_name_stops_the_run(chelny, monkeypatch):
    """Незнакомое имя загружения роняет прогон, а не пропускается молча."""
    p, s, _ = chelny
    monkeypatch.setattr(loads, "combinations", lambda: [
        loads.Combination("РСН-X", "выдуманное загружение",
                          (("G", 1.0), ("С9", 1.0)), 1, "тест")])
    with pytest.raises(ValueError, match="С9"):
        pipeline.run_all(p, s)


def test_deflection_case_runs_on_normative_loads(chelny):
    """РСН-6 — II группа: без gamma_f, поэтому мягче РСН-1 при том же С1."""
    _, _, results = chelny
    by_name = {r.name: r for r in results}
    assert by_name["РСН-6"].reaction_v < by_name["РСН-1"].reaction_v
