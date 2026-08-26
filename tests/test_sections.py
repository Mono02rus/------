"""Проверки сечений: СП 16, перебор сортамента, эталоны.

Три уровня:

1. **Замкнутые арифметические проверки** — каждая формула sections.py
   воспроизводится вручную на числах и обязана совпасть.
2. **Эталон справочника** — пример 8.6 Мандрикова (ферма из ГСП,
   30 м, верхний пояс N = 611 кН, □160x160x6). Усилия и геометрия
   берутся из книги; коэффициент phi сверяется не с книгой (она по
   СНиП II-23-81* с другой кривой устойчивости), а с табл. Д.1 СП 16,
   которая уже закреплена построчно в test_norms_stability.
3. **Объект Челны** — подобранные сечения проходят все РСН, а сечения
   ред. 2 проверяются тем же кодом: их статус фиксируется тестом.
"""

import dataclasses
import math

import pytest

from angar import norms, pipeline, sections
from angar.frame import Sections
from angar.loads import read_input

INPUT = "objects/2026-chelny-12x20/входные.yaml"


def _forces(n: float, m: float = 0.0) -> sections.ElementForces:
    return sections.ElementForces("пояс", n, n, m, 0.0)


# --------------------------------------------------------------------------
# Замкнутые арифметические проверки
# --------------------------------------------------------------------------


def test_strength_formula_5_is_plain_arithmetic():
    """sigma = N/A на числах: 100 кН на 11,75 см2 = 85,1 МПа."""
    p = norms.find_profile(80, 80, 4)
    chk = sections.check_profile(
        "пояс", p, _forces(100.0), lef_in=1.0, lef_out=1.0,
        ry=240.0, gamma_n_val=1.0)
    assert chk.strength.value == pytest.approx(100e3 / (11.75 * 1e2), rel=1e-3)
    assert chk.strength.limit == pytest.approx(240.0)


def test_buckling_uses_phi_of_the_slenderness():
    """Формула (7) делит на phi*A, phi — от max(lef/ix) обеих плоскостей."""
    p = norms.find_profile(80, 80, 4)
    lam = 1.5 / (p.ix / 100)
    lb = norms.slenderness_bar(lam, 240.0)
    phi = norms.phi(lb, "a")
    chk = sections.check_profile(
        "пояс", p, _forces(100.0), lef_in=1.5, lef_out=1.0,
        ry=240.0, gamma_n_val=1.0)
    assert chk.buckling.value == pytest.approx(
        100e3 / (phi.value * 11.75 * 1e2), rel=1e-3)


def test_slenderness_limit_uses_alpha_not_less_than_half():
    """alpha < 0,5 заменяется на 0,5: предел пояса 180-30 = 150."""
    p = norms.find_profile(80, 80, 4)
    chk = sections.check_profile(
        "пояс", p, _forces(10.0), lef_in=3.0, lef_out=3.0,
        ry=240.0, gamma_n_val=1.0)
    assert chk.slenderness.limit == pytest.approx(150.0)


def test_wall_check_uses_hef_between_fillet_edges():
    """hef = h - 2R, R = 2t по ГОСТ 30245: для □80x4 hef = 64 мм."""
    p = norms.find_profile(80, 80, 4)
    lam = 2.0 / (p.ix / 100)
    lb = norms.slenderness_bar(lam, 240.0)
    chk = sections.check_profile(
        "пояс", p, _forces(50.0), lef_in=2.0, lef_out=2.0,
        ry=240.0, gamma_n_val=1.0)
    lam_w = 64.0 / 4.0 * math.sqrt(240.0 / norms.STEEL_E.value)
    assert chk.wall.value == pytest.approx(lam_w, rel=1e-3)


def test_bending_branch_when_m_above_20():
    """При m > 20 п. 9.2.2 уводит в расчёт как изгибаемого — формула (41)."""
    p = norms.find_profile(140, 140, 5)
    # m = e*A/W: берём M так, чтобы e*A/W > 20
    forces = sections.ElementForces("колонна", 20.0, 20.0, 60.0, 0.0)
    chk = sections.check_profile(
        "колонна", p, forces, lef_in=3.5, lef_out=3.5,
        ry=240.0, gamma_n_val=1.0)
    assert chk.buckling_with_moment is not None
    bw = chk.buckling_with_moment
    assert "41" in bw.name
    expected = 60.0e6 / (p.Wx * 1e3)
    assert bw.value == pytest.approx(expected, rel=1e-3)


def test_phi_e_branch_interpolates_the_table():
    """Ветвь (109) обязана дать ровно sigma = N/(phi_e*A)."""
    p = norms.find_profile(140, 140, 5)
    forces = sections.ElementForces("колонна", 80.7, 0.0, 26.5, 0.0)
    chk = sections.check_profile(
        "колонна", p, forces, lef_in=3.5, lef_out=3.5,
        ry=240.0, gamma_n_val=1.0)
    lam = 3.5 / (p.ix / 100)
    lb = norms.slenderness_bar(lam, 240.0)
    m = (26.5 / 80.7) * (p.A * 1e-4) / (p.Wx * 1e-6)
    eta = norms.eta_box(m, lb)
    mef = eta.value * m
    phi_e = norms.phi_e(lb, mef)
    assert chk.buckling_with_moment.value == pytest.approx(
        80.7e3 / (phi_e.value * p.A * 1e2), rel=1e-3)


# --------------------------------------------------------------------------
# Эталон: пример 8.6 Мандрикова (ферма из ГСП, 30 м)
# --------------------------------------------------------------------------


def test_mandrikov_8_6_top_chord():
    """Верхний пояс: N = 611 кН, lef = 300 см, □160x160x6, Ry = 235.

    Книга (по СНиП II-23-81*) даёт phi = 0,862 и sigma = 197 МПа.
    СП 16 считает по кривой типа a: phi(1,62) = 0,918, sigma = 185 МПа.
    Расхождение — смена кривой устойчивости между нормами, поэтому
    эталон здесь двоякий: профиль из книги ОБЯЗАН пройти с тем же
    запасом направления, а phi сверяется с табл. Д.1 СП 16 (уже
    закреплённой 129 точками в test_norms_stability).
    """
    p = norms.find_profile(160, 160, 6)
    assert p.A == pytest.approx(36.0, abs=0.1)
    assert p.ix == pytest.approx(6.24, abs=0.01)

    chk = sections.check_profile(
        "пояс", p, _forces(611.0), lef_in=3.0, lef_out=3.0,
        ry=235.0, gamma_n_val=1.0)
    lam = 3.0 / (p.ix / 100)
    assert lam == pytest.approx(48.1, abs=0.1)
    lb = norms.slenderness_bar(lam, 235.0)
    phi = norms.phi(lb, "a")
    # табл. Д.1 СП 16: при lambda_bar = 1,6 phi_a = 0,920
    assert phi.value == pytest.approx(0.920, abs=0.003)
    sigma = 611e3 / (phi.value * 36.0 * 1e2)
    assert chk.buckling.value == pytest.approx(sigma, rel=1e-3)
    assert chk.buckling.value < 235.0
    assert chk.ok


def test_mandrikov_8_6_lighter_profile_fails():
    """Соседний лёгкий профиль обязан не пройти — перебор не занижает."""
    p = norms.find_profile(140, 140, 5)
    chk = sections.check_profile(
        "пояс", p, _forces(611.0), lef_in=3.0, lef_out=3.0,
        ry=235.0, gamma_n_val=1.0)
    assert not chk.ok
    assert chk.governing.ratio > 1.0


def test_pick_returns_lightest_passing():
    """Перебор на эталоне обязан вернуть нечто не тяжелее книги."""
    best, checked = sections.pick(
        "пояс", _forces(611.0), lef_in=3.0, lef_out=3.0,
        grade="С245", gamma_n_val=1.0)
    assert best is not None
    assert best.ok
    assert best.mass_per_m <= norms.find_profile(160, 160, 6).mass
    # и все «легче best» из проверенных не проходят
    for c in checked:
        if c.mass_per_m < best.mass_per_m:
            assert not c.ok


# --------------------------------------------------------------------------
# Объект Челны: полный прогон
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def chelny():
    p = read_input(INPUT)
    s = Sections(chord=norms.find_profile(80, 80, 4),
                 lattice=norms.find_profile(50, 50, 3),
                 column=norms.find_profile(140, 140, 5),
                 truss_h=0.700, n_panel=12, tie_diameter=0.030)
    results = pipeline.run_all(p, s)
    return p, s, results


def test_rsn6_uses_half_snow(chelny):
    """РСН-6 — прогибы: снег с коэффициентом 0,5 по табл. Д.1 СП 20."""
    p, s, results = chelny
    combos = {c.name: dict(c.terms) for c in __import__('angar').loads.combinations()}
    assert combos["РСН-6"]["С1"] == pytest.approx(0.5)


def test_edition_2_sections_pass_the_corrected_snow(chelny):
    """Главный вопрос фазы: проходят ли сечения ред. 2 при Sg = 2,25 кПа.

    Ответ фиксируется тестом: проходят, но колонна — впритык. При верном
    снеге И верном РСН-2 (односторонний снег больше не теряется) её
    определяет РСН-5: затяжка провисает, момент в базе 26,5 кН*м при
    почти нулевой продольной силе, приведённый эксцентриситет уходит за
    20, и п. 9.2.2 переводит расчёт в изгибаемый элемент по формуле (41).
    Использование 0,98 — запаса практически нет.
    """
    p, s, results = chelny
    gn = norms.gamma_n(p.kc_class).value
    forces = sections.collect_forces(p, s, results)
    d_panel = p.arc_length / s.n_panel
    l_diag = math.sqrt(s.truss_h ** 2 + (d_panel / 2) ** 2)

    refs = {"пояс": (80, 80, 4, d_panel, d_panel),
            "решётка": (50, 50, 3, 0.8 * l_diag, l_diag),
            "колонна": (140, 140, 5, 0.7 * p.wall_h, 0.7 * p.wall_h)}
    for element, (h, b, t, li, lo) in refs.items():
        prof = norms.find_profile(h, b, t)
        chk = sections.check_profile(
            element, prof, forces[element], lef_in=li, lef_out=lo,
            ry=norms.steel_resistance(p.steel_grade, prof.t).Ry,
            gamma_n_val=gn)
        assert chk.ok, f"{element} {prof.name}: {chk.governing.name} " \
                       f"{chk.governing.ratio:.3f}"


def test_pick_lightens_the_edition_2_choice(chelny):
    """Перебор обязан найти легче ред. 2 — иначе «подбор» не подбор."""
    p, s, results = chelny
    gn = norms.gamma_n(p.kc_class).value
    forces = sections.collect_forces(p, s, results)
    d_panel = p.arc_length / s.n_panel
    best, _ = sections.pick("пояс", forces["пояс"],
                            lef_in=d_panel, lef_out=d_panel,
                            grade=p.steel_grade, gamma_n_val=gn)
    assert best is not None
    assert best.mass_per_m < norms.find_profile(80, 80, 4).mass


def test_deflection_has_big_margin(chelny):
    """Прогиб РСН-6 против предела табл. Д.1 при высоте помещения 8 м.

    Конёк выше 6 м, поэтому идёт основная колонка: между узлами 6 м
    (l/200) и 24 м (l/250) пролёт 12 м даёт l/216,7 = 55,4 мм.
    """
    p, s, results = chelny
    r6 = next(r for r in results if r.name == "РСН-6")
    limit = norms.deflection_limit(p.span, room_height_m=p.room_height)
    assert p.room_height == pytest.approx(8.0)
    assert limit.value == pytest.approx(200 + 50 * (12 - 6) / (24 - 6))
    f_max = p.span / limit.value
    assert r6.deflection < f_max
    # и запас действительно большой: меньше трети предела
    assert r6.deflection < 0.35 * f_max


# --------------------------------------------------------------------------
# Что проверяется, а что нет: gamma_n, растяжение, пары (N, M), устойчивость
# перебора. Каждый тест здесь закрывает конкретную дыру, найденную ревизией.
# --------------------------------------------------------------------------


def test_gamma_n_tightens_the_limit_for_higher_class():
    """ГОСТ 27751, п. 10.3: gamma_n умножает эффект, значит делит предел.

    Обратный знак давал КС-3 предел 264 Н/мм2 при Ry = 240 вместо 218,2 —
    завышение способности на 21 %, невидимое на объекте класса КС-2.
    """
    p = norms.find_profile(80, 80, 4)
    limits = {}
    for kc in ("КС-1", "КС-2", "КС-3"):
        chk = sections.check_profile(
            "пояс", p, _forces(100.0), lef_in=1.0, lef_out=1.0, ry=240.0,
            gamma_n_val=norms.gamma_n(kc).value)
        limits[kc] = chk.strength.limit
    assert limits["КС-3"] == pytest.approx(240.0 / 1.1)
    assert limits["КС-2"] == pytest.approx(240.0)
    assert limits["КС-1"] == pytest.approx(240.0 / 0.8)
    assert limits["КС-3"] < limits["КС-2"] < limits["КС-1"]


def test_tension_is_checked_on_its_own():
    """Растянутый элемент обязан проверяться прочностью, а не «проходить».

    Раньше `n_tension_max` не читался ни одной строкой: при нулевом
    сжатии прочность выключалась, и единственной включённой проверкой
    оставалась местная устойчивость стенки — она и объявлялась
    определяющей, а элемент получал ok = True без проверки прочности.
    """
    p = norms.find_profile(80, 80, 4)
    tension = sections.ElementForces("затяжка", 0.0, 500.0, 0.0, 0.0)
    chk = sections.check_profile(
        "пояс", p, tension, lef_in=1.0, lef_out=1.0, ry=240.0,
        gamma_n_val=1.0)
    assert chk.strength.used
    assert chk.strength.value == pytest.approx(500e3 / (p.A * 1e2), rel=1e-3)
    assert not chk.buckling.used          # устойчивости при растяжении нет
    assert not chk.wall.used              # табл. 9 — про центрально сжатые
    assert chk.governing is chk.strength
    assert not chk.ok                     # 425 Н/мм2 против 240 — не проходит


def test_tension_slenderness_comes_from_table_33():
    """Без сжатия предел гибкости берётся из табл. 33, а не из табл. 32."""
    p = norms.find_profile(80, 80, 4)
    tension = sections.ElementForces("пояс", 0.0, 50.0, 0.0, 0.0)
    chk = sections.check_profile(
        "пояс", p, tension, lef_in=3.0, lef_out=3.0, ry=240.0,
        gamma_n_val=1.0)
    assert chk.slenderness.used
    assert chk.slenderness.limit == 400.0


def test_element_without_forces_is_not_ok():
    """Ни одной выполненной проверки — это не «прошло»."""
    p = norms.find_profile(80, 80, 4)
    idle = sections.ElementForces("пояс", 0.0, 0.0, 0.0, 0.0)
    chk = sections.check_profile(
        "пояс", p, idle, lef_in=1.0, lef_out=1.0, ry=240.0, gamma_n_val=1.0)
    assert chk.used_checks == []
    assert not chk.ok
    with pytest.raises(ValueError):
        chk.governing


def test_n_and_m_are_taken_from_the_same_combination():
    """П. 9.2.3: пара (N, M) — из одного сочетания, а не из максимумов.

    Пара с большим моментом при малой продольной силе уходит за mef = 20
    и по п. 9.2.2 считается как изгибаемый элемент. Максимум N из другого
    РСН, подставленный к тому же моменту, эксцентриситет занижает и в эту
    ветвь не попадает вовсе.
    """
    p = norms.find_profile(140, 140, 5)
    paired = sections.ElementForces("колонна", 80.0, 0.0, 26.5, 0.0,
                                    ((80.0, 2.0), (1.4, 26.5)))
    enveloped = sections.ElementForces("колонна", 80.0, 0.0, 26.5, 0.0)
    kw = dict(lef_in=3.5, lef_out=3.5, ry=240.0, gamma_n_val=1.0)
    by_pairs = sections.check_profile("колонна", p, paired, **kw)
    by_envelope = sections.check_profile("колонна", p, enveloped, **kw)
    assert "41" in by_pairs.buckling_with_moment.name
    assert "109" in by_envelope.buckling_with_moment.name
    assert by_pairs.buckling_with_moment.value == pytest.approx(
        26.5e6 / (p.Wx * 1e3), rel=1e-3)


def test_pick_skips_positions_outside_the_norm_instead_of_crashing():
    """Позиция вне области норм пропускается, а не роняет весь перебор.

    Короткая колонна с моментом даёт lambda_bar = 0,48 — ниже начала
    сетки табл. Д.3. Раньше первый же такой профиль выбрасывал OutOfScope
    наружу и подбор обрывался.
    """
    forces = sections.ElementForces("колонна", 80.7, 0.0, 26.5, 0.0)
    skipped = []
    best, checked = sections.pick(
        "колонна", forces, lef_in=1.0, lef_out=1.0, grade="С245",
        gamma_n_val=1.0, skipped=skipped)
    assert best is not None
    assert checked
    assert skipped                     # причины пропуска не теряются
    assert any("Д.3" in reason for _, reason in skipped)


def test_rectangular_profile_uses_iy_out_of_plane():
    """У прямоугольного профиля из плоскости определяет iy, а не ix.

    Прогоны идут □60x40, и подстановка ix вместо iy занизила бы гибкость
    из плоскости в ix/iy раз — для □60x40x3 это в 1,4 раза.
    """
    rect = norms.find_profile(60, 40, 3)
    assert rect.iy < rect.ix
    chk = sections.check_profile("пояс", rect, _forces(20.0), lef_in=0.5,
                                 lef_out=0.5, ry=240.0, gamma_n_val=1.0)
    assert chk.slenderness.value == pytest.approx(0.5 / (rect.iy / 100),
                                                  rel=1e-9)


def test_square_profile_has_equal_radii():
    """У квадрата оси равноправны — тождество симметрии, а не данные."""
    sq = norms.find_profile(80, 80, 4)
    assert sq.iy == sq.ix and sq.Iy == sq.Ix and sq.Wy == sq.Wx


def test_tie_is_collected_and_checked(chelny):
    """Затяжка больше не теряется: усилие доезжает до проверки прочности."""
    p, s, results = chelny
    forces = sections.collect_forces(p, s, results)
    assert forces["затяжка"].n_tension_max > 0
    tie_n = max(r.tie_force for r in results if r.limit_state == 1)
    assert forces["затяжка"].n_tension_max == pytest.approx(tie_n)


def test_tie_of_this_object_is_outside_table_b3(chelny):
    """Ø30 из С245 табл. В.3 не покрывает — движок это говорит, а не молчит.

    У С245 в табл. В.3 одна строка, «От 2,0 до 20 включ.». Пруток Ø30 в
    неё не попадает, и подставлять соседнюю марку движок не вправе.
    Марка затяжки теперь задаётся инженером во входные.yaml
    (`схема.марка_затяжки` = С255 для этого объекта) — решение,
    закрывающее открытый вопрос 10; без явного решения движок честно
    падает на марке каркаса.
    """
    p, s, results = chelny
    assert p.tie_grade == "С255"          # решение инженера во входных
    forces = sections.collect_forces(p, s, results)
    tie = sections.check_tie(p, s, forces["затяжка"], gamma_n_val=1.0)
    assert tie.used and tie.ok
    assert tie.limit == pytest.approx(230.0)

    # а без явного решения (наследует С245 каркаса) — OutOfScope
    p245 = dataclasses.replace(p, tie_steel_grade=None)
    with pytest.raises(norms.OutOfScope, match="С245"):
        sections.check_tie(p245, s, forces["затяжка"], gamma_n_val=1.0)


def test_deflection_case_is_out_of_the_strength_envelope(chelny):
    """РСН-6 — II группа, в огибающую усилий для проверок он не входит."""
    p, s, results = chelny
    only_service = [r for r in results if r.limit_state == 2]
    assert only_service, "РСН-6 обязан быть помечен второй группой"
    forces_all = sections.collect_forces(p, s, results)
    forces_ultimate = sections.collect_forces(
        p, s, [r for r in results if r.limit_state == 1])
    assert forces_all == forces_ultimate
