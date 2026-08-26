"""Подбор и проверка сечений по СП 16.13330.2017 (Изм. 1-6).

Модуль закрывает четвёртую стадию конвейера: по усилиям из FE-рамы
(`frame.run_all`) подбирает позиции сортамента ГОСТ 30245-2012 перебором,
а не проверкой одной догадки. Разброс нагрузок по стране десятикратный,
поэтому сечения, подобранные под один город, для другого не годятся —
перебор обязателен.

Проверки элемента (каждая со ссылкой на пункт):

* прочность при центральном растяжении/сжатии — п. 7.1.1, формула (5);
* устойчивость при центральном сжатии — п. 7.1.3, формула (7) с phi
  по формуле (8) (тип сечения a для гнутых замкнутых профилей);
* устойчивость при сжатии с изгибом — п. 9.2.2, формула (109) с phi_e
  по табл. Д.3 и mef = eta*m по формуле (110), eta — табл. Д.2 тип 4;
* предельная гибкость — раздел 10.4, табл. 32 при сжатии (alpha >= 0,5)
  и табл. 33 при растяжении;
* местная устойчивость стенки — п. 7.3.2, табл. 9, формулы (25)/(26).

Прогиб сюда не входит: он относится не к сечению, а к раме целиком, и
проверяется по результату РСН-6 через `norms.deflection_limit` (СП 20,
прил. Д, табл. Д.1, поз. 2а, нормативные нагрузки со снегом 0,5).

Собственный вес итерируется: входная оценка в `входные.yaml` помечена
`оценка: true`, и расхождение больше 10 % означает новую итерацию
(требование комментария во входных данных объекта).

Чего модуль НЕ делает и это записано в открытые вопросы: узлы ферм из
ГСП на продавливание (прил. Л СП 16.2011), устойчивость фермы как
сквозного стержня в целом, изгибно-крутильная форма для открытых
сечений (для замкнутого коробчатого не требуется — п. 9.2.4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import frame as frame_mod
from . import loads, norms

# Единицы: усилия кН, моменты кН*м, напряжения Н/мм2 (МПа), геометрия
# профиля в см (сортамент), длины в м. Переходы выписаны на месте.


@dataclass(frozen=True)
class ElementForces:
    """Расчётные усилия одного элемента по всем РСН."""

    name: str                    # «пояс», «решётка», «колонна», «затяжка»
    n_compression_max: float     # наибольшее сжатие, кН (модуль)
    n_tension_max: float         # наибольшее растяжение, кН
    m_max: float                 # наибольший |M|, кН*м (для колонны)
    q_max: float                 # наибольшая |Q|, кН (для решётки арки)
    # Пары (N сжатия, |M|) ИЗ ОДНОГО И ТОГО ЖЕ сочетания — вход проверки
    # по формуле (109). П. 9.2.3 требует брать N и M для одного сочетания,
    # а огибающие `n_compression_max` и `m_max` приходят из разных РСН:
    # у разгружающей постоянной (РСН-5) большой момент живёт при малой
    # продольной силе, и подмена меняет эксцентриситет, а с ним phi_e.
    nm_pairs: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class CheckResult:
    """Итог одной проверки: запас и вердикт, без печати в stdout."""

    name: str
    value: float        # вычисленное напряжение или гибкость
    limit: float        # допустимое значение
    used: bool = True   # False — проверка не требуется (нет усилия)
    source: str = ""

    @property
    def ratio(self) -> float:
        """Использование: 1.0 = на пределе, > 1 — не проходит."""
        if not self.used:
            return 0.0
        return abs(self.value) / self.limit if self.limit else math.inf

    @property
    def ok(self) -> bool:
        return self.ratio <= 1.0


@dataclass(frozen=True)
class ElementCheck:
    """Полная проверка одного элемента на конкретном профиле."""

    element: str
    profile: norms.Profile
    strength: CheckResult          # формула (5)
    buckling: CheckResult          # формула (7), phi
    buckling_with_moment: CheckResult | None   # формула (109), phi_e
    slenderness: CheckResult       # табл. 32/33
    wall: CheckResult              # табл. 9
    mass_per_m: float              # кг/м

    @property
    def used_checks(self) -> list[CheckResult]:
        """Проверки, которые реально выполнялись под заданными усилиями."""
        return [c for c in (self.strength, self.buckling,
                            self.buckling_with_moment, self.slenderness,
                            self.wall)
                if c is not None and c.used]

    @property
    def governing(self) -> CheckResult:
        """Определяющая проверка — по наибольшему использованию."""
        checks = self.used_checks
        if not checks:
            raise ValueError(
                f"{self.element} {self.profile.name}: усилий нет, ни одна "
                f"проверка не выполнялась — определяющей среди них тоже нет")
        return max(checks, key=lambda c: c.ratio)

    @property
    def ok(self) -> bool:
        """Пройдено, если выполнялась хоть одна проверка и все они прошли.

        Пустой набор — это не «прошло», а «элемент остался без усилий»:
        ровно так растянутая затяжка когда-то получала ok = True, не
        будучи проверенной ничем.
        """
        checks = self.used_checks
        return bool(checks) and all(c.ok for c in checks)


# --------------------------------------------------------------------------
# Сбор усилий по РСН
# --------------------------------------------------------------------------


def collect_forces(project: loads.Project, sections: frame_mod.Sections,
                   results: list[frame_mod.Result]) -> dict[str, ElementForces]:
    """Разложить результаты РСН на элементы: пояс, решётка, колонна, затяжка.

    Пояс: N/2 + M/h из глобальных усилий приведённого стержня (как в
    ред. 2). Знак по загружениям меняется — при ветровом отсосе свод
    стремится подняться, — поэтому то же усилие подаётся и как сжатие,
    и как растяжение.
    Решётка: раскос воспринимает поперечную силу панели, D = Q/sin(alpha),
    где alpha — угол раскоса к поясу. [Вывод] Приведённый стержень даёт
    Q фермы целиком; податливость решётки в нём не учтена (открытый
    вопрос 7), поэтому явная стержневая ферма усилие ещё уточнит.
    Колонна: N = вертикальная реакция на стойку, M = момент в базе,
    и они запоминаются ПАРАМИ по сочетаниям — п. 9.2.3.
    Затяжка: растяжение из `Result.tie_force`; в РСН, где она провисла
    (`tie_slack`), усилия в ней нет.

    В огибающую идут только сочетания I группы: РСН-6 считается на
    нормативных нагрузках ради прогибов, и в проверках прочности и
    устойчивости ему не место.
    """
    s = sections
    n_chord_max = 0.0
    n_tie_max = 0.0
    d_lattice_max = 0.0
    m_col_max = 0.0
    v_col_max = 0.0
    col_pairs: list[tuple[float, float]] = []

    # Геометрия решётки — по чертежу (`drawings.arch_truss`): раскосы
    # идут ЗИГЗАГОМ узел-в-узел, то есть на ПОЛНУЮ панель. Ранняя версия
    # брала полупанель d/2: угол раскоса 50,4° вместо 31,1°, усилие и
    # расчётная длина занижались в 1,49 раза.
    d_panel = project.arc_length / s.n_panel
    alpha_lattice = math.atan(s.truss_h / d_panel)

    for r in results:
        if r.limit_state != 1:
            continue
        # глобальное N арки — среднее по сжатию; M и Q — экстремумы
        n_chord = abs(r.arch_n_min) / 2 + r.arch_m_max / s.truss_h
        n_chord_max = max(n_chord_max, n_chord)
        n_tie_max = max(n_tie_max, r.tie_force)
        d_lattice_max = max(d_lattice_max,
                            r.arch_q_max / math.sin(alpha_lattice))
        v_col = r.reaction_v / 2
        m_col_max = max(m_col_max, r.column_m_base)
        v_col_max = max(v_col_max, v_col)
        col_pairs.append((v_col, r.column_m_base))

    return {
        "пояс": ElementForces("пояс", n_chord_max, n_chord_max, 0.0, 0.0),
        "решётка": ElementForces("решётка", d_lattice_max, 0.0, 0.0,
                                 d_lattice_max),
        "колонна": ElementForces("колонна", v_col_max, 0.0, m_col_max, 0.0,
                                 tuple(col_pairs)),
        "затяжка": ElementForces("затяжка", 0.0, n_tie_max, 0.0, 0.0),
    }


# --------------------------------------------------------------------------
# Проверки одного профиля
# --------------------------------------------------------------------------


def _lambda_bar(lam: float, ry: float) -> float:
    """Условная гибкость lambda_bar = lambda*sqrt(Ry/E)."""
    return norms.slenderness_bar(lam, ry)


def _check_with_moment(profile: norms.Profile, n_kn: float, m_knm: float, *,
                       lb: float, r_lim: float) -> CheckResult | None:
    """Одна пара (N, M) в проверке по формуле (109). None — проверка не нужна.

    `None` возвращается в двух случаях: усилий нет, либо приведённый
    эксцентриситет меньше 0,1 — там табл. Д.3 не начинается, а элемент
    покрыт проверкой центрального сжатия по формуле (7).
    """
    if n_kn <= 0 or m_knm <= 0:
        return None

    a_cm2 = profile.A
    wx_cm3 = profile.Wx
    m_knmm = m_knm * 1e6
    e_m = m_knm / n_kn                       # эксцентриситет, м
    m_frac = e_m * (a_cm2 * 1e-4) / (wx_cm3 * 1e-6)      # m = e*A/W

    def as_beam(note: str) -> CheckResult:
        # п. 9.2.2: при mef > 20 расчёт следует выполнять как для
        # изгибаемых элементов (раздел 8)
        sigma_m = m_knmm / (wx_cm3 * 1e3)    # Н/мм2 (кН*мм / см3*1e3)
        return CheckResult(
            f"изгиб (41), {note}", sigma_m, r_lim,
            source="СП 16, п. 9.2.2 (mef > 20), п. 8.2.1, формула (41)")

    if m_frac < 0.1:
        return None
    if m_frac > 20.0:
        return as_beam("m>20")

    eta = norms.eta_box(m_frac, lb)
    mef = eta.value * m_frac
    if mef > 20.0:
        # eta подняла mef за пределы таблицы — та же ветвь «как
        # изгибаемый», п. 9.2.2 в редакции Изм. N 6
        return as_beam("mef>20")

    phi_e = norms.phi_e(lb, mef)
    sigma_e = n_kn * 1e3 / (phi_e.value * a_cm2 * 1e2)
    return CheckResult(
        "устойчивость с моментом (109)", sigma_e, r_lim,
        source=(f"СП 16, п. 9.2.2, формула (109); phi_e"
                f"({norms.ru(lb, 1)}, {norms.ru(mef, 2)})="
                f"{norms.ru(phi_e.value, 3)}; {eta.source}"))


def check_profile(element: str, profile: norms.Profile, forces: ElementForces,
                  *, lef_in: float, lef_out: float, ry: float,
                  gamma_n_val: float, gamma_c: float = 1.0,
                  group: int = 2) -> ElementCheck:
    """Полная проверка профиля под усилия элемента.

    lef_in / lef_out — расчётные длины в плоскости и из плоскости, м
    (табл. 24 СП 16: пояса и опорные элементы 1,0/1,0; прочая решётка
    0,8/1,0; колонна — по схеме, для стойки с шарнирным верхом и
    защемлённой базой mu = 0,7 — табл. И.3 при l2/l1 -> 0, n1 = 1).

    Гибкость в плоскости считается по `ix`, из плоскости — по `iy`.
    Для квадрата это одно и то же, для прямоугольного (прогоны из
    □60x40 и подобные) разница принципиальна: `iy` меньше, и именно он
    определяет устойчивость из плоскости.
    """

    a_cm2 = profile.A
    n_kn = forces.n_compression_max
    n_t_kn = forces.n_tension_max
    # N в Н для напряжений: кН*1000 / см2 -> Н/мм2 = кН*10 / см2
    n_h = n_kn * 1e3

    # Коэффициент надёжности по ответственности ДЕЛИТ сопротивление, а не
    # умножает его. ГОСТ 27751-2014, п. 10.3: «На коэффициент надёжности по
    # ответственности следует умножать ЭФФЕКТЫ ВОЗДЕЙСТВИЯ (нагрузочные
    # эффекты)», то есть проверяется sigma*gamma_n <= Ry*gamma_c. Обратный
    # знак поднимает предел для КС-3 с 218 до 264 Н/мм2 при Ry = 240 —
    # завышение способности на 21 %, и на объекте класса КС-2 (gamma_n = 1)
    # он ничем себя не проявляет.
    r_lim = ry * gamma_c / gamma_n_val

    # --- прочность, формула (5) ------------------------------------------
    # П. 7.1.1 одинаково нормирует центральное растяжение И сжатие, поэтому
    # проверка идёт по большему из двух усилий. Брать одно сжатие нельзя:
    # у растянутого элемента (затяжка, нижний пояс при отсосе) сжатия нет
    # вовсе, и проверка прочности молча выключалась бы.
    n_strength = max(n_kn, n_t_kn)
    sigma_n = n_strength * 1e3 / (a_cm2 * 1e2)          # Н/мм2
    strength = CheckResult(
        "прочность (5)", sigma_n, r_lim,
        used=n_strength > 0,
        source="СП 16, п. 7.1.1, формула (5) — растяжение и сжатие")

    # --- гибкость ---------------------------------------------------------
    # В плоскости — по ix, из плоскости — по iy. У квадрата это одно и то
    # же; у прямоугольного профиля iy меньше, и подстановка ix вместо него
    # занизила бы гибкость из плоскости.
    lam_in = lef_in / (profile.ix / 100.0)
    lam_out = lef_out / (profile.iy / 100.0)
    lam = max(lam_in, lam_out)

    # --- условная гибкость и phi (формула 8, тип a) ------------------------
    lb = _lambda_bar(lam, ry)
    phi = norms.phi(lb, "a")

    # --- предельная гибкость (табл. 32 при сжатии, табл. 33 при растяжении) --
    # Если сжатие есть хоть в одном РСН, определяет табл. 32: её предел
    # (180-60*alpha, максимум 150) заведомо строже растянутого (400).
    if n_kn > 0:
        alpha = n_h / (phi.value * a_cm2 * 1e2 * ry * gamma_c)
        lam_lim = norms.slenderness_limit(element, alpha=alpha, group=group)
    else:
        lam_lim = norms.slenderness_limit(element, tension=True, group=group)
    slenderness = CheckResult(
        "гибкость [lambda]", lam, lam_lim.value,
        used=n_strength > 0, source=lam_lim.source)

    # --- устойчивость, формула (7) -----------------------------------------
    sigma_buck = n_h / (phi.value * a_cm2 * 1e2)
    buckling = CheckResult(
        "устойчивость (7)", sigma_buck, r_lim,
        used=n_kn > 0,
        source=(f"СП 16, п. 7.1.3, формула (7), "
                f"phi({norms.ru(lb, 2)})={norms.ru(phi.value, 3)}"))

    # --- устойчивость с моментом, формула (109) -----------------------------
    # Пары (N, M) берутся из одного сочетания — п. 9.2.3. Пустой список
    # означает ручную проверку по огибающей: так зовут тесты и разовые
    # прикидки, и тогда пара собирается из максимумов.
    pairs = forces.nm_pairs or ((n_kn, forces.m_max),)
    with_moment = [c for c in (_check_with_moment(profile, n, m, lb=lb,
                                                  r_lim=r_lim)
                               for n, m in pairs) if c is not None]
    bw = max(with_moment, key=lambda c: c.ratio) if with_moment else None

    # --- местная устойчивость стенки, табл. 9 -------------------------------
    # П. 7.3.2 нормирует стенки ЦЕНТРАЛЬНО СЖАТЫХ элементов: на чисто
    # растянутом элементе проверка смысла не имеет и выключается, иначе
    # она остаётся единственной включённой и становится «определяющей».
    r = norms.corner_radius(profile.t).value
    hef_mm = profile.h - 2 * r
    lam_w = (hef_mm / profile.t) * math.sqrt(ry / norms.STEEL_E.value)
    lam_uw = norms.wall_slenderness_box(lb)
    wall = CheckResult(
        "стенка [lambda_w]", lam_w, lam_uw.value, used=n_kn > 0,
        source=(f"{lam_uw.source}; hef={norms.ru(hef_mm, 0)} мм "
                f"при R={norms.ru(r, 0)} мм"))

    return ElementCheck(element, profile, strength, buckling, bw,
                        slenderness, wall, profile.mass)


def design_lengths(project: loads.Project,
                   s: frame_mod.Sections) -> dict[str, tuple[float, float]]:
    """Расчётные длины (lef_in, lef_out), м, по элементам рамы.

    Пока длины считались в вызывающем коде, результат подбора зависел
    от того, кто как написал вызов; теперь формула одна.

    Пояс фермы: панель верхнего пояса по дуге в обеих плоскости и из
    неё — СП 16, табл. 24, поз. 1 схемы (элементы ферм из замкнутых
    профилей: lef = расстоянию между узлами).
    Решётка (раскос): в плоскости 0,8*l_d, из плоскости 1,0*l_d,
    где l_d — длина раскоса между узлами — СП 16, табл. 24, «прочие
    элементы решётки». Геометрия — по чертежу (`drawings.arch_truss`):
    зигзаг узел-в-узел на полную панель, l_d = hypot(truss_h, d_panel).
    Колонна (стойка): защемление в базе, шарнирный оголовок — mu = 0,7
    по прил. И, табл. И.3 СП 16 (случай l2/l1 -> 0, n1 = 1); lef =
    0,7*h_стены в обеих плоскостях (из плоскости связь принята
    обеспеченной распорками/прогонами — [Вывод], подтверждается
    инженером в разделе связей).
    """
    d_panel = project.arc_length / s.n_panel
    l_diag = math.hypot(s.truss_h, d_panel)   # зигзаг: полная панель
    col = 0.7 * project.wall_h
    return {"пояс": (d_panel, d_panel),
            "решётка": (0.8 * l_diag, l_diag),
            "колонна": (col, col)}


@dataclass(frozen=True)
class PickedSections:
    """Итог подбора по всем элементам рамы одним вызовом."""

    checks: dict[str, "ElementCheck | None"]   # подобранные профили
    tie: "CheckResult"                         # затяжка проверяется отдельно
    forces: dict[str, ElementForces]
    skipped: dict[str, list[tuple[str, str]]]

    @property
    def ok(self) -> bool:
        return (all(c is not None and c.ok for c in self.checks.values())
                and self.tie.ok)

    def frame_sections(self) -> frame_mod.Sections:
        """Сечения для пересборки FE-рамы из подобранного сортамента."""
        import dataclasses
        old = self._old_sections
        assert old is not None
        upd = {}
        for key, attr in (("chord", "пояс"), ("lattice", "решётка"),
                          ("column", "колонна")):
            chk = self.checks.get(attr)
            if chk is not None and chk.profile is not None:
                upd[key] = chk.profile
            else:
                upd[key] = getattr(old, key)
        return dataclasses.replace(old, **upd)

    _old_sections: frame_mod.Sections | None = None


def pick_all(project: loads.Project, sections: frame_mod.Sections,
             results: list[frame_mod.Result]) -> PickedSections:
    """Подобрать пояс, решётку и колонну перебором; затяжку проверить отдельно.

    Затяжка — круглый пруток, в сортамент ГОСТ 30245 не входит, поэтому
    она не «подбирается», а проверяется заданным диаметром через
    `check_tie`; её марка берётся из решения инженера
    (`Project.tie_grade`), а не от каркаса молча.
    """
    gn = norms.gamma_n(project.kc_class).value
    forces = collect_forces(project, sections, results)
    lefs = design_lengths(project, sections)
    checks: dict[str, ElementCheck] = {}
    skipped: dict[str, list[tuple[str, str]]] = {}
    for element in ("пояс", "решётка", "колонна"):
        li, lo = lefs[element]
        sk: list[tuple[str, str]] = []
        min_spec = (project.column_min if element == "колонна" else None)
        if min_spec:
            dims = [int(v) for v in min_spec.lower().split("x")]
            mh, _, mt = dims          # формат ШxШxТ
            pool = tuple(pr for pr in norms.sortament()
                         if pr.is_square and pr.h >= mh and pr.t >= mt)
        else:
            pool = None
        best, _ = pick(element, forces[element], lef_in=li, lef_out=lo,
                       grade=project.steel_grade, gamma_n_val=gn,
                       kc_class=project.kc_class, skipped=sk,
                       candidates=pool,
                       group_override=(project.column_group
                                       if element == "колонна" else None))
        checks[element] = best
        if sk:
            skipped[element] = sk
    tie = check_tie(project, sections, forces["затяжка"], gamma_n_val=gn)
    out = PickedSections(checks=dict(checks), tie=tie, forces=forces,
                         skipped=skipped, _old_sections=sections)
    return out


def check_tie(project: loads.Project, sections: frame_mod.Sections,
              forces: ElementForces, *, gamma_n_val: float,
              gamma_c: float = 1.0) -> CheckResult:
    """Затяжка на растяжение, п. 7.1.1, формула (5).

    Затяжка круглая и в сортамент ГОСТ 30245 не входит, поэтому площадь
    считается геометрией круга, а не берётся из данных.

    [Вывод] Расчётное сопротивление снято по табл. В.3 с толщиной,
    равной диаметру прутка: таблица нормирует толщину проката, и для
    круглого сечения ближайшее её прочтение — диаметр. Табл. В.3 сортовой
    прокат покрывает («листового, широкополосного универсального,
    СОРТОВОГО проката и труб»), но не для всякой марки на всякой толщине:
    С245 в ней кончается на 20 мм.

    ГИБКОСТЬ ЗДЕСЬ НЕ ПРОВЕРЯЕТСЯ, и это не упущение, а развилка.
    Примечание 3 к табл. 33 снимает ограничение гибкости с растянутых
    элементов, подвергнутых предварительному напряжению — «тяжи с
    талрепами». Пруток Ø30 длиной 12 м имеет гибкость около 1600, то
    есть без талрепа под примечание он не попадает и табл. 33 не
    проходит ни при какой позиции. Наличие талрепа — решение инженера,
    в отчёт оно идёт явно (открытый вопрос).
    """
    d_m = sections.tie_diameter
    d_mm = d_m * 1e3
    a_mm2 = math.pi * d_mm ** 2 / 4
    # Марка затяжки — решение инженера из входные.yaml (`марка_затяжки`),
    # не марка каркаса: у С245 табл. В.3 кончается на 20 мм, пруток Ø30
    # в неё не попадает. Подставлять соседнюю марку молча движок не вправе.
    grade = project.tie_grade
    try:
        steel = norms.steel_resistance(grade, d_mm)
    except norms.OutOfScope as e:
        raise norms.OutOfScope(
            f"затяжка Ø{d_mm:.0f} мм из {grade}: {e} У С245 в табл. В.3 "
            f"одна строка, «От 2,0 до 20 включ.», выше 20 мм эта марка не "
            f"нормирована; у С255 строка «Св. 20 до 40» есть. Марку "
            f"затяжки назначает инженер во входные.yaml "
            f"(схема.марка_затяжки), движок её не подставляет.") from None
    sigma = forces.n_tension_max * 1e3 / a_mm2          # Н/мм2
    return CheckResult(
        "затяжка, прочность (5)", sigma, steel.Ry * gamma_c / gamma_n_val,
        used=forces.n_tension_max > 0,
        source=(f"СП 16, п. 7.1.1, формула (5); {steel.source}; "
                f"A = pi*d^2/4 при d = {norms.ru(d_m * 1e3, 0)} мм"))


def pick(element: str, forces: ElementForces, *, lef_in: float,
         lef_out: float, grade: str, gamma_n_val: float,
         kc_class: str = "КС-2", weldable_t_min: float = 3.0,
         squares_only: bool = True, max_mass: float | None = None,
         candidates: tuple[norms.Profile, ...] | None = None,
         group_override: int | None = None,
         skipped: list[tuple[str, str]] | None = None
         ) -> tuple[ElementCheck | None, list[ElementCheck]]:
    """Перебрать сортамент и вернуть самый лёгкий проходящий профиль.

    `group_override` — группа конструкций, назначенная инженером явно
    (входные.yaml, `схема.группа_колонны`). Автоматика примечания 2 к
    прил. В даёт для тонкостенной стойки группу 4 «вспомогательных»,
    что по смыслу противоречит роли основной колонны здания; решение
    остаётся за инженером. Возвращает (лучший, все проверенные). Лучший — самый лёгкий из
    проходящих; None — сортамент исчерпан (надо менять схему или сталь,
    не занижать проверки). В `skipped`, если он передан, копятся пары
    (профиль, причина) для позиций, выпавших из области действия норм:
    без них «ничего не подошло» нечем объяснить.
    """
    checked: list[ElementCheck] = []
    pool = candidates if candidates is not None else norms.sortament()
    for p in pool:
        if squares_only and not p.is_square:
            # пояса и решётка арки — квадратные ГСП; у прогонов пояса
            # прямоугольные (□60x40 и подобные), и с тех пор как в
            # сортаменте появился iy, проверить их можно
            continue
        if p.t < weldable_t_min:
            continue          # тоньше порога свариваемости не берём
        if max_mass is not None and p.mass > max_mass:
            continue
        if group_override is not None:
            group = group_override
        else:
            group = norms.structural_group(
                "ферма" if element != "колонна" else "колонна",
                t_mm=p.t, kc_class=kc_class).value
        try:
            steel = norms.steel_resistance(grade, p.t)
            chk = check_profile(element, p, forces, lef_in=lef_in,
                                lef_out=lef_out, ry=steel.Ry,
                                gamma_n_val=gamma_n_val, group=int(group))
        except norms.OutOfScope as e:
            # Позиция вышла за область действия норм — толщина вне строк
            # табл. В.3, точка за сеткой табл. Д.3, эксцентриситет вне
            # табл. Д.2. Это повод пропустить профиль, а не уронить весь
            # перебор: раньше любой такой случай убивал подбор целиком.
            if skipped is not None:
                skipped.append((p.name, str(e)))
            continue
        checked.append(chk)
    passing = [c for c in checked if c.ok]
    if not passing:
        return None, checked
    return min(passing, key=lambda c: c.mass_per_m), checked
