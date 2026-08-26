"""Вторичные элементы: прогоны покрытия. Схема — разрезная балка.

Прогон опирается на соседние арки, то есть работает как однопролётная
балка пролётом в шаг рам. Замкнутое решение известно — `M = qL²/8`,
`Q = qL/2`, `f = 5qL⁴/(384EI)`, — и оно же служит второй опорой: тест
гоняет ту же балку через FE-солвер `anastruct`, уже сверенный на
эталонах, и требует совпадения.

Прогон-ферма считается так же, как арка: приведённый стержень с
жёсткостью из площадей поясов, момент раскладывается в пару сил
`N = M/h`, поперечная сила идёт в решётку. Податливость решётки не
учтена — тот же открытый вопрос, что и у арки, и здесь он тем более
безобиден: прогиб прогона имеет многократный запас.

ЧТО ЗДЕСЬ ЛЕГКО ПЕРЕПУТАТЬ — грузовая ширина. Постоянная нагрузка
задана на 1 м² ПОВЕРХНОСТИ, снеговая по п. 10.1 СП 20 — на
ГОРИЗОНТАЛЬНУЮ ПРОЕКЦИЮ, ветровая нормальна к поверхности. Для наклонного
прогона это три разные ширины, и путаница даёт до 16 % на стреле 1/4.
Разведено явно в `purlin_line_loads`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import frame as frame_mod
from . import loads, norms, sections

# Верхняя граница отношения габаритов раскоса и пояса, при которой
# методика прил. Л вообще применима. СП 16.13330.2011, п. Л.2.2: формула
# (Л.1) для несущей способности стенки пояса записана «при d/D <= 0,9».
# Издание 2017 года формул узлов не даёт и отсылает к специальным
# методикам (п. 15.2.5), поэтому источник — редакция 2011.
JOINT_BETA_MAX = 0.9
JOINT_BETA_SOURCE = ("СП 16.13330.2011, прил. Л, п. Л.2.2, формула (Л.1) — "
                     "область применения d/D <= 0,9")


@dataclass(frozen=True)
class PurlinRow:
    """Один ряд прогонов: положение по дуге и нагрузки на погонный метр."""

    index: int
    x: float                 # координата от левой пяты, м
    alpha_deg: float         # наклон покрытия в этом месте
    zone: str                # ветровая зона рисунка В.5
    # Погонные нагрузки, кН/м прогона, нормально к покрытию. Нормативные и
    # расчётные хранятся ОБЕ: прочность считается по расчётным, прогиб по
    # II группе — по нормативным, и подменить одно другим тут особенно
    # легко, потому что отличаются они только множителем.
    dead_norm: float
    dead_design: float
    snow_norm: float
    snow_design: float
    wind_norm: float         # «+» давление на покрытие, «−» отсос
    wind_design: float

    @property
    def q_down(self) -> float:
        """Расчётная нагрузка «на покрытие»: постоянная + снег."""
        return self.dead_design + self.snow_design

    @property
    def q_down_norm(self) -> float:
        """То же нормативной: вход в проверку прогиба."""
        return self.dead_norm + self.snow_norm

    @property
    def q_up(self) -> float:
        """Отрыв: разгружающая постоянная против отсоса, кН/м.

        Постоянная входит с γf = 0,9 (п. 7.3 СП 20 — когда уменьшение
        веса ухудшает работу конструкции). Положительный результат
        означает, что ветер пересилил вес: прогон работает в обратную
        сторону, сжат нижний пояс.
        """
        relief = self.dead_norm * norms.GAMMA_F_DEAD_FAVOURABLE.value
        return max(0.0, -self.wind_design - relief)


@dataclass(frozen=True)
class BeamForces:
    """Усилия разрезной балки под равномерной нагрузкой."""

    q: float                 # кН/м
    span: float              # м

    @property
    def moment(self) -> float:
        """M = qL²/8, кН*м."""
        return self.q * self.span ** 2 / 8

    @property
    def shear(self) -> float:
        """Q = qL/2, кН."""
        return self.q * self.span / 2

    def deflection(self, ei: float) -> float:
        """f = 5qL⁴/(384EI), м. EI в кН*м2."""
        return 5 * self.q * self.span ** 4 / (384 * ei)


def purlin_line_loads(project: loads.Project, snow: loads.SnowCase,
                      wind: loads.WindLoad, n_purlin: int,
                      dead: loads.DeadLoad) -> list[PurlinRow]:
    """Погонные нагрузки на каждый ряд прогонов, кН/м, нормально к покрытию.

    Грузовая ширина у трёх нагрузок разная, и это не придирка:

    * постоянная задана на 1 м² поверхности -> ширина по ДУГЕ;
    * снеговая по п. 10.1 СП 20 — на горизонтальную проекцию -> ширина
      по проекции, то есть по дуге умноженная на cos(alpha);
    * ветровая нормальна к поверхности -> ширина по дуге, и раскладывать
      её не нужно, она уже нормальная.

    Вертикальные нагрузки затем проецируются на нормаль к покрытию ещё
    раз: изгибает прогон-ферму именно нормальная составляющая, скатная
    идёт на связи по покрытию и здесь не учитывается ([Вывод] — раскрепление
    подтверждает инженер).
    """
    g = project.geometry
    arc = project.arc_length
    step = arc / (n_purlin - 1)              # шаг прогонов по дуге, м
    x1, x2 = frame_mod.wind_zone_bounds(g)

    def wind_zone(x: float) -> tuple[str, float, float]:
        if x < x1:
            zones = [z for z in wind.zones
                     if z.name.startswith("свод, наветренная")]
            z = min(zones, key=lambda zz: zz.w_design)   # худший отсос
        elif x > x2:
            z = wind.zone("свод, подветренная часть")
        else:
            z = wind.zone("свод, средняя часть")
        return z.name, z.w_norm, z.w_design

    rows: list[PurlinRow] = []
    for i in range(n_purlin):
        # ряды раскладываются по дуге равномерно, как в `drawings.purlin_angles`
        s_along = arc * i / (n_purlin - 1)
        # от длины дуги к горизонтальной координате: s = R*(theta), x по хорде
        theta = s_along / g.radius - math.radians(g.alpha_max)
        x = g.span / 2 + g.radius * math.sin(theta)
        alpha = abs(math.degrees(math.atan(
            (x - g.span / 2) / math.sqrt(max(g.radius ** 2
                                             - (x - g.span / 2) ** 2, 1e-9)))))
        ca = math.cos(math.radians(alpha))

        # постоянная: ширина по дуге, вертикальная -> нормаль через cos
        q_dead_n = dead.q_norm_surface * step * ca
        q_dead_d = dead.q_design_surface * step * ca
        # снег: кПа проекции, ширина по проекции (step*cos), вертикальная,
        # значит на нормаль проецируется ещё раз — отсюда cos в квадрате
        s0 = snow.q_at(x) / project.bay                 # кПа проекции
        q_snow_n = s0 * step * ca * ca
        q_snow_d = q_snow_n * snow.gamma_f.value
        # ветер: уже нормален к поверхности, ширина по дуге
        name, w_n, w_d = wind_zone(x)
        rows.append(PurlinRow(
            index=i, x=x, alpha_deg=alpha, zone=name,
            dead_norm=q_dead_n, dead_design=q_dead_d,
            snow_norm=q_snow_n, snow_design=q_snow_d,
            wind_norm=w_n * step, wind_design=w_d * step))
    return rows


@dataclass(frozen=True)
class PurlinCheck:
    """Итог проверки прогона-фермы в самом нагруженном ряду."""

    row: PurlinRow
    height: float                     # высота фермы прогона, м
    chord: norms.Profile
    lattice: norms.Profile
    forces: BeamForces
    chord_check: sections.ElementCheck
    lattice_check: sections.ElementCheck
    deflection: float                 # м
    deflection_limit: float           # м
    mass_per_m: float                 # кг/м прогона (два пояса + решётка)

    @property
    def ok(self) -> bool:
        return (self.chord_check.ok and self.lattice_check.ok
                and self.deflection <= self.deflection_limit)


def check_purlin(project: loads.Project, row: PurlinRow, *,
                 chord: norms.Profile, lattice: norms.Profile,
                 height: float, lat_step: float, n_lat: int,
                 gamma_n_val: float, grade: str) -> PurlinCheck:
    """Проверить прогон-ферму под нагрузкой ряда `row`.

    Расчётные длины сжатого пояса: в плоскости фермы — панель решётки
    (СП 16, табл. 24), из плоскости — та же панель. [Вывод] Раскрепление
    пояса из плоскости принято обеспеченным тентом и связями по
    покрытию; без него `lef` из плоскости равнялся бы пролёту прогона.
    """
    beam = BeamForces(q=max(row.q_down, row.q_up), span=project.bay)
    n_chord = beam.moment / height                       # пара сил, кН
    d_lat = beam.shear / math.sin(math.atan(height / lat_step))

    steel_c = norms.steel_resistance(grade, chord.t)
    steel_l = norms.steel_resistance(grade, lattice.t)
    chk_c = sections.check_profile(
        "пояс", chord,
        sections.ElementForces("пояс", n_chord, n_chord, 0.0, 0.0),
        lef_in=lat_step, lef_out=lat_step, ry=steel_c.Ry,
        gamma_n_val=gamma_n_val,
        group=int(norms.structural_group("прогон", t_mm=chord.t).value))
    chk_l = sections.check_profile(
        "решётка", lattice,
        sections.ElementForces("решётка", d_lat, 0.0, 0.0, d_lat),
        lef_in=0.8 * math.hypot(height, lat_step),
        lef_out=math.hypot(height, lat_step), ry=steel_l.Ry,
        gamma_n_val=gamma_n_val,
        group=int(norms.structural_group("прогон", t_mm=lattice.t).value))

    # Приведённая жёсткость фермы прогона — та же теорема Штейнера, что и
    # у арки: два пояса на плече height.
    a_m2 = chord.A * 1e-4
    i_own = chord.Ix * 1e-8
    ei = norms.STEEL_E.value * 1e3 * 2 * (i_own + a_m2 * (height / 2) ** 2)
    # Прогиб — II группа: НОРМАТИВНЫЕ нагрузки, снег с коэффициентом 0,5
    # по табл. Д.1 СП 20, тот же, что и в РСН-6 для рамы.
    q_defl = row.dead_norm + row.snow_norm * norms.SNOW_DEFLECTION_FACTOR.value
    f = BeamForces(q=q_defl, span=project.bay).deflection(ei)
    n_lim = norms.deflection_limit(project.bay,
                                   room_height_m=project.room_height).value

    mass = 2 * chord.mass + n_lat * math.hypot(height, lat_step) \
        / project.bay * lattice.mass
    return PurlinCheck(row=row, height=height, chord=chord, lattice=lattice,
                       forces=beam, chord_check=chk_c, lattice_check=chk_l,
                       deflection=f, deflection_limit=project.bay / n_lim,
                       mass_per_m=mass)


# --------------------------------------------------------------------------
# Стеновой фахверк
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RailCheck:
    """Стеновой ригель: косой изгиб по формуле (43) СП 16.

    Ригель — сплошной профиль, а не ферма: он несёт только ветер, и
    решётчатая схема здесь утяжеляет конструкцию (расчёт ред. 2: 1,69 т
    против 1,07 т при избыточной несущей способности).

    Ориентация: большая сторона профиля лежит в горизонтальной плоскости,
    вдоль направления ветра, поэтому ветровому изгибу сопротивляется Wx,
    а весу ограждения — Wy.
    """

    profile: norms.Profile
    step: float                 # шаг ригелей по высоте, м
    m_wind: float               # момент от ветра, кН*м
    m_dead: float               # момент от веса ограждения и ригеля, кН*м
    sigma: float                # суммарное напряжение, Н/мм2
    limit: float                # Ry*gamma_c/gamma_n
    deflection: float           # горизонтальный прогиб, м
    deflection_limit: float

    @property
    def ratio(self) -> float:
        return self.sigma / self.limit

    @property
    def ok(self) -> bool:
        return self.ratio <= 1.0 and self.deflection <= self.deflection_limit


def check_wall_rail(project: loads.Project, wind: loads.WindLoad, *,
                    profile: norms.Profile, n_rail: int, cladding_q: float,
                    gamma_n_val: float, grade: str,
                    gamma_c: float = 1.0) -> RailCheck:
    """Проверить стеновой ригель на ветер и вес ограждения.

    Схема — разрезная балка пролётом в шаг рам. Ветер берётся по
    наветренной стене (табл. В.2 СП 20), она же даёт наибольшее давление.

    Прочность — формула (43) СП 16 при моментах в двух главных
    плоскостях. Бимомент отброшен: у замкнутого коробчатого сечения
    депланация практически отсутствует, секториальный член вырождается.
    В крайней точке `Mx*y/Ix = Mx/Wx`, `My*x/Iy = My/Wy`, поэтому

        sigma = Mx/Wx + My/Wy <= Ry*gamma_c/gamma_n.

    [Вывод] Предельный прогиб принят по табл. Д.1 СП 20, поз. 2а — как
    для ригелей остекления (поз. 4 отсылает к поз. 2а). Для фахверка под
    тент эстетико-психологическое требование прямо нормой не оговорено;
    принято строгое.
    """
    step = project.wall_h / n_rail
    z = wind.zone("стена наветренная")
    q_wind = abs(z.w_design) * step                    # кН/м, горизонт
    q_wind_norm = abs(z.w_norm) * step
    q_dead = (cladding_q * step + profile.mass * 9.81 / 1000)  # кН/м, вертикаль

    m_wind = BeamForces(q=q_wind, span=project.bay).moment
    m_dead = BeamForces(q=q_dead, span=project.bay).moment

    steel = norms.steel_resistance(grade, profile.t)
    # ветер изгибает вокруг вертикальной оси -> сопротивляется Wx (большая
    # сторона в плане), вес — вокруг горизонтальной -> Wy
    sigma = m_wind * 1e6 / (profile.Wx * 1e3) + m_dead * 1e6 / (profile.Wy * 1e3)

    ei = norms.STEEL_E.value * 1e3 * profile.Ix * 1e-8
    f = BeamForces(q=q_wind_norm, span=project.bay).deflection(ei)
    n_lim = norms.deflection_limit(project.bay,
                                   room_height_m=project.room_height).value

    return RailCheck(profile=profile, step=step, m_wind=m_wind, m_dead=m_dead,
                     sigma=sigma, limit=steel.Ry * gamma_c / gamma_n_val,
                     deflection=f, deflection_limit=project.bay / n_lim)


# --------------------------------------------------------------------------
# Подбор перебором
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SecondaryResult:
    """Вторичные элементы объекта: прогоны и фахверк."""

    purlin: PurlinCheck
    rail: RailCheck
    rows: tuple[PurlinRow, ...]

    @property
    def ok(self) -> bool:
        return self.purlin.ok and self.rail.ok


def pick_secondary(project: loads.Project, snow: loads.SnowCase,
                   wind: loads.WindLoad, dead: loads.DeadLoad, *,
                   gamma_n_val: float) -> SecondaryResult:
    """Подобрать прогон-ферму и стеновой ригель перебором сортамента.

    Пояса прогона прямоугольные (□60x40 и подобные), поэтому перебор
    идёт без ограничения `squares_only`: проверить их стало можно с тех
    пор, как в сортаменте появился `iy`.
    """
    rows = purlin_line_loads(project, snow, wind, project.n_purlin, dead)
    worst = max(rows, key=lambda r: max(r.q_down, r.q_up))
    beam = BeamForces(q=max(worst.q_down, worst.q_up), span=project.bay)

    h, step_lat = project.purlin_h, project.purlin_lat_step
    n_chord = beam.moment / h
    d_lat = beam.shear / math.sin(math.atan(h / step_lat))
    l_diag = math.hypot(h, step_lat)

    # Голый перебор по несущей способности выбирает ▭50x25x3: формально
    # проходит, но к полке шириной 25 мм раскос бесфасоночно не приварить.
    # Ограничение на это есть В НОРМЕ, а не только в здравом смысле:
    # п. Л.2.2 прил. Л СП 16.13330.2011 применяет формулу (Л.1) для стенки
    # пояса при d/D <= 0,9, где D — габарит пояса, d — габарит раскоса.
    # Раскос вровень с поясом методикой не покрыт вовсе, поэтому решётка
    # подбирается не крупнее 0,9 пояса. Сама проверка узла на
    # продавливание — впереди; здесь соблюдается лишь область её действия.
    # Пояс и решётка подбираются ПАРОЙ. Самый лёгкий проходящий пояс —
    # □40x40x3, но под него не существует решётки с d/D <= 0,9: 0,9*40 =
    # 36 мм, а минимальный профиль ГОСТ 30245 — 40x40. Значит пояс надо
    # поднимать, пока совместимая решётка не появится, а не выбирать его
    # изолированно.
    chord_pool = tuple(pr for pr in norms.sortament() if min(pr.b, pr.h) >= 40)
    _best, chord_checked = sections.pick(
        "пояс", sections.ElementForces("пояс", n_chord, n_chord, 0.0, 0.0),
        lef_in=step_lat, lef_out=step_lat, grade=project.steel_grade,
        gamma_n_val=gamma_n_val, kc_class=project.kc_class,
        squares_only=False, candidates=chord_pool)

    chord = lat = None
    for cand in sorted((c for c in chord_checked if c.ok),
                       key=lambda c: c.mass_per_m):
        lat_pool = tuple(pr for pr in norms.sortament()
                         if pr.b <= JOINT_BETA_MAX * cand.profile.b
                         and pr.h <= JOINT_BETA_MAX * cand.profile.h)
        if not lat_pool:
            continue
        found, _ = sections.pick(
            "решётка",
            sections.ElementForces("решётка", d_lat, 0.0, 0.0, d_lat),
            lef_in=0.8 * l_diag, lef_out=l_diag, grade=project.steel_grade,
            gamma_n_val=gamma_n_val, kc_class=project.kc_class,
            squares_only=False, candidates=lat_pool)
        if found is not None:
            chord, lat = cand, found
            break
    if chord is None or lat is None:
        raise norms.OutOfScope(
            "сортамент исчерпан для прогона — менять высоту фермы, шаг "
            "решётки или число рядов, занижать проверки нельзя")

    purlin = check_purlin(project, worst, chord=chord.profile,
                          lattice=lat.profile, height=h, lat_step=step_lat,
                          n_lat=int(round(project.bay / step_lat)) + 1,
                          gamma_n_val=gamma_n_val, grade=project.steel_grade)

    cladding = sum(it.q for it in project.roof if "ент" in it.name)
    rail = None
    for p in norms.sortament():
        if p.t < 3.0:
            continue
        try:
            candidate = check_wall_rail(
                project, wind, profile=p, n_rail=project.n_wall_rail,
                cladding_q=cladding, gamma_n_val=gamma_n_val,
                grade=project.steel_grade)
        except norms.OutOfScope:
            continue
        if candidate.ok:
            rail = candidate
            break                      # сортамент отсортирован по массе
    if rail is None:
        raise norms.OutOfScope("сортамент исчерпан для стенового ригеля")

    return SecondaryResult(purlin=purlin, rail=rail, rows=tuple(rows))
