"""Узлы ферм из ГСП: продавливание стенки пояса, прил. Л СП 16.13330.2011.

ПОЧЕМУ РЕДАКЦИЯ 2011, А НЕ ДЕЙСТВУЮЩАЯ. СП 16.13330.2017 в п. 15.2.5
требует проверять узлы с непосредственным примыканием, но самих формул
не даёт. Приложение Л редакции 2011 их содержит и служит методикой — так
это и записано в реестре источников.

ФОРМУЛЫ СНЯТЫ С РЕНДЕРА СТРАНИЦ 210-211: текстовый слой издания съел все
обозначения, и по нему формулу восстановить нельзя. Расшифровка:

    (Л.1)  (N + 1,5M/d_b)·(0,4 + 1,8g/b)·f·sin α
           ------------------------------------------------  <= 1
           γc·γd·γD·Ry·t²·(b + g + sqrt(2Df))

где N и M — усилие и момент в примыкающем раскосе; D и D_b — ширина и
высота ПОЯСА; d и d_b — то же РАСКОСА; t — толщина стенки пояса; Ry —
расчётное сопротивление стали пояса; α — угол примыкания;
b = d_b/sin α — длина участка линии пересечения раскоса с поясом вдоль
оси пояса; g — ПОЛОВИНА зазора между смежными стенками соседних
раскосов; f = (D − d)/2.

Коэффициенты: γd = 1,2 при растяжении в раскосе и 1,0 иначе;
γD = 1,5 − |F|/(A·Ry) при сжатии в поясе и |F|/(A·Ry) > 0,5, иначе 1,0.

Область применения — не формальность: (Л.1) записана «при d/D <= 0,9 и
g/b <= 0,25». За этими границами работают (Л.2) или (Л.3), и молча
применять (Л.1) нельзя.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import norms

SOURCE_L1 = "СП 16.13330.2011, прил. Л, п. Л.2.2, формула (Л.1), с. 210"
SOURCE_L2 = "СП 16.13330.2011, прил. Л, п. Л.2.3, формула (Л.2), с. 211"
SOURCE_L4 = "СП 16.13330.2011, прил. Л, п. Л.2.5, формула (Л.4), с. 211"

BETA_MAX = 0.9          # d/D, граница применимости (Л.1)
GAP_RATIO_MAX = 0.25    # g/b, граница между (Л.1) и (Л.2)


@dataclass(frozen=True)
class JointCheck:
    """Узел примыкания раскоса к поясу."""

    formula: str            # какая формула применена
    ratio: float            # левая часть неравенства, <= 1
    beta: float             # d/D
    gap_ratio: float        # g/b
    b: float                # длина следа раскоса вдоль пояса, мм
    f: float                # (D - d)/2, мм
    gamma_d: float
    gamma_D: float
    lattice_ratio: float    # (Л.4) — несущая способность самого раскоса
    source: str

    @property
    def ok(self) -> bool:
        return self.ratio <= 1.0 and self.lattice_ratio <= 1.0


def punching(chord: norms.Profile, lattice: norms.Profile, *,
             n_brace: float, alpha_deg: float, gap: float,
             chord_force: float, ry_chord: float, ry_lattice: float,
             m_brace: float = 0.0, gamma_c: float = 1.0) -> JointCheck:
    """Стенка пояса на продавливание и раскос вблизи примыкания.

    Единицы: усилия кН, моменты кН*м, размеры профилей мм, Ry Н/мм2.
    `gap` — ПОЛНЫЙ зазор между стенками соседних раскосов, мм (в норме
    он подписан как 2g). `n_brace` и `chord_force` — усилия СО ЗНАКОМ,
    сжатие отрицательно, как во всём остальном движке. Знак раскоса
    решает γd (1,2 при растяжении), и подать сюда модуль сжатия значит
    получить запас на 20 % больше несуществующего.

    Момент в раскосе по умолчанию нулевой: в расчётной схеме фермы узлы
    шарнирные, а момент от жёсткости узлов по п. 15.2.2 отдельно не
    определялся. [Вывод] Для лёгкой фермы это обычное допущение, но
    оно допущение.
    """
    d, d_b = lattice.b, lattice.h
    big_d, big_d_b = chord.b, chord.h
    t = chord.t
    alpha = math.radians(alpha_deg)

    beta = d / big_d
    b = d_b / math.sin(alpha)
    g = gap / 2
    f = (big_d - d) / 2
    gap_ratio = g / b

    if beta > BETA_MAX:
        raise norms.OutOfScope(
            f"d/D = {beta:.2f} > {BETA_MAX}: узел вне области действия "
            f"формул (Л.1) и (Л.2). Боковую стенку при d/D > 0,85 "
            f"проверяют по (Л.3), она здесь не реализована — схема узла "
            f"требует отдельного решения инженера.")

    gamma_d = 1.2 if n_brace > 0 else 1.0        # растяжение в раскосе
    # ВНИМАНИЕ: γd стоит в ЗНАМЕНАТЕЛЕ, то есть растянутый раскос по
    # прил. Л даёт узлу БОЛЬШУЮ несущую способность, чем сжатый.
    # Это буква нормы; путать знак нельзя, иначе сжатый раскос
    # получит чужую поблажку.
    # γD: только при СЖАТИИ в поясе и |F|/(A*Ry) > 0,5
    util = abs(chord_force) * 1e3 / (chord.A * 1e2 * ry_chord)
    gamma_D = 1.5 - util if (chord_force < 0 and util > 0.5) else 1.0

    n_h = abs(n_brace) * 1e3                      # кН -> Н
    m_nmm = abs(m_brace) * 1e6                    # кН*м -> Н*мм
    lhs_top = (n_h + (1.5 if gap_ratio <= GAP_RATIO_MAX else 1.7)
               * m_nmm / d_b)

    if gap_ratio <= GAP_RATIO_MAX:
        formula, source = "(Л.1)", SOURCE_L1
        numerator = lhs_top * (0.4 + 1.8 * gap_ratio) * f * math.sin(alpha)
        denominator = (gamma_c * gamma_d * gamma_D * ry_chord * t ** 2
                       * (b + g + math.sqrt(2 * big_d * f)))
    else:
        formula, source = "(Л.2)", SOURCE_L2
        numerator = lhs_top * f * math.sin(alpha)
        denominator = (gamma_c * gamma_d * gamma_D * ry_chord * t ** 2
                       * (b + 2 * math.sqrt(2 * big_d * f)))

    ratio = numerator / denominator

    # (Л.4): несущая способность самого раскоса вблизи примыкания.
    # k здесь — тот же коэффициент тонкостенности, что и в (Л.3): при
    # D_b/t >= 25 он равен 0,8, иначе 1,0.
    k = 0.8 if big_d_b / t >= 25 else 1.0
    lat_num = ((n_h + 0.5 * m_nmm / d_b) * (1.4 + 0.018 * big_d / t)
               * math.sin(alpha))
    lat_den = gamma_c * gamma_d * k * ry_lattice * (lattice.A * 1e2)
    return JointCheck(
        formula=formula, ratio=ratio, beta=beta, gap_ratio=gap_ratio,
        b=b, f=f, gamma_d=gamma_d, gamma_D=gamma_D,
        lattice_ratio=lat_num / lat_den,
        source=f"{source}; {SOURCE_L4} для раскоса")


# --------------------------------------------------------------------------
# Вторая опора: EN 1993-1-8, табл. 7.12
# --------------------------------------------------------------------------
#
# Решённого числового примера узла ГСП в источниках нет, и сверять
# расшифровку (Л.1) не с чем — кроме независимой методики. ТКП EN
# 1993-1-8-2009, табл. 7.12 (с. 109 издания) даёт для K-узла с зазором
# из прямоугольных труб местный изгиб лицевой поверхности пояса:
#
#     N_i,Rd = 8,9 * k_n * f_y0 * t0^2 * sqrt(gamma) / sin(theta)
#              * (b1 + b2 + h1 + h2) / (4 b0) / gamma_M5
#
# где gamma = b0/(2 t0), beta = (b1+b2+h1+h2)/(4 b0),
# k_n = 1,3 − 0,4 n / beta <= 1,0 при сжатии в поясе (n > 0) и 1,0 при
# растяжении, n = sigma_0/f_y0.
#
# Это НЕ проверка по EN вместо СП: считать надо по СП. Это опора, на
# которой ловится ошибка в расшифровке. Она уже сработала — поймала
# перепутанный знак усилия в раскосе: с модулем сжатия вместо
# отрицательного числа γd давал узлу чужие 20 %, и расхождение методик
# было 1,43 вместо 1,19.
EN_SOURCE = ("ТКП EN 1993-1-8-2009, табл. 7.12, местный изгиб лицевой "
             "поверхности пояса, K-узел с зазором")


def en_chord_face_capacity(chord: norms.Profile, lattice: norms.Profile, *,
                           alpha_deg: float, chord_force: float,
                           fy_chord: float, gamma_m5: float = 1.0) -> float:
    """Несущая способность лицевой поверхности пояса по EN, кН.

    `chord_force` — со знаком, сжатие отрицательно. `fy_chord` —
    предел текучести (нормативное сопротивление), а не расчётное: EN
    оперирует характеристическим значением.
    """
    b0, t0 = chord.b, chord.t
    b1 = b2 = lattice.b
    h1 = h2 = lattice.h
    theta = math.radians(alpha_deg)

    gamma = b0 / (2 * t0)
    beta = (b1 + b2 + h1 + h2) / (4 * b0)
    sigma0 = abs(chord_force) * 1e3 / (chord.A * 1e2)
    n = sigma0 / fy_chord if chord_force < 0 else 0.0   # n > 0 — сжатие
    k_n = min(1.3 - 0.4 * n / beta, 1.0) if n > 0 else 1.0

    n_rd = (8.9 * k_n * fy_chord * t0 ** 2 * math.sqrt(gamma)
            / math.sin(theta) * beta / gamma_m5)
    return n_rd / 1e3
