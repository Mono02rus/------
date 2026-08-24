#!/usr/bin/env python3
"""
Генератор чертежей арочного ангара для AutoCAD.

Создаёт два DXF-файла:
  * <prefix>_KM_2D.dxf  — комплект КМ: поперечная рама, продольный фасад, план
  * <prefix>_3D.dxf     — пространственный каркас осевыми линиями

Единицы модели — миллиметры, масштаб 1:1. Размерный и текстовый стили
рассчитаны на печать в масштабе 1:100.

Требуется: ezdxf >= 1.0  (pip install ezdxf)

Пример:
    python3 angar_dxf.py
    python3 angar_dxf.py --span 15000 --length 24000 --rise 3750 --bay 6000
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import ezdxf
from ezdxf.enums import TextEntityAlignment


# --------------------------------------------------------------------------
# Параметры
# --------------------------------------------------------------------------

@dataclass
class Params:
    """Геометрия и сортамент. Все линейные размеры — в миллиметрах."""

    # Габариты
    span: float = 12000.0        # пролёт (между осями стоек)
    length: float = 20000.0      # длина здания
    wall_h: float = 5000.0       # высота стойки (отметка пяты арки)
    rise: float = 3000.0         # стрела подъёма арки
    bay: float = 5000.0          # шаг арок

    # Сортамент
    arch_h: float = 248.0        # высота сечения арки (25Б1)
    col_h: float = 248.0         # высота сечения стойки (25Б1)
    purlin_h: float = 120.0      # прогон 120x120x4
    tie_d: float = 30.0          # затяжка Ø30
    brace_d: float = 20.0        # связи Ø20

    # Компоновка
    n_purlin: int = 11           # число рядов прогонов по дуге
    n_hanger: int = 3            # число подвесок затяжки
    n_wall_rail: int = 4         # число рядов стенового фахверка

    # Фундамент
    fnd_w: float = 1200.0        # ширина подошвы
    fnd_t: float = 400.0         # толщина подошвы
    fnd_depth: float = 1900.0    # глубина заложения (низ подошвы)
    pier_w: float = 600.0        # сторона подколонника

    # Оформление
    txt_h: float = 250.0         # высота основного текста
    txt_h_big: float = 500.0     # высота заголовков видов
    axis_r: float = 400.0        # радиус кружка оси
    font: str = "ISOCPEUR.TTF"   # шрифт (заменить при отсутствии)

    # --- производные величины -------------------------------------------
    R: float = field(init=False)
    half_angle: float = field(init=False)   # полуугол дуги, градусы
    arc_cy: float = field(init=False)       # ордината центра дуги
    arc_len: float = field(init=False)
    n_bays: int = field(init=False)
    n_arch: int = field(init=False)

    def __post_init__(self) -> None:
        s, f = self.span, self.rise
        self.R = (s ** 2 / 4 + f ** 2) / (2 * f)
        self.half_angle = math.degrees(math.asin((s / 2) / self.R))
        self.arc_cy = self.wall_h - (self.R - f)
        self.arc_len = self.R * math.radians(2 * self.half_angle)
        self.n_bays = max(1, round(self.length / self.bay))
        self.n_arch = self.n_bays + 1

    # Точка на оси арки по полярному углу (отсчёт от центра дуги)
    def arc_pt(self, ang_deg: float, ox: float = 0.0, oy: float = 0.0):
        a = math.radians(ang_deg)
        return (ox + self.R * math.cos(a), oy + self.arc_cy + self.R * math.sin(a))

    # Углы узлов прогонов, от левой пяты к правой
    def purlin_angles(self) -> list[float]:
        a0 = 90.0 + self.half_angle          # левая пята
        a1 = 90.0 - self.half_angle          # правая пята
        n = self.n_purlin
        return [a0 + (a1 - a0) * i / (n - 1) for i in range(n)]

    def bay_y(self, i: int) -> float:
        """Ордината i-й оси в продольном направлении."""
        return self.length * i / self.n_bays


# --------------------------------------------------------------------------
# Слои и стили
# --------------------------------------------------------------------------

LAYERS = [
    # имя,            цвет ACI, тип линии,  вес линии (0.01 мм)
    ("0-ОСИ",           1, "CENTER",     18),
    ("1-КАРКАС",        7, "CONTINUOUS", 50),
    ("2-ПРОГОНЫ",       3, "CONTINUOUS", 25),
    ("3-СВЯЗИ",        30, "CONTINUOUS", 25),
    ("4-ЗАТЯЖКИ",       6, "CONTINUOUS", 35),
    ("5-ФУНДАМЕНТЫ",    8, "CONTINUOUS", 35),
    ("6-РАЗМЕРЫ",       4, "CONTINUOUS", 13),
    ("7-ТЕКСТ",         7, "CONTINUOUS", 18),
    ("8-ГРУНТ",         8, "CONTINUOUS", 13),
    ("9-ФАХВЕРК",       5, "CONTINUOUS", 25),
]

DIMSTYLE = "ГОСТ-100"
TEXTSTYLE = "ГОСТ"


def setup_doc(p: Params):
    """Создаёт документ с слоями, текстовым и размерным стилями."""
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = 4      # миллиметры
    doc.header["$LTSCALE"] = 50
    doc.header["$MEASUREMENT"] = 1   # метрическая

    for name, color, ltype, lw in LAYERS:
        doc.layers.add(name, color=color, linetype=ltype, lineweight=lw)

    if TEXTSTYLE not in doc.styles:
        doc.styles.add(TEXTSTYLE, font=p.font)

    ds = doc.dimstyles.duplicate_entry("EZDXF", DIMSTYLE)
    ds.dxf.dimtxsty = TEXTSTYLE
    ds.dxf.dimtxt = p.txt_h          # высота размерного текста
    ds.dxf.dimasz = p.txt_h          # размер засечки
    ds.dxf.dimexe = p.txt_h * 0.5    # вынос выносной за размерную
    ds.dxf.dimexo = p.txt_h * 0.8    # отступ выносной от объекта
    ds.dxf.dimgap = p.txt_h * 0.4
    ds.dxf.dimdli = p.txt_h * 3      # интервал размерных цепочек
    ds.dxf.dimtad = 1                # текст над размерной линией
    ds.dxf.dimdec = 0                # без десятичных знаков
    ds.dxf.dimlunit = 2
    ds.dxf.dimlfac = 1.0             # базовый стиль EZDXF задаёт 100 — сбросить
    doc.header["$DIMLFAC"] = 1.0
    ds.dxf.dimblk = "ARCHTICK"       # засечки вместо стрелок
    ds.dxf.dimtih = 0
    ds.dxf.dimtoh = 0
    return doc


# --------------------------------------------------------------------------
# Примитивы оформления
# --------------------------------------------------------------------------

def text(msp, s, pos, h, layer="7-ТЕКСТ",
         align=TextEntityAlignment.MIDDLE_CENTER, rotation=0.0):
    t = msp.add_text(s, height=h,
                     dxfattribs={"layer": layer, "style": TEXTSTYLE,
                                 "rotation": rotation})
    t.set_placement(pos, align=align)
    return t


def axis_bubble(msp, pos, label, r):
    """Кружок оси с буквенно-цифровой маркировкой."""
    msp.add_circle(pos, r, dxfattribs={"layer": "0-ОСИ", "linetype": "CONTINUOUS"})
    text(msp, label, pos, r * 1.0)


def level_mark(msp, x, y, label, p: Params, to_right=True):
    """Отметка уровня: полка с треугольником и подписью."""
    d = p.txt_h * 1.6
    sgn = 1 if to_right else -1
    tip = (x, y)
    msp.add_lwpolyline(
        [(x - d * 0.6, y + d), (x + d * 0.6, y + d), tip],
        close=True, dxfattribs={"layer": "6-РАЗМЕРЫ"})
    shelf_end = x + sgn * d * 5
    msp.add_line((x, y + d), (shelf_end, y + d), dxfattribs={"layer": "6-РАЗМЕРЫ"})
    align = (TextEntityAlignment.BOTTOM_RIGHT if to_right
             else TextEntityAlignment.BOTTOM_LEFT)
    text(msp, label, (shelf_end, y + d * 1.3), p.txt_h, align=align)


def leader(msp, target, corner, p: Params, label, to_right=True):
    """Выноска с полкой: линия от элемента к полке, текст над полкой."""
    sgn = 1 if to_right else -1
    shelf_end = (corner[0] + sgn * p.txt_h * 6, corner[1])
    msp.add_lwpolyline([target, corner, shelf_end],
                       dxfattribs={"layer": "6-РАЗМЕРЫ"})
    align = (TextEntityAlignment.BOTTOM_LEFT if to_right
             else TextEntityAlignment.BOTTOM_RIGHT)
    text(msp, label, (corner[0] + sgn * p.txt_h * 0.5, corner[1] + p.txt_h * 0.3),
         p.txt_h, align=align)


def dim_h(msp, p1, p2, base_y, p: Params, text_override=None):
    """Горизонтальный линейный размер. '<>' — подстановка измеренного значения."""
    d = msp.add_linear_dim(base=(0, base_y), p1=p1, p2=p2,
                           dimstyle=DIMSTYLE, text=text_override or "<>",
                           dxfattribs={"layer": "6-РАЗМЕРЫ"})
    d.render()
    return d


def dim_v(msp, p1, p2, base_x, p: Params, text_override=None):
    """Вертикальный линейный размер."""
    d = msp.add_linear_dim(base=(base_x, 0), p1=p1, p2=p2, angle=90,
                           dimstyle=DIMSTYLE, text=text_override or "<>",
                           dxfattribs={"layer": "6-РАЗМЕРЫ"})
    d.render()
    return d


def hatch_ground(msp, x0, x1, y, p: Params):
    """Условное обозначение грунта: линия земли с наклонными штрихами."""
    msp.add_line((x0, y), (x1, y), dxfattribs={"layer": "8-ГРУНТ"})
    step, ln = p.txt_h * 2, p.txt_h * 1.2
    x = x0
    while x < x1:
        msp.add_line((x, y), (x - ln * 0.7, y - ln * 0.7),
                     dxfattribs={"layer": "8-ГРУНТ"})
        x += step


# --------------------------------------------------------------------------
# Вид 1. Поперечная рама
# --------------------------------------------------------------------------

def draw_frame(msp, p: Params, ox: float, oy: float):
    half = p.span / 2
    ha = p.arch_h / 2
    hc = p.col_h / 2
    top = p.wall_h + p.rise

    # --- разбивочные оси
    for sgn, name in ((-1, "А"), (1, "Б")):
        x = ox + sgn * half
        msp.add_line((x, oy - p.fnd_depth - 2500), (x, oy + top + 2000),
                     dxfattribs={"layer": "0-ОСИ"})
        axis_bubble(msp, (x, oy + top + 2000 + p.axis_r), name, p.axis_r)
    msp.add_line((ox, oy + p.arc_cy - 1000), (ox, oy + top + 1500),
                 dxfattribs={"layer": "0-ОСИ"})

    # --- арка: ось и габарит сечения
    a0, a1 = 90 - p.half_angle, 90 + p.half_angle
    for r, lay, lt in ((p.R, "0-ОСИ", "CENTER"),
                       (p.R - ha, "1-КАРКАС", "CONTINUOUS"),
                       (p.R + ha, "1-КАРКАС", "CONTINUOUS")):
        msp.add_arc((ox, oy + p.arc_cy), r, a0, a1,
                    dxfattribs={"layer": lay, "linetype": lt})
    # торцы сечения арки в пятах
    for ang in (a0, a1):
        pi = p.arc_pt(ang, ox, oy)
        ux, uy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        msp.add_line((pi[0] - ux * ha, pi[1] - uy * ha),
                     (pi[0] + ux * ha, pi[1] + uy * ha),
                     dxfattribs={"layer": "1-КАРКАС"})

    # --- стойки
    for sgn in (-1, 1):
        x = ox + sgn * half
        msp.add_lwpolyline(
            [(x - hc, oy), (x + hc, oy), (x + hc, oy + p.wall_h),
             (x - hc, oy + p.wall_h)],
            close=True, dxfattribs={"layer": "1-КАРКАС"})
        msp.add_line((x, oy), (x, oy + p.wall_h),
                     dxfattribs={"layer": "0-ОСИ"})

    # --- затяжка и подвески
    msp.add_line((ox - half, oy + p.wall_h), (ox + half, oy + p.wall_h),
                 dxfattribs={"layer": "4-ЗАТЯЖКИ"})
    for i in range(1, p.n_hanger + 1):
        x = ox - half + p.span * i / (p.n_hanger + 1)
        dx = x - ox
        y_arc = oy + p.arc_cy + math.sqrt(max(p.R ** 2 - dx ** 2, 0.0))
        msp.add_line((x, oy + p.wall_h), (x, y_arc),
                     dxfattribs={"layer": "4-ЗАТЯЖКИ"})

    # --- прогоны (сечения квадратами по нормали к дуге)
    s = p.purlin_h / 2
    for ang in p.purlin_angles():
        cx, cy = p.arc_pt(ang, ox, oy)
        ux, uy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        px, py = -uy, ux                      # касательная
        c0x, c0y = cx + ux * (ha + s), cy + uy * (ha + s)
        pts = [(c0x + ux * s + px * s, c0y + uy * s + py * s),
               (c0x + ux * s - px * s, c0y + uy * s - py * s),
               (c0x - ux * s - px * s, c0y - uy * s - py * s),
               (c0x - ux * s + px * s, c0y - uy * s + py * s)]
        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "2-ПРОГОНЫ"})

    # --- фундаменты
    fw, ft, fd, pw = p.fnd_w / 2, p.fnd_t, p.fnd_depth, p.pier_w / 2
    for sgn in (-1, 1):
        x = ox + sgn * half
        msp.add_lwpolyline(
            [(x - fw, oy - fd), (x + fw, oy - fd),
             (x + fw, oy - fd + ft), (x - fw, oy - fd + ft)],
            close=True, dxfattribs={"layer": "5-ФУНДАМЕНТЫ"})
        msp.add_lwpolyline(
            [(x - pw, oy - fd + ft), (x + pw, oy - fd + ft),
             (x + pw, oy), (x - pw, oy)],
            close=True, dxfattribs={"layer": "5-ФУНДАМЕНТЫ"})

    # --- линия земли
    hatch_ground(msp, ox - half - 3000, ox + half + 3000, oy, p)

    # --- размеры
    dim_h(msp, (ox - half, oy), (ox + half, oy), oy - p.fnd_depth - 2000, p)
    dim_v(msp, (ox + half, oy), (ox + half, oy + p.wall_h), ox + half + 2500, p)
    dim_v(msp, (ox, oy + p.wall_h), (ox, oy + top), ox + half + 2500, p)
    dim_v(msp, (ox + half, oy), (ox + half, oy + top), ox + half + 6000, p)
    dim_h(msp, (ox + half - p.fnd_w / 2, oy - p.fnd_depth),
          (ox + half + p.fnd_w / 2, oy - p.fnd_depth),
          oy - p.fnd_depth - 900, p)

    # радиус арки — короткой выноской наружу от дуги
    r_in = p.arc_pt(105.0, ox, oy)
    r_out = ((r_in[0] - ox) * 1.12 + ox, (r_in[1] - oy - p.arc_cy) * 1.12
             + oy + p.arc_cy)
    leader(msp, r_in, r_out, p, f"R{p.R:.0f}", to_right=False)

    # --- отметки уровней
    level_mark(msp, ox, oy + top, f"+{top / 1000:.3f}", p)
    level_mark(msp, ox - half - 1200, oy + p.wall_h, f"+{p.wall_h / 1000:.3f}",
               p, to_right=False)
    level_mark(msp, ox - half - 1200, oy, "±0.000", p, to_right=False)
    level_mark(msp, ox - half - 1200, oy - p.fnd_depth,
               f"-{p.fnd_depth / 1000:.3f}", p, to_right=False)

    # --- выноски профилей
    leader(msp, p.arc_pt(122.0, ox, oy), (ox - half - 2000, oy + top - 500),
           p, "Арка 25Б1", to_right=False)
    leader(msp, (ox + half + p.col_h / 2, oy + p.wall_h * 0.45),
           (ox + half + 1800, oy + p.wall_h * 0.60), p, "Стойка 25Б1")
    leader(msp, (ox - p.span * 0.15, oy + p.wall_h),
           (ox - p.span * 0.15, oy + p.wall_h - 1600), p,
           f"Затяжка Ø{p.tie_d:.0f}, {p.n_hanger} подвески", to_right=False)
    leader(msp, p.arc_pt(72.0, ox, oy),
           (ox + half * 0.70, oy + top + 1200), p,
           f"Прогон {p.purlin_h:.0f}×{p.purlin_h:.0f}×4, "
           f"{p.n_purlin} рядов")

    text(msp, "ПОПЕРЕЧНАЯ РАМА  М 1:100",
         (ox, oy - p.fnd_depth - 4200), p.txt_h_big)


# --------------------------------------------------------------------------
# Вид 2. Продольный фасад
# --------------------------------------------------------------------------

def draw_elevation(msp, p: Params, ox: float, oy: float):
    L, top = p.length, p.wall_h + p.rise
    hc = p.col_h / 2

    for i in range(p.n_arch):
        y = ox + p.bay_y(i)
        msp.add_line((y, oy - p.fnd_depth - 1500), (y, oy + top + 2000),
                     dxfattribs={"layer": "0-ОСИ"})
        axis_bubble(msp, (y, oy + top + 2000 + p.axis_r), str(i + 1), p.axis_r)
        msp.add_lwpolyline(
            [(y - hc, oy), (y + hc, oy), (y + hc, oy + p.wall_h),
             (y - hc, oy + p.wall_h)],
            close=True, dxfattribs={"layer": "1-КАРКАС"})

    # контур: линия пят арок и линия конька (проекция свода)
    msp.add_line((ox, oy + p.wall_h), (ox + L, oy + p.wall_h),
                 dxfattribs={"layer": "1-КАРКАС"})
    msp.add_line((ox, oy + top), (ox + L, oy + top),
                 dxfattribs={"layer": "1-КАРКАС"})
    for x in (ox, ox + L):
        msp.add_line((x, oy + p.wall_h), (x, oy + top),
                     dxfattribs={"layer": "1-КАРКАС"})

    # стеновой фахверк
    for j in range(1, p.n_wall_rail + 1):
        y = oy + p.wall_h * j / (p.n_wall_rail + 1)
        msp.add_line((ox, y), (ox + L, y), dxfattribs={"layer": "9-ФАХВЕРК"})

    # вертикальные связи в крайних панелях
    for b in (0, p.n_bays - 1):
        x0, x1 = ox + p.bay_y(b), ox + p.bay_y(b + 1)
        msp.add_line((x0, oy), (x1, oy + p.wall_h), dxfattribs={"layer": "3-СВЯЗИ"})
        msp.add_line((x1, oy), (x0, oy + p.wall_h), dxfattribs={"layer": "3-СВЯЗИ"})

    hatch_ground(msp, ox - 2000, ox + L + 2000, oy, p)

    dim_h(msp, (ox, oy), (ox + p.bay, oy), oy - 2400, p)
    for i in range(1, p.n_bays):
        dim_h(msp, (ox + p.bay_y(i), oy), (ox + p.bay_y(i + 1), oy), oy - 2400, p)
    dim_h(msp, (ox, oy), (ox + L, oy), oy - 3800, p)
    dim_v(msp, (ox + L, oy), (ox + L, oy + p.wall_h), ox + L + 2200, p)
    dim_v(msp, (ox + L, oy + p.wall_h), (ox + L, oy + top), ox + L + 2200, p)

    leader(msp, (ox + p.bay * 0.5, oy + p.wall_h * 0.5),
           (ox + p.bay * 0.5, oy - 1200), p,
           f"Связи Ø{p.brace_d:.0f} с натяжной муфтой")

    text(msp, "ФАСАД ПРОДОЛЬНЫЙ  М 1:100",
         (ox + L / 2, oy - 5400), p.txt_h_big)


# --------------------------------------------------------------------------
# Вид 3. План
# --------------------------------------------------------------------------

def draw_plan(msp, p: Params, ox: float, oy: float):
    L, S, half = p.length, p.span, p.span / 2

    # оси: продольные (А/Б) и поперечные (1..n)
    for sgn, name in ((-1, "А"), (1, "Б")):
        y = oy + sgn * half
        msp.add_line((ox - 2500, y), (ox + L + 2500, y),
                     dxfattribs={"layer": "0-ОСИ"})
        axis_bubble(msp, (ox - 2500 - p.axis_r, y), name, p.axis_r)
    for i in range(p.n_arch):
        x = ox + p.bay_y(i)
        msp.add_line((x, oy - half - 2500), (x, oy + half + 2500),
                     dxfattribs={"layer": "0-ОСИ"})
        axis_bubble(msp, (x, oy + half + 2500 + p.axis_r), str(i + 1), p.axis_r)

    # арки в плане
    for i in range(p.n_arch):
        x = ox + p.bay_y(i)
        msp.add_line((x, oy - half), (x, oy + half),
                     dxfattribs={"layer": "1-КАРКАС"})

    # фундаменты
    fw = p.fnd_w / 2
    for i in range(p.n_arch):
        x = ox + p.bay_y(i)
        for sgn in (-1, 1):
            y = oy + sgn * half
            msp.add_lwpolyline(
                [(x - fw, y - fw), (x + fw, y - fw),
                 (x + fw, y + fw), (x - fw, y + fw)],
                close=True, dxfattribs={"layer": "5-ФУНДАМЕНТЫ"})

    # прогоны кровли в плане (проекция узлов дуги на горизонталь)
    for ang in p.purlin_angles():
        x_off = p.R * math.cos(math.radians(ang))
        msp.add_line((ox, oy + x_off), (ox + L, oy + x_off),
                     dxfattribs={"layer": "2-ПРОГОНЫ"})

    # связи по покрытию в крайних панелях
    for b in (0, p.n_bays - 1):
        x0, x1 = ox + p.bay_y(b), ox + p.bay_y(b + 1)
        msp.add_line((x0, oy - half), (x1, oy + half),
                     dxfattribs={"layer": "3-СВЯЗИ"})
        msp.add_line((x1, oy - half), (x0, oy + half),
                     dxfattribs={"layer": "3-СВЯЗИ"})

    dim_h(msp, (ox, oy - half), (ox + p.bay, oy - half), oy - half - 2200, p)
    for i in range(1, p.n_bays):
        dim_h(msp, (ox + p.bay_y(i), oy - half), (ox + p.bay_y(i + 1), oy - half),
              oy - half - 2200, p)
    dim_h(msp, (ox, oy - half), (ox + L, oy - half), oy - half - 3600, p)
    dim_v(msp, (ox + L, oy - half), (ox + L, oy + half), ox + L + 2200, p)

    leader(msp, (ox + p.bay * 0.5, oy + half * 0.4),
           (ox + p.bay * 0.5, oy + half + 1400), p,
           "Связи по покрытию Ø20")

    text(msp, "ПЛАН НА ОТМ. +5.000  М 1:100",
         (ox + L / 2, oy - half - 5200), p.txt_h_big)


# --------------------------------------------------------------------------
# 3D каркас
# --------------------------------------------------------------------------

def build_3d(msp, p: Params, arc_segments: int = 32):
    half, top = p.span / 2, p.wall_h + p.rise
    a0, a1 = 90 + p.half_angle, 90 - p.half_angle

    def arc_pts(y: float):
        return [(p.R * math.cos(math.radians(a0 + (a1 - a0) * i / arc_segments)),
                 y,
                 p.arc_cy + p.R * math.sin(math.radians(a0 + (a1 - a0) * i / arc_segments)))
                for i in range(arc_segments + 1)]

    axes_y = [p.bay_y(i) for i in range(p.n_arch)]

    # арки
    for y in axes_y:
        msp.add_polyline3d(arc_pts(y), dxfattribs={"layer": "1-КАРКАС"})

    # стойки и затяжки
    for y in axes_y:
        for sgn in (-1, 1):
            msp.add_line((sgn * half, y, 0.0), (sgn * half, y, p.wall_h),
                         dxfattribs={"layer": "1-КАРКАС"})
        msp.add_line((-half, y, p.wall_h), (half, y, p.wall_h),
                     dxfattribs={"layer": "4-ЗАТЯЖКИ"})
        for i in range(1, p.n_hanger + 1):
            x = -half + p.span * i / (p.n_hanger + 1)
            z = p.arc_cy + math.sqrt(max(p.R ** 2 - x ** 2, 0.0))
            msp.add_line((x, y, p.wall_h), (x, y, z),
                         dxfattribs={"layer": "4-ЗАТЯЖКИ"})

    # прогоны и распорки — продольные элементы по узлам дуги
    nodes = [(p.R * math.cos(math.radians(a)),
              p.arc_cy + p.R * math.sin(math.radians(a)))
             for a in p.purlin_angles()]
    for k, (x, z) in enumerate(nodes):
        lay = "1-КАРКАС" if k in (0, len(nodes) - 1, len(nodes) // 2) else "2-ПРОГОНЫ"
        msp.add_line((x, 0.0, z), (x, p.length, z), dxfattribs={"layer": lay})

    # связи по покрытию в крайних панелях
    key = sorted({0, len(nodes) // 4, len(nodes) // 2,
                  3 * len(nodes) // 4, len(nodes) - 1})
    for b in (0, p.n_bays - 1):
        y0, y1 = p.bay_y(b), p.bay_y(b + 1)
        for k0, k1 in zip(key, key[1:]):
            (x0, z0), (x1, z1) = nodes[k0], nodes[k1]
            msp.add_line((x0, y0, z0), (x1, y1, z1), dxfattribs={"layer": "3-СВЯЗИ"})
            msp.add_line((x1, y0, z1), (x0, y1, z0), dxfattribs={"layer": "3-СВЯЗИ"})

    # вертикальные связи по стойкам в крайних панелях
    for b in (0, p.n_bays - 1):
        y0, y1 = p.bay_y(b), p.bay_y(b + 1)
        for sgn in (-1, 1):
            x = sgn * half
            msp.add_line((x, y0, 0.0), (x, y1, p.wall_h),
                         dxfattribs={"layer": "3-СВЯЗИ"})
            msp.add_line((x, y1, 0.0), (x, y0, p.wall_h),
                         dxfattribs={"layer": "3-СВЯЗИ"})

    # стеновой фахверк
    for j in range(1, p.n_wall_rail + 1):
        z = p.wall_h * j / (p.n_wall_rail + 1)
        for sgn in (-1, 1):
            msp.add_line((sgn * half, 0.0, z), (sgn * half, p.length, z),
                         dxfattribs={"layer": "9-ФАХВЕРК"})

    # фундаменты — каркасные параллелепипеды
    fw, ft, fd = p.fnd_w / 2, p.fnd_t, p.fnd_depth
    for y in axes_y:
        for sgn in (-1, 1):
            x = sgn * half
            zb, zt = -fd, -fd + ft
            corners = [(x - fw, y - fw), (x + fw, y - fw),
                       (x + fw, y + fw), (x - fw, y + fw)]
            for z in (zb, zt):
                msp.add_polyline3d([(cx, cy, z) for cx, cy in corners] +
                                   [(corners[0][0], corners[0][1], z)],
                                   dxfattribs={"layer": "5-ФУНДАМЕНТЫ"})
            for cx, cy in corners:
                msp.add_line((cx, cy, zb), (cx, cy, zt),
                             dxfattribs={"layer": "5-ФУНДАМЕНТЫ"})
            pw = p.pier_w / 2
            pc = [(x - pw, y - pw), (x + pw, y - pw),
                  (x + pw, y + pw), (x - pw, y + pw)]
            msp.add_polyline3d([(cx, cy, 0.0) for cx, cy in pc] +
                               [(pc[0][0], pc[0][1], 0.0)],
                               dxfattribs={"layer": "5-ФУНДАМЕНТЫ"})
            for cx, cy in pc:
                msp.add_line((cx, cy, zt), (cx, cy, 0.0),
                             dxfattribs={"layer": "5-ФУНДАМЕНТЫ"})


# --------------------------------------------------------------------------
# Сборка файлов
# --------------------------------------------------------------------------

def build_2d(p: Params, path: str) -> None:
    doc = setup_doc(p)
    msp = doc.modelspace()

    gap = 8000.0
    draw_frame(msp, p, ox=0.0, oy=0.0)

    elev_x = p.span / 2 + gap
    draw_elevation(msp, p, ox=elev_x, oy=0.0)

    plan_y = -(p.fnd_depth + 6000 + p.span / 2 + 4000)
    draw_plan(msp, p, ox=elev_x, oy=plan_y)

    doc.set_modelspace_vport(
        height=p.length * 1.6,
        center=(elev_x + p.length / 2, plan_y / 2))
    doc.saveas(path)


def build_3d_file(p: Params, path: str) -> None:
    doc = setup_doc(p)
    build_3d(doc.modelspace(), p)
    doc.set_modelspace_vport(height=p.length * 1.4,
                             center=(0, p.length / 2))
    doc.saveas(path)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Генератор DXF-чертежей арочного ангара для AutoCAD")
    ap.add_argument("--span", type=float, default=12000, help="пролёт, мм")
    ap.add_argument("--length", type=float, default=20000, help="длина здания, мм")
    ap.add_argument("--wall-h", type=float, default=5000, help="высота стойки, мм")
    ap.add_argument("--rise", type=float, default=3000, help="стрела подъёма, мм")
    ap.add_argument("--bay", type=float, default=5000, help="шаг арок, мм")
    ap.add_argument("--purlins", type=int, default=11, help="рядов прогонов")
    ap.add_argument("--font", default="ISOCPEUR.TTF", help="шрифт текстового стиля")
    ap.add_argument("--prefix", default="angar", help="префикс имён файлов")
    args = ap.parse_args()

    p = Params(span=args.span, length=args.length, wall_h=args.wall_h,
               rise=args.rise, bay=args.bay, n_purlin=args.purlins,
               font=args.font)

    f2d, f3d = f"{args.prefix}_KM_2D.dxf", f"{args.prefix}_3D.dxf"
    build_2d(p, f2d)
    build_3d_file(p, f3d)

    print(f"Пролёт {p.span:.0f}, длина {p.length:.0f}, стрела {p.rise:.0f}")
    print(f"  R = {p.R:.0f} мм, полуугол {p.half_angle:.2f}°, "
          f"дуга {p.arc_len:.0f} мм")
    print(f"  арок {p.n_arch} шт. с шагом {p.bay:.0f}, "
          f"прогонов {p.n_purlin} рядов, шаг по дуге "
          f"{p.arc_len / (p.n_purlin - 1):.0f} мм")
    print(f"  конёк на отм. +{(p.wall_h + p.rise) / 1000:.3f}")
    print(f"Записано: {f2d}, {f3d}")


if __name__ == "__main__":
    main()
