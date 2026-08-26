#!/usr/bin/env python3
"""
Генератор DXF арочного ангара ферменной схемы из гнутосварных труб.

Конструктив принят по образцу деталировки «Примеры/angar_3D.dxf»
(ангар 18 × 36 м): арка — сквозная ферма из квадратных труб, прогоны и
фахверк — лёгкие фермы, узлы с фланцами и косынками.

ВХОД ТОТ ЖЕ, ЧТО У РАСЧЁТА. Габариты и схема берутся из
`objects/<объект>/входные.yaml`, сечения — из подбора по СП 16
(`run.iterate`). Своих значений у чертежа нет: `P` собирается только
через `P.from_project`, и у расчётных полей нет умолчаний. Пока они
были, сечение можно было поменять здесь, не пересчитав раму, — то есть
выпустить чертёж без основания.

Запуск: `python -m angar.drawings objects/<объект>`.

Создаёт в `objects/<объект>/out/`:
  * <prefix>_KM_2D.dxf  — рама, фасад, план, узлы М1:10
  * <prefix>_3D.dxf     — модель MESH-оболочками с реальными сечениями

Ограничение: ezdxf не создаёт 3DSOLID (ACIS — закрытый формат Autodesk),
поэтому элементы строятся замкнутыми MESH-оболочками по наружному
габариту сечения. Толщина стенки в модели не показывается — она задана
в подписях и спецификации.

Требуется: ezdxf >= 1.0
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import ezdxf
from ezdxf.enums import TextEntityAlignment
from ezdxf.math import Vec3
from ezdxf.render import MeshVertexMerger


# --------------------------------------------------------------------------
# Параметры
# --------------------------------------------------------------------------

def sec(profile: tuple) -> str:
    """Обозначение сечения для подписи на чертеже: «50×50×3,5».

    Форматтер один на записку и чертёж — `norms.format_size`, — чтобы
    обозначения в двух документах не разъезжались.
    """
    from .norms import format_size
    return format_size(*profile)


@dataclass
class P:
    """Геометрия и сортамент чертежа. Линейные размеры — миллиметры.

    ПОЛЯ РАЗДЕЛЕНЫ НА ДВА СОРТА, и это главное в этом классе.

    Первый блок — то, что посчитано: габариты из `входные.yaml`, схема
    фермы оттуда же, сечения из подбора по СП 16. У этих полей НЕТ
    значений по умолчанию, и это намеренно. Пока они были умолчаниями,
    чертёж можно было выпустить со старыми сечениями, не пересчитав
    ничего, — ровно та ошибка, от которой предостерегает `AGENTS.md`.
    Теперь `P()` без аргументов просто не создаётся, а собирается он
    через `P.from_project`.

    Второй блок — то, что расчётом ещё НЕ подтверждено: прогоны,
    фахверк, связи, узловые детали, фундамент. Их движок не подбирает
    (см. открытые вопросы), значения приняты конструктивно по образцу
    заказчика. Умолчания у них остаются, но записка обязана называть их
    непроверенными, и в спецификацию они идут как решение инженера.
    """

    # --- из расчёта: габариты объекта --------------------------------------
    span: float
    length: float
    wall_h: float
    rise: float
    bay: float

    # --- из расчёта: схема фермы (секция `схема:` во входных) --------------
    truss_h: float                # высота между осями поясов
    n_panel: int                  # панелей решётки по дуге
    tie_d: float                  # диаметр затяжки

    # --- из расчёта: подобранные сечения ------------------------------------
    chord: tuple                  # пояс фермы арки
    lattice: tuple                # решётка фермы арки
    col: tuple                    # стойка

    # --- из расчёта: прогоны и фахверк --------------------------------------
    # Пока это был блок «принято конструктивно», чертёж рисовал прогоны
    # □60x40x3 с решёткой □25x25x2, тогда как подбор давал □50x50x3 и
    # □40x40x3, а □25x25x2 вообще вне ГОСТ 30245. Тот же дубль, что был у
    # сечений рамы, и убирается он так же.
    purlin_h: float = 300.0
    purlin_chord: tuple = (60, 40, 3)
    purlin_lat: tuple = (40, 40, 3)
    n_purlin: int = 11            # рядов по дуге
    purlin_lat_step: float = 500.0
    rail: tuple = (100, 50, 3)
    n_wall_rail: int = 4

    # --- принято конструктивно, расчётом НЕ подтверждено --------------------

    # Связи
    brace_d: float = 20.0
    n_hanger: int = 3

    # Узловые детали
    flange_t: float = 14.0        # фланец монтажного стыка
    gusset_t: float = 10.0        # косынка
    base_plate: tuple = (400, 400, 20)

    # Фундамент — ширина приходит из расчёта основания, см. from_project
    fnd_w: float = 1200.0
    fnd_t: float = 400.0
    fnd_depth: float = 1900.0
    pier_w: float = 600.0

    # Оформление
    txt_h: float = 250.0
    txt_h_big: float = 500.0
    axis_r: float = 400.0
    font: str = "ISOCPEUR.TTF"

    # производные
    R: float = field(init=False)
    half_angle: float = field(init=False)
    arc_cz: float = field(init=False)
    arc_len: float = field(init=False)
    n_bays: int = field(init=False)
    n_arch: int = field(init=False)

    @classmethod
    def from_project(cls, project, sections, **overrides) -> "P":
        """Собрать параметры чертежа из входных данных и подбора.

        Единственный законный способ получить `P`: габариты и схема
        приходят из `входные.yaml`, сечения — из результата подбора по
        СП 16. Дублирования больше нет, а значит нельзя поменять сечение
        на чертеже, не пересчитав раму, — и наоборот, пересчёт сам
        доезжает до чертежа.

        Проект хранит метры, чертёж — миллиметры; переход здесь один и
        на виду. `overrides` — только для непроверенного расчётом блока
        (прогоны, фахверк, оформление).
        """
        def dims(profile) -> tuple:
            """Габариты позиции сортамента: (h, b, t), мм."""
            return (profile.h, profile.b, profile.t)

        return cls(
            span=project.span * 1000.0,
            length=project.length * 1000.0,
            wall_h=project.wall_h * 1000.0,
            rise=project.rise * 1000.0,
            bay=project.bay * 1000.0,
            truss_h=sections.truss_h * 1000.0,
            n_panel=sections.n_panel,
            tie_d=sections.tie_diameter * 1000.0,
            chord=dims(sections.chord),
            lattice=dims(sections.lattice),
            col=dims(sections.column),
            **overrides)

    def __post_init__(self):
        s, f = self.span, self.rise
        self.R = (s ** 2 / 4 + f ** 2) / (2 * f)
        self.half_angle = math.degrees(math.asin((s / 2) / self.R))
        self.arc_cz = self.wall_h - (self.R - f)
        self.arc_len = self.R * math.radians(2 * self.half_angle)
        self.n_bays = max(1, round(self.length / self.bay))
        self.n_arch = self.n_bays + 1

    # --- геометрия дуги ---------------------------------------------------
    @property
    def r_up(self) -> float:
        return self.R + self.truss_h / 2

    @property
    def r_lo(self) -> float:
        return self.R - self.truss_h / 2

    def node_angles(self) -> list[float]:
        """Углы узлов решётки, от левой пяты к правой."""
        a0, a1 = 90 + self.half_angle, 90 - self.half_angle
        n = self.n_panel
        return [a0 + (a1 - a0) * i / n for i in range(n + 1)]

    def purlin_angles(self) -> list[float]:
        a0, a1 = 90 + self.half_angle, 90 - self.half_angle
        n = self.n_purlin
        return [a0 + (a1 - a0) * i / (n - 1) for i in range(n)]

    def pt(self, ang: float, r: float, y: float = 0.0) -> Vec3:
        """Точка на окружности радиуса r под углом ang, в плоскости XZ."""
        a = math.radians(ang)
        return Vec3(r * math.cos(a), y, self.arc_cz + r * math.sin(a))

    def bay_y(self, i: int) -> float:
        return self.length * i / self.n_bays


# --------------------------------------------------------------------------
# Слои
# --------------------------------------------------------------------------

LAYERS = [
    ("0-ОСИ",            1, "CENTER",     18),
    ("1-ПОЯСА-ФЕРМ",     7, "CONTINUOUS", 50),
    ("2-РЕШЁТКА",       30, "CONTINUOUS", 25),
    ("3-СТОЙКИ",         5, "CONTINUOUS", 50),
    ("4-ЗАТЯЖКИ",        6, "CONTINUOUS", 35),
    ("5-ПРОГОНЫ",        3, "CONTINUOUS", 25),
    ("6-СВЯЗИ",          2, "CONTINUOUS", 25),
    ("7-ФАХВЕРК",        4, "CONTINUOUS", 25),
    ("8-УСИЛЕНИЯ",      40, "CONTINUOUS", 35),
    ("9-ФУНДАМЕНТЫ",     8, "CONTINUOUS", 35),
    ("10-РАЗМЕРЫ",       4, "CONTINUOUS", 13),
    ("11-ТЕКСТ",         7, "CONTINUOUS", 18),
    ("12-ГРУНТ",         8, "CONTINUOUS", 13),
]

DIMSTYLE = "ГОСТ-100"
TEXTSTYLE = "ГОСТ"


def setup_doc(p: P):
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = 4
    doc.header["$LTSCALE"] = 50
    doc.header["$MEASUREMENT"] = 1
    for name, color, ltype, lw in LAYERS:
        doc.layers.add(name, color=color, linetype=ltype, lineweight=lw)
    if TEXTSTYLE not in doc.styles:
        doc.styles.add(TEXTSTYLE, font=p.font)
    ds = doc.dimstyles.duplicate_entry("EZDXF", DIMSTYLE)
    ds.dxf.dimtxsty = TEXTSTYLE
    ds.dxf.dimtxt = p.txt_h
    ds.dxf.dimasz = p.txt_h
    ds.dxf.dimexe = p.txt_h * 0.5
    ds.dxf.dimexo = p.txt_h * 0.8
    ds.dxf.dimgap = p.txt_h * 0.4
    ds.dxf.dimdli = p.txt_h * 3
    ds.dxf.dimtad = 1
    ds.dxf.dimdec = 0
    ds.dxf.dimlunit = 2
    ds.dxf.dimblk = "ARCHTICK"
    ds.dxf.dimlfac = 1.0
    doc.header["$DIMLFAC"] = 1.0
    return doc


# --------------------------------------------------------------------------
# Построение объёмных элементов (MESH-оболочки)
# --------------------------------------------------------------------------

def _frames(path: list[Vec3], up: Vec3):
    """Локальные оси (боковая, нормаль) в каждой точке ломаной."""
    n = len(path)
    out = []
    for i, pnt in enumerate(path):
        if i == 0:
            tan = (path[1] - path[0]).normalize()
        elif i == n - 1:
            tan = (path[-1] - path[-2]).normalize()
        else:
            tan = (path[i + 1] - path[i - 1]).normalize()
        side = up.cross(tan)
        if side.magnitude < 1e-9:            # путь параллелен up
            side = Vec3(1, 0, 0).cross(tan)
        side = side.normalize()
        norm = tan.cross(side).normalize()
        out.append((side, norm))
    return out


def tube(msp, path, w: float, h: float, layer: str,
         up: Vec3 = Vec3(0, 1, 0)):
    """Прямоугольная труба сечением w×h вдоль ломаной path.

    w — размер вдоль боковой оси (up × касательная),
    h — размер вдоль нормали (в плоскости изгиба).
    """
    path = [Vec3(q) for q in path]
    if len(path) < 2:
        return
    fr = _frames(path, Vec3(up))
    mb = MeshVertexMerger()
    rings = []
    for pnt, (side, norm) in zip(path, fr):
        a, b = side * (w / 2), norm * (h / 2)
        rings.append([pnt - a - b, pnt + a - b, pnt + a + b, pnt - a + b])
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(4):
            j = (k + 1) % 4
            mb.add_face([r0[k], r0[j], r1[j], r1[k]])
    mb.add_face(list(reversed(rings[0])))
    mb.add_face(rings[-1])
    mb.render_mesh(msp, dxfattribs={"layer": layer})


def plate(msp, center: Vec3, e1: Vec3, e2: Vec3,
          w: float, h: float, t: float, layer: str):
    """Пластина w×h толщиной t. e1, e2 — оси в плоскости пластины."""
    center, e1, e2 = Vec3(center), Vec3(e1).normalize(), Vec3(e2).normalize()
    e3 = e1.cross(e2).normalize()
    a, b, c = e1 * (w / 2), e2 * (h / 2), e3 * (t / 2)
    lo = [center - a - b - c, center + a - b - c,
          center + a + b - c, center - a + b - c]
    hi = [q + e3 * t for q in lo]
    mb = MeshVertexMerger()
    for k in range(4):
        j = (k + 1) % 4
        mb.add_face([lo[k], lo[j], hi[j], hi[k]])
    mb.add_face(list(reversed(lo)))
    mb.add_face(hi)
    mb.render_mesh(msp, dxfattribs={"layer": layer})


def rod(msp, p0, p1, d: float, layer: str, seg: int = 8):
    """Круглый стержень диаметром d (затяжки, связи)."""
    p0, p1 = Vec3(p0), Vec3(p1)
    tan = (p1 - p0).normalize()
    side = Vec3(0, 0, 1).cross(tan)
    if side.magnitude < 1e-9:
        side = Vec3(1, 0, 0).cross(tan)
    side = side.normalize()
    norm = tan.cross(side).normalize()
    mb = MeshVertexMerger()
    rings = []
    for pnt in (p0, p1):
        ring = []
        for k in range(seg):
            a = 2 * math.pi * k / seg
            ring.append(pnt + side * (d / 2 * math.cos(a))
                        + norm * (d / 2 * math.sin(a)))
        rings.append(ring)
    for k in range(seg):
        j = (k + 1) % seg
        mb.add_face([rings[0][k], rings[0][j], rings[1][j], rings[1][k]])
    mb.add_face(list(reversed(rings[0])))
    mb.add_face(rings[1])
    mb.render_mesh(msp, dxfattribs={"layer": layer})


def box(msp, c: Vec3, dx: float, dy: float, dz: float, layer: str):
    """Параллелепипед с центром c (фундаменты)."""
    c = Vec3(c)
    lo = [c + Vec3(sx * dx / 2, sy * dy / 2, -dz / 2)
          for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    hi = [q + Vec3(0, 0, dz) for q in lo]
    mb = MeshVertexMerger()
    for k in range(4):
        j = (k + 1) % 4
        mb.add_face([lo[k], lo[j], hi[j], hi[k]])
    mb.add_face(list(reversed(lo)))
    mb.add_face(hi)
    mb.render_mesh(msp, dxfattribs={"layer": layer})


# --------------------------------------------------------------------------
# 3D модель
# --------------------------------------------------------------------------

def arch_truss(msp, p: P, y: float, arc_seg: int = 4):
    """Ферма арки в плоскости y: два гнутых пояса + треугольная решётка."""
    cw, ch, _ = p.chord
    lw, lh, _ = p.lattice
    angs = p.node_angles()

    # пояса — гнутые трубы по дугам r_up / r_lo
    for r in (p.r_up, p.r_lo):
        path = []
        for i in range(len(angs) - 1):
            for k in range(arc_seg):
                a = angs[i] + (angs[i + 1] - angs[i]) * k / arc_seg
                path.append(p.pt(a, r, y))
        path.append(p.pt(angs[-1], r, y))
        tube(msp, path, cw, ch, "1-ПОЯСА-ФЕРМ")

    up = [p.pt(a, p.r_up, y) for a in angs]
    lo = [p.pt(a, p.r_lo, y) for a in angs]

    # решётка: раскосы зигзагом
    for i in range(len(angs) - 1):
        a, b = (lo[i], up[i + 1]) if i % 2 == 0 else (up[i], lo[i + 1])
        tube(msp, [a, b], lw, lh, "2-РЕШЁТКА")
    # стойки: на опорах и в коньке
    mid = len(angs) // 2
    for i in (0, mid, len(angs) - 1):
        tube(msp, [lo[i], up[i]], lw, lh, "2-РЕШЁТКА")

    # опорные фасонки в пятах
    for i in (0, len(angs) - 1):
        tan = (up[i] - lo[i]).normalize()
        plate(msp, (up[i] + lo[i]) / 2, tan, Vec3(0, 1, 0),
              p.truss_h * 0.9, 220.0, p.gusset_t, "8-УСИЛЕНИЯ")


def purlin_truss(msp, p: P, ang: float, y0: float, y1: float):
    """Прогон-ферма вдоль здания на радиусе верхнего пояса."""
    cw, ch, _ = p.purlin_chord
    lw, lh, _ = p.purlin_lat
    r0 = p.r_up + ch / 2 + 5           # низ прогона над поясом арки
    r1 = r0 + p.purlin_h
    a = math.radians(ang)
    radial = Vec3(math.cos(a), 0, math.sin(a))
    for r in (r0, r1):
        s = p.pt(ang, r, y0)
        e = p.pt(ang, r, y1)
        tube(msp, [s, e], ch, cw, "5-ПРОГОНЫ", up=radial)
    n = max(2, int(round((y1 - y0) / p.purlin_lat_step)))
    for k in range(n + 1):
        y = y0 + (y1 - y0) * k / n
        tube(msp, [p.pt(ang, r0, y), p.pt(ang, r1, y)],
             lw, lh, "5-ПРОГОНЫ", up=Vec3(0, 1, 0))


def build_3d(msp, p: P, lod: str = "full"):
    half = p.span / 2
    cw, chh, _ = p.col
    axes_y = [p.bay_y(i) for i in range(p.n_arch)]
    angs = p.node_angles()

    for y in axes_y:
        arch_truss(msp, p, y)

        # стойки
        for sgn in (-1, 1):
            x = sgn * half
            tube(msp, [Vec3(x, y, 0), Vec3(x, y, p.wall_h)],
                 cw, chh, "3-СТОЙКИ", up=Vec3(0, 1, 0))
            # база стойки
            bw, bh, bt = p.base_plate
            plate(msp, Vec3(x, y, bt / 2), Vec3(1, 0, 0), Vec3(0, 1, 0),
                  bw, bh, bt, "8-УСИЛЕНИЯ")
            # фланец оголовка + косынка под пяту фермы
            plate(msp, Vec3(x, y, p.wall_h + 7), Vec3(1, 0, 0), Vec3(0, 1, 0),
                  350.0, 300.0, p.flange_t, "8-УСИЛЕНИЯ")

        # затяжка с подвесками
        rod(msp, Vec3(-half, y, p.wall_h), Vec3(half, y, p.wall_h),
            p.tie_d, "4-ЗАТЯЖКИ")
        for i in range(1, p.n_hanger + 1):
            x = -half + p.span * i / (p.n_hanger + 1)
            z = p.arc_cz + math.sqrt(max(p.r_lo ** 2 - x ** 2, 0.0))
            rod(msp, Vec3(x, y, p.wall_h), Vec3(x, y, z), 16.0, "4-ЗАТЯЖКИ")

    # прогоны-фермы: разрезные по шагу арок
    if lod == "full":
        for ang in p.purlin_angles():
            for b in range(p.n_bays):
                purlin_truss(msp, p, ang, p.bay_y(b), p.bay_y(b + 1))
    else:
        cw2, ch2, _ = p.purlin_chord
        for ang in p.purlin_angles():
            r = p.r_up + ch2 / 2 + 5
            a = math.radians(ang)
            tube(msp, [p.pt(ang, r, 0), p.pt(ang, r, p.length)],
                 ch2, cw2, "5-ПРОГОНЫ",
                 up=Vec3(math.cos(a), 0, math.sin(a)))

    # стеновой фахверк
    rw, rh, _ = p.rail
    for j in range(1, p.n_wall_rail + 1):
        z = p.wall_h * j / (p.n_wall_rail + 1)
        for sgn in (-1, 1):
            x = sgn * half
            tube(msp, [Vec3(x, 0, z), Vec3(x, p.length, z)],
                 rh, rw, "7-ФАХВЕРК", up=Vec3(1, 0, 0))

    # связи по покрытию и по стойкам в крайних панелях
    key = sorted({0, len(angs) // 4, len(angs) // 2,
                  3 * len(angs) // 4, len(angs) - 1})
    for b in (0, p.n_bays - 1):
        y0, y1 = p.bay_y(b), p.bay_y(b + 1)
        for k0, k1 in zip(key, key[1:]):
            a0, a1 = angs[k0], angs[k1]
            rod(msp, p.pt(a0, p.r_up, y0), p.pt(a1, p.r_up, y1),
                p.brace_d, "6-СВЯЗИ")
            rod(msp, p.pt(a1, p.r_up, y0), p.pt(a0, p.r_up, y1),
                p.brace_d, "6-СВЯЗИ")
        for sgn in (-1, 1):
            x = sgn * half
            rod(msp, Vec3(x, y0, 0), Vec3(x, y1, p.wall_h),
                p.brace_d, "6-СВЯЗИ")
            rod(msp, Vec3(x, y1, 0), Vec3(x, y0, p.wall_h),
                p.brace_d, "6-СВЯЗИ")

    # фундаменты
    for y in axes_y:
        for sgn in (-1, 1):
            x = sgn * half
            box(msp, Vec3(x, y, -p.fnd_depth + p.fnd_t / 2),
                p.fnd_w, p.fnd_w, p.fnd_t, "9-ФУНДАМЕНТЫ")
            box(msp, Vec3(x, y, (-p.fnd_depth + p.fnd_t) / 2),
                p.pier_w, p.pier_w, p.fnd_depth - p.fnd_t, "9-ФУНДАМЕНТЫ")


# --------------------------------------------------------------------------
# Примитивы 2D (вид в плоскости XZ, рисуется в координатах DXF X/Y)
# --------------------------------------------------------------------------

def text(msp, s, pos, h, layer="11-ТЕКСТ",
         align=TextEntityAlignment.MIDDLE_CENTER, rot=0.0):
    t = msp.add_text(s, height=h, dxfattribs={
        "layer": layer, "style": TEXTSTYLE, "rotation": rot})
    t.set_placement(pos, align=align)
    return t


def t2_tube(msp, p0, p1, h, layer, caps=True):
    """Труба видом сбоку: две образующие + торцы."""
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-9:
        return
    nx, ny = -dy / L * h / 2, dx / L * h / 2
    pts = [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny),
           (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]
    msp.add_lwpolyline(pts, close=caps, dxfattribs={"layer": layer})


def t2_arc_tube(msp, cx, cy, r, a0, a1, h, layer):
    """Гнутый пояс: две концентрические дуги + торцы."""
    for rr in (r - h / 2, r + h / 2):
        msp.add_arc((cx, cy), rr, min(a0, a1), max(a0, a1),
                    dxfattribs={"layer": layer})
    for a in (a0, a1):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        msp.add_line((cx + (r - h / 2) * c, cy + (r - h / 2) * s),
                     (cx + (r + h / 2) * c, cy + (r + h / 2) * s),
                     dxfattribs={"layer": layer})


def t2_plate(msp, center, ang, w, t, layer):
    """Пластина в разрезе: прямоугольник w×t, повёрнутый на ang."""
    cx, cy = center
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    pts = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        dx, dy = sx * w / 2, sy * t / 2
        pts.append((cx + dx * c - dy * s, cy + dx * s + dy * c))
    msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": layer})


def t2_bolt(msp, pos, d, layer="8-УСИЛЕНИЯ"):
    """Болт в разрезе: осевая + две линии стержня."""
    x, y = pos
    msp.add_circle((x, y), d / 2, dxfattribs={"layer": layer})
    msp.add_line((x - d, y), (x + d, y), dxfattribs={"layer": "0-ОСИ"})
    msp.add_line((x, y - d), (x, y + d), dxfattribs={"layer": "0-ОСИ"})


def t2_weld(msp, pos, size, layer="8-УСИЛЕНИЯ"):
    """Условный сварной шов: треугольная засечка."""
    x, y = pos
    msp.add_lwpolyline([(x, y), (x + size, y), (x, y + size)],
                       close=True, dxfattribs={"layer": layer})


def axis_bubble(msp, pos, label, r):
    msp.add_circle(pos, r, dxfattribs={"layer": "0-ОСИ",
                                       "linetype": "CONTINUOUS"})
    text(msp, label, pos, r)


def level_mark(msp, x, y, label, p: P, to_right=True):
    d = p.txt_h * 1.6
    sgn = 1 if to_right else -1
    msp.add_lwpolyline([(x - d * 0.6, y + d), (x + d * 0.6, y + d), (x, y)],
                       close=True, dxfattribs={"layer": "10-РАЗМЕРЫ"})
    end = x + sgn * d * 5
    msp.add_line((x, y + d), (end, y + d), dxfattribs={"layer": "10-РАЗМЕРЫ"})
    text(msp, label, (end, y + d * 1.3), p.txt_h,
         align=(TextEntityAlignment.BOTTOM_RIGHT if to_right
                else TextEntityAlignment.BOTTOM_LEFT))


def leader(msp, target, corner, p: P, label, to_right=True, th=None):
    th = th or p.txt_h
    sgn = 1 if to_right else -1
    end = (corner[0] + sgn * th * 6, corner[1])
    msp.add_lwpolyline([target, corner, end], dxfattribs={"layer": "10-РАЗМЕРЫ"})
    text(msp, label, (corner[0] + sgn * th * 0.5, corner[1] + th * 0.3), th,
         align=(TextEntityAlignment.BOTTOM_LEFT if to_right
                else TextEntityAlignment.BOTTOM_RIGHT))


def dim_h(msp, p1, p2, base_y, over=None):
    d = msp.add_linear_dim(base=(0, base_y), p1=p1, p2=p2, dimstyle=DIMSTYLE,
                           text=over or "<>",
                           dxfattribs={"layer": "10-РАЗМЕРЫ"})
    d.render()


def dim_v(msp, p1, p2, base_x, over=None):
    d = msp.add_linear_dim(base=(base_x, 0), p1=p1, p2=p2, angle=90,
                           dimstyle=DIMSTYLE, text=over or "<>",
                           dxfattribs={"layer": "10-РАЗМЕРЫ"})
    d.render()


def hatch_ground(msp, x0, x1, y, p: P):
    msp.add_line((x0, y), (x1, y), dxfattribs={"layer": "12-ГРУНТ"})
    step, ln = p.txt_h * 2, p.txt_h * 1.2
    x = x0
    while x < x1:
        msp.add_line((x, y), (x - ln * 0.7, y - ln * 0.7),
                     dxfattribs={"layer": "12-ГРУНТ"})
        x += step


# --------------------------------------------------------------------------
# Вид 1. Поперечная рама с фермой
# --------------------------------------------------------------------------

def draw_frame(msp, p: P, ox: float, oy: float):
    half, top = p.span / 2, p.wall_h + p.rise
    cw, chh, ct = p.chord
    lw, lh, lt = p.lattice
    colw, colh, colt = p.col
    cz = oy + p.arc_cz
    a0, a1 = 90 - p.half_angle, 90 + p.half_angle
    angs = p.node_angles()

    def P2(ang, r):
        a = math.radians(ang)
        return (ox + r * math.cos(a), cz + r * math.sin(a))

    # --- оси
    for sgn, name in ((-1, "А"), (1, "Б")):
        x = ox + sgn * half
        msp.add_line((x, oy - p.fnd_depth - 2500), (x, oy + top + 2500),
                     dxfattribs={"layer": "0-ОСИ"})
        axis_bubble(msp, (x, oy + top + 2500 + p.axis_r), name, p.axis_r)
    msp.add_line((ox, cz - 800), (ox, oy + top + 1800),
                 dxfattribs={"layer": "0-ОСИ"})

    # --- пояса фермы
    for r in (p.r_up, p.r_lo):
        t2_arc_tube(msp, ox, cz, r, a0, a1, chh, "1-ПОЯСА-ФЕРМ")
        msp.add_arc((ox, cz), r, a0, a1,
                    dxfattribs={"layer": "0-ОСИ", "linetype": "CENTER"})

    # --- решётка
    up = [P2(a, p.r_up) for a in angs]
    lo = [P2(a, p.r_lo) for a in angs]
    for i in range(len(angs) - 1):
        a, b = (lo[i], up[i + 1]) if i % 2 == 0 else (up[i], lo[i + 1])
        t2_tube(msp, a, b, lh, "2-РЕШЁТКА")
    mid = len(angs) // 2
    for i in (0, mid, len(angs) - 1):
        t2_tube(msp, lo[i], up[i], lh, "2-РЕШЁТКА")

    # --- опорные косынки в пятах
    for i in (0, len(angs) - 1):
        c = ((lo[i][0] + up[i][0]) / 2, (lo[i][1] + up[i][1]) / 2)
        ang = math.degrees(math.atan2(up[i][1] - lo[i][1], up[i][0] - lo[i][0]))
        t2_plate(msp, c, ang - 90, p.truss_h * 0.9, p.gusset_t * 2,
                 "8-УСИЛЕНИЯ")

    # --- стойки с фланцем и базой
    for sgn in (-1, 1):
        x = ox + sgn * half
        t2_tube(msp, (x, oy), (x, oy + p.wall_h), colw, "3-СТОЙКИ")
        msp.add_line((x, oy), (x, oy + p.wall_h), dxfattribs={"layer": "0-ОСИ"})
        t2_plate(msp, (x, oy + p.wall_h + p.flange_t / 2), 0,
                 350.0, p.flange_t, "8-УСИЛЕНИЯ")
        bw, bh, bt = p.base_plate
        t2_plate(msp, (x, oy + bt / 2), 0, bw, bt, "8-УСИЛЕНИЯ")

    # --- затяжка с подвесками
    msp.add_line((ox - half, oy + p.wall_h), (ox + half, oy + p.wall_h),
                 dxfattribs={"layer": "4-ЗАТЯЖКИ"})
    for i in range(1, p.n_hanger + 1):
        x = ox - half + p.span * i / (p.n_hanger + 1)
        dx = x - ox
        y = cz + math.sqrt(max(p.r_lo ** 2 - dx ** 2, 0.0))
        msp.add_line((x, oy + p.wall_h), (x, y),
                     dxfattribs={"layer": "4-ЗАТЯЖКИ"})

    # --- прогоны-фермы сечением
    pcw, pch, pct = p.purlin_chord
    r0 = p.r_up + pch / 2 + 5
    for ang in p.purlin_angles():
        for r in (r0, r0 + p.purlin_h):
            c = P2(ang, r)
            a = math.radians(ang)
            ux, uy = math.cos(a), math.sin(a)
            px, py = -uy, ux
            pts = [(c[0] + px * pcw / 2 + ux * pch / 2,
                    c[1] + py * pcw / 2 + uy * pch / 2),
                   (c[0] - px * pcw / 2 + ux * pch / 2,
                    c[1] - py * pcw / 2 + uy * pch / 2),
                   (c[0] - px * pcw / 2 - ux * pch / 2,
                    c[1] - py * pcw / 2 - uy * pch / 2),
                   (c[0] + px * pcw / 2 - ux * pch / 2,
                    c[1] + py * pcw / 2 - uy * pch / 2)]
            msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "5-ПРОГОНЫ"})
        msp.add_line(P2(ang, r0), P2(ang, r0 + p.purlin_h),
                     dxfattribs={"layer": "5-ПРОГОНЫ"})

    # --- фундаменты
    fw, pw = p.fnd_w / 2, p.pier_w / 2
    for sgn in (-1, 1):
        x = ox + sgn * half
        msp.add_lwpolyline(
            [(x - fw, oy - p.fnd_depth), (x + fw, oy - p.fnd_depth),
             (x + fw, oy - p.fnd_depth + p.fnd_t),
             (x - fw, oy - p.fnd_depth + p.fnd_t)],
            close=True, dxfattribs={"layer": "9-ФУНДАМЕНТЫ"})
        msp.add_lwpolyline(
            [(x - pw, oy - p.fnd_depth + p.fnd_t),
             (x + pw, oy - p.fnd_depth + p.fnd_t), (x + pw, oy), (x - pw, oy)],
            close=True, dxfattribs={"layer": "9-ФУНДАМЕНТЫ"})

    hatch_ground(msp, ox - half - 3000, ox + half + 3000, oy, p)

    # --- размеры и отметки
    dim_h(msp, (ox - half, oy), (ox + half, oy), oy - p.fnd_depth - 2000)
    dim_v(msp, (ox + half, oy), (ox + half, oy + p.wall_h), ox + half + 2600)
    dim_v(msp, (ox, oy + p.wall_h), (ox, oy + top), ox + half + 2600)
    dim_v(msp, (ox + half, oy), (ox + half, oy + top), ox + half + 6200)
    dim_h(msp, (ox + half - fw, oy - p.fnd_depth),
          (ox + half + fw, oy - p.fnd_depth), oy - p.fnd_depth - 900)

    level_mark(msp, ox, oy + top, f"+{top/1000:.3f}", p)
    for yy, lbl in ((p.wall_h, f"+{p.wall_h/1000:.3f}"), (0, "±0.000"),
                    (-p.fnd_depth, f"-{p.fnd_depth/1000:.3f}")):
        level_mark(msp, ox - half - 1400, oy + yy, lbl, p, to_right=False)

    # --- выноски
    leader(msp, P2(120.0, p.r_up), (ox - half - 2200, oy + top + 200), p,
           f"Пояса фермы □{sec(p.chord)}", to_right=False)
    leader(msp, P2(112.0, p.R), (ox - half - 2200, oy + top - 1400), p,
           f"Решётка □{sec(p.lattice)}", to_right=False)
    leader(msp, (ox + half + colw / 2, oy + p.wall_h * 0.45),
           (ox + half + 1900, oy + p.wall_h * 0.62), p,
           f"Стойка □{sec(p.col)}")
    leader(msp, (ox - p.span * 0.15, oy + p.wall_h),
           (ox - p.span * 0.15, oy + p.wall_h - 1700), p,
           f"Затяжка Ø{p.tie_d:.0f}, {p.n_hanger} подвески", to_right=False)
    leader(msp, P2(72.0, r0 + p.purlin_h), (ox + half * 0.62, oy + top + 1500),
           p, f"Прогон-ферма h={p.purlin_h:.0f}, пояса □{sec(p.purlin_chord)}")

    # --- обозначения узлов
    for pos, tag in ((P2(a1, p.R), "1"), (P2(90.0, p.R), "2"),
                     (P2(a0 - 12, p.R), "3"), ((ox + half, oy + 300), "4")):
        msp.add_circle(pos, 500, dxfattribs={"layer": "10-РАЗМЕРЫ"})
        text(msp, tag, pos, p.txt_h * 1.2, layer="10-РАЗМЕРЫ")

    text(msp, f"ПОПЕРЕЧНАЯ РАМА. ФЕРМА h={p.truss_h:.0f}, "
              f"{p.n_panel} панелей   М 1:100",
         (ox, oy - p.fnd_depth - 4400), p.txt_h_big)


# --------------------------------------------------------------------------
# Узлы М 1:10 (черчение в реальных мм, текст уменьшен в 10 раз)
# --------------------------------------------------------------------------

def _nt(p: P) -> float:
    """Высота текста в узлах — вид рассчитан на печать М 1:10."""
    return p.txt_h / 10


def node_support(msp, p: P, ox: float, oy: float):
    """Узел 1. Опирание пяты фермы на оголовок стойки."""
    th = _nt(p)
    cw, chh, ct = p.chord
    colw, colh, colt = p.col
    a = math.radians(90 + p.half_angle)          # луч на пяту арки
    tx, ty = math.sin(a), -math.cos(a)           # касательная, вверх к коньку
    nx, ny = math.cos(a), math.sin(a)            # нормаль (наружу по радиусу)
    ft = p.flange_t

    # стойка и фланцевый стык оголовка
    t2_tube(msp, (ox, oy - 900), (ox, oy), colw, "3-СТОЙКИ")
    t2_plate(msp, (ox, oy + ft / 2), 0, 350, ft, "8-УСИЛЕНИЯ")
    t2_plate(msp, (ox, oy + ft * 1.5), 0, 350, ft, "8-УСИЛЕНИЯ")
    for dx in (-135, -60, 60, 135):
        t2_bolt(msp, (ox + dx, oy + ft), 20)
    for s in (-1, 1):                            # рёбра оголовка
        t2_plate(msp, (ox + s * (colw / 2 + 4), oy - 130), 90, 240, 8,
                 "8-УСИЛЕНИЯ")

    # опорная фасонка: перекрывает фланец и оба пояса
    gy = oy + 2 * ft
    msp.add_lwpolyline(
        [(ox - 380, gy), (ox + 380, gy), (ox + 380, gy + 240),
         (ox - 80, gy + 700), (ox - 380, gy + 560)],
        close=True, dxfattribs={"layer": "8-УСИЛЕНИЯ"})

    # пояса фермы: ось арки поднята так, чтобы нижний пояс лёг на фасонку
    axis = (ox, gy + 340)
    for s in (-1, 1):
        base = (axis[0] + nx * s * p.truss_h / 2,
                axis[1] + ny * s * p.truss_h / 2)
        tip = (base[0] + tx * 1000, base[1] + ty * 1000)
        t2_tube(msp, base, tip, chh, "1-ПОЯСА-ФЕРМ", caps=False)
        t2_weld(msp, base, 45)

    leader(msp, (ox + 60, oy + ft), (ox + 520, oy - 260), p,
           f"Фланцы 350×300 t={ft:.0f}, 4×М20 кл.8.8", th=th)
    leader(msp, (ox - 300, gy + 400), (ox - 640, gy + 780), p,
           f"Опорная фасонка t={p.gusset_t:.0f}", to_right=False, th=th)
    leader(msp, (ox - colw / 2 - 20, oy - 130), (ox - 560, oy - 520), p,
           "Рёбра t=8", to_right=False, th=th)
    leader(msp, (ox + 300, gy + 600), (ox + 660, gy + 900), p,
           f"Пояса □{sec(p.chord)}, шов k=6", th=th)
    text(msp, "УЗЕЛ 1.  ОПИРАНИЕ ФЕРМЫ НА СТОЙКУ   М 1:10",
         (ox, oy - 1200), th * 2)


def node_ridge(msp, p: P, ox: float, oy: float):
    """Узел 2. Коньковый монтажный стык двух полуферм."""
    th = _nt(p)
    cw, chh, ct = p.chord
    lw, lh, lt = p.lattice
    for s in (-1, 1):
        for r_off in (p.truss_h / 2, -p.truss_h / 2):
            y = oy + r_off
            t2_tube(msp, (ox + s * 40, y), (ox + s * 900, y), chh,
                    "1-ПОЯСА-ФЕРМ", caps=False)
        t2_tube(msp, (ox + s * 40, oy - p.truss_h / 2),
                (ox + s * 40, oy + p.truss_h / 2), lh, "2-РЕШЁТКА")
    # фланцы стыка
    for s in (-1, 1):
        t2_plate(msp, (ox + s * p.flange_t / 2, oy), 90,
                 p.truss_h + 2 * chh + 80, p.flange_t, "8-УСИЛЕНИЯ")
    for dy in (-p.truss_h / 2 - 50, -p.truss_h / 2 + 50,
               p.truss_h / 2 - 50, p.truss_h / 2 + 50):
        t2_bolt(msp, (ox, oy + dy), 20)
    for s in (-1, 1):
        for r_off in (p.truss_h / 2, -p.truss_h / 2):
            t2_weld(msp, (ox + s * 40, oy + r_off), 40)

    leader(msp, (ox, oy + p.truss_h / 2 + 60), (ox + 500, oy + 700), p,
           f"Фланцы t={p.flange_t:.0f}, 8×М20 кл.8.8", th=th)
    leader(msp, (ox - 40, oy), (ox - 600, oy - 520), p,
           f"Стойка решётки □{sec(p.lattice)}", to_right=False, th=th)
    text(msp, "УЗЕЛ 2.  КОНЬКОВЫЙ МОНТАЖНЫЙ СТЫК   М 1:10",
         (ox, oy - p.truss_h / 2 - 900), th * 2)


def node_lattice(msp, p: P, ox: float, oy: float):
    """Узел 3. Примыкание раскосов к поясу — бесфасоночное."""
    th = _nt(p)
    cw, chh, ct = p.chord
    lw, lh, lt = p.lattice
    t2_tube(msp, (ox - 1100, oy), (ox + 1100, oy), chh, "1-ПОЯСА-ФЕРМ",
            caps=False)
    msp.add_line((ox - 1100, oy), (ox + 1100, oy), dxfattribs={"layer": "0-ОСИ"})
    for s in (-1, 1):
        tip = (ox + s * 620, oy - 780)
        t2_tube(msp, (ox + s * 40, oy - chh / 2), tip, lh, "2-РЕШЁТКА",
                caps=False)
        t2_weld(msp, (ox + s * 60, oy - chh / 2), 35)
    leader(msp, (ox + 200, oy - chh / 2), (ox + 750, oy + 420), p,
           f"Шов угловой k=5 по контуру", th=th)
    leader(msp, (ox - 400, oy - 400), (ox - 900, oy + 250), p,
           f"Раскос □{sec(p.lattice)}", to_right=False, th=th)
    leader(msp, (ox - 800, oy + chh / 2), (ox - 900, oy + 900), p,
           f"Пояс □{sec(p.chord)};  b_р/b_п = {lw/cw:.2f}",
           to_right=False, th=th)
    text(msp, "УЗЕЛ 3.  ПРИМЫКАНИЕ РЕШЁТКИ (БЕЗ ФАСОНКИ)   М 1:10",
         (ox, oy - 1250), th * 2)


def node_base(msp, p: P, ox: float, oy: float):
    """Узел 4. База стойки."""
    th = _nt(p)
    colw, colh, colt = p.col
    bw, bh, bt = p.base_plate
    t2_tube(msp, (ox, oy + bt), (ox, oy + 1000), colw, "3-СТОЙКИ")
    t2_plate(msp, (ox, oy + bt / 2), 0, bw, bt, "8-УСИЛЕНИЯ")
    for s in (-1, 1):
        t2_plate(msp, (ox + s * (colw / 2 + 5), oy + bt + 130), 90, 260, 10,
                 "8-УСИЛЕНИЯ")
    for dx in (-150, 150):
        t2_bolt(msp, (ox + dx, oy + bt / 2), 24)
        msp.add_line((ox + dx, oy + bt), (ox + dx, oy - 700),
                     dxfattribs={"layer": "8-УСИЛЕНИЯ"})
        msp.add_line((ox + dx, oy - 700), (ox + dx + 80, oy - 700),
                     dxfattribs={"layer": "8-УСИЛЕНИЯ"})
    msp.add_lwpolyline([(ox - 350, oy), (ox + 350, oy)],
                       dxfattribs={"layer": "9-ФУНДАМЕНТЫ"})
    msp.add_lwpolyline([(ox - 350, oy - 30), (ox + 350, oy - 30)],
                       dxfattribs={"layer": "9-ФУНДАМЕНТЫ"})
    hatch_ground(msp, ox - 350, ox + 350, oy - 30, p)

    leader(msp, (ox + 100, oy + bt / 2), (ox + 480, oy + 700), p,
           f"Плита {bw:.0f}×{bh:.0f} t={bt:.0f}", th=th)
    leader(msp, (ox + 150, oy - 400), (ox + 480, oy - 620), p,
           "4×М24 кл.5.8, L=700", th=th)
    leader(msp, (ox - colw / 2 - 20, oy + bt + 130), (ox - 520, oy + 480), p,
           "Траверсы t=10", to_right=False, th=th)
    text(msp, "УЗЕЛ 4.  БАЗА СТОЙКИ   М 1:10", (ox, oy - 1100), th * 2)


# --------------------------------------------------------------------------
# Вид 2. Продольный фасад
# --------------------------------------------------------------------------

def draw_elevation(msp, p: P, ox: float, oy: float):
    L, top = p.length, p.wall_h + p.rise
    colw = p.col[0]
    rw, rh, rt = p.rail

    for i in range(p.n_arch):
        x = ox + p.bay_y(i)
        msp.add_line((x, oy - 1800), (x, oy + top + 2200),
                     dxfattribs={"layer": "0-ОСИ"})
        axis_bubble(msp, (x, oy + top + 2200 + p.axis_r), str(i + 1), p.axis_r)
        t2_tube(msp, (x, oy), (x, oy + p.wall_h), colw, "3-СТОЙКИ")

    # контур покрытия: пояса ферм в проекции + затяжка
    for dy in (p.truss_h / 2, -p.truss_h / 2):
        msp.add_line((ox, oy + p.wall_h + dy), (ox + L, oy + p.wall_h + dy),
                     dxfattribs={"layer": "1-ПОЯСА-ФЕРМ"})
        msp.add_line((ox, oy + top + dy), (ox + L, oy + top + dy),
                     dxfattribs={"layer": "1-ПОЯСА-ФЕРМ"})
    for x in (ox, ox + L):
        msp.add_line((x, oy + p.wall_h), (x, oy + top),
                     dxfattribs={"layer": "1-ПОЯСА-ФЕРМ"})

    for j in range(1, p.n_wall_rail + 1):
        y = oy + p.wall_h * j / (p.n_wall_rail + 1)
        t2_tube(msp, (ox, y), (ox + L, y), rh, "7-ФАХВЕРК", caps=False)

    for b in (0, p.n_bays - 1):
        x0, x1 = ox + p.bay_y(b), ox + p.bay_y(b + 1)
        msp.add_line((x0, oy), (x1, oy + p.wall_h), dxfattribs={"layer": "6-СВЯЗИ"})
        msp.add_line((x1, oy), (x0, oy + p.wall_h), dxfattribs={"layer": "6-СВЯЗИ"})

    hatch_ground(msp, ox - 2000, ox + L + 2000, oy, p)
    for i in range(p.n_bays):
        dim_h(msp, (ox + p.bay_y(i), oy), (ox + p.bay_y(i + 1), oy), oy - 2600)
    dim_h(msp, (ox, oy), (ox + L, oy), oy - 4000)
    dim_v(msp, (ox + L, oy), (ox + L, oy + p.wall_h), ox + L + 2400)
    dim_v(msp, (ox + L, oy + p.wall_h), (ox + L, oy + top), ox + L + 2400)

    leader(msp, (ox + p.bay * 0.5, oy + p.wall_h * 0.5),
           (ox + p.bay * 0.5, oy - 1300), p,
           f"Связи Ø{p.brace_d:.0f} с натяжной муфтой")
    leader(msp, (ox + p.bay * 1.6, oy + p.wall_h * 0.4),
           (ox + p.bay * 1.6, oy + p.wall_h + 900), p,
           f"Фахверк □{sec(p.rail)}, {p.n_wall_rail} ряда")
    text(msp, "ФАСАД ПРОДОЛЬНЫЙ   М 1:100",
         (ox + L / 2, oy - 5600), p.txt_h_big)


# --------------------------------------------------------------------------
# Вид 3. План
# --------------------------------------------------------------------------

def draw_plan(msp, p: P, ox: float, oy: float):
    L, half = p.length, p.span / 2
    pcw = p.purlin_chord[0]

    for sgn, name in ((-1, "А"), (1, "Б")):
        y = oy + sgn * half
        msp.add_line((ox - 2600, y), (ox + L + 2600, y),
                     dxfattribs={"layer": "0-ОСИ"})
        axis_bubble(msp, (ox - 2600 - p.axis_r, y), name, p.axis_r)
    for i in range(p.n_arch):
        x = ox + p.bay_y(i)
        msp.add_line((x, oy - half - 2600), (x, oy + half + 2600),
                     dxfattribs={"layer": "0-ОСИ"})
        axis_bubble(msp, (x, oy + half + 2600 + p.axis_r), str(i + 1), p.axis_r)
        # ферма арки в плане — двумя поясами
        for s in (-1, 1):
            msp.add_line((x + s * p.chord[0] / 2, oy - half),
                         (x + s * p.chord[0] / 2, oy + half),
                         dxfattribs={"layer": "1-ПОЯСА-ФЕРМ"})

    fw = p.fnd_w / 2
    for i in range(p.n_arch):
        x = ox + p.bay_y(i)
        for sgn in (-1, 1):
            y = oy + sgn * half
            msp.add_lwpolyline([(x - fw, y - fw), (x + fw, y - fw),
                                (x + fw, y + fw), (x - fw, y + fw)],
                               close=True, dxfattribs={"layer": "9-ФУНДАМЕНТЫ"})

    for ang in p.purlin_angles():
        xo = p.R * math.cos(math.radians(ang))
        t2_tube(msp, (ox, oy + xo), (ox + L, oy + xo), pcw, "5-ПРОГОНЫ",
                caps=False)

    for b in (0, p.n_bays - 1):
        x0, x1 = ox + p.bay_y(b), ox + p.bay_y(b + 1)
        msp.add_line((x0, oy - half), (x1, oy + half),
                     dxfattribs={"layer": "6-СВЯЗИ"})
        msp.add_line((x1, oy - half), (x0, oy + half),
                     dxfattribs={"layer": "6-СВЯЗИ"})

    for i in range(p.n_bays):
        dim_h(msp, (ox + p.bay_y(i), oy - half),
              (ox + p.bay_y(i + 1), oy - half), oy - half - 2300)
    dim_h(msp, (ox, oy - half), (ox + L, oy - half), oy - half - 3700)
    dim_v(msp, (ox + L, oy - half), (ox + L, oy + half), ox + L + 2400)

    leader(msp, (ox + p.bay * 0.5, oy + half * 0.4),
           (ox + p.bay * 0.5, oy + half + 1500), p, "Связи по покрытию Ø20")
    text(msp, "ПЛАН ПОКРЫТИЯ   М 1:100",
         (ox + L / 2, oy - half - 5300), p.txt_h_big)


# --------------------------------------------------------------------------
# Сборка файлов
# --------------------------------------------------------------------------

def build_2d(p: P, path: str) -> None:
    doc = setup_doc(p)
    msp = doc.modelspace()

    draw_frame(msp, p, 0.0, 0.0)
    ex = p.span / 2 + 9000
    draw_elevation(msp, p, ex, 0.0)
    plan_y = -(p.fnd_depth + 7000 + p.span / 2 + 4500)
    draw_plan(msp, p, ex, plan_y)

    # узлы — сеткой 2×2 ниже поперечной рамы
    nx0, ny0, dx, dy = -4200.0, -(p.fnd_depth + 7500), 4600.0, 3400.0
    node_support(msp, p, nx0, ny0)
    node_ridge(msp, p, nx0 + dx, ny0 + 700)
    node_lattice(msp, p, nx0, ny0 - dy)
    node_base(msp, p, nx0 + dx, ny0 - dy)

    doc.set_modelspace_vport(height=p.length * 1.8,
                             center=(ex / 2, plan_y / 2))
    doc.saveas(path)


def build_3d_file(p: P, path: str, lod: str) -> None:
    doc = setup_doc(p)
    build_3d(doc.modelspace(), p, lod)
    doc.set_modelspace_vport(height=p.length * 1.4, center=(0, p.length / 2))
    doc.saveas(path)


def draw_object(object_dir, *, lod: str = "full", prefix: str = "angar_ferm",
                **overrides) -> tuple[Path, Path, "P"]:
    """Начертить объект из его же входных данных: DXF в `out/`.

    Прогон подбора здесь повторяется целиком (`run.iterate`), а не
    читается из `out/result.yaml`: чертёж обязан соответствовать
    ДЕЙСТВУЮЩЕМУ входу, а не тому, что кто-то посчитал вчера и оставил
    в каталоге.
    """
    from . import loads, norms, run

    object_dir = Path(object_dir)
    project = loads.read_input(object_dir / "входные.yaml")
    sections, _results, _picked = run.iterate(project)
    # Ширина подошвы — из расчёта основания, а не из умолчания: тот же
    # запрет на дубль, что и для сечений.
    if "purlin_chord" not in overrides:
        from . import secondary
        sec = secondary.pick_secondary(
            project, {c.name: c for c in loads.snow_cases(project)}["С1"],
            loads.wind_load(project), loads.dead_load(project),
            gamma_n_val=norms.gamma_n(project.kc_class).value)
        pu = sec.purlin
        overrides["purlin_chord"] = (pu.chord.h, pu.chord.b, pu.chord.t)
        overrides["purlin_lat"] = (pu.lattice.h, pu.lattice.b, pu.lattice.t)
        overrides["purlin_h"] = project.purlin_h * 1000.0
        overrides["purlin_lat_step"] = project.purlin_lat_step * 1000.0
        overrides["n_purlin"] = project.n_purlin
        r = sec.rail.profile
        overrides["rail"] = (r.h, r.b, r.t)
        overrides["n_wall_rail"] = project.n_wall_rail
    if "fnd_w" not in overrides:
        from . import foundation, pipeline
        serv = pipeline.run_serviceability(project, sections)
        footing, _all = foundation.pick_footing(
            project, serv, r0=project.soil_r0, soil=project.soil_kind,
            depth=project.foundation_depth, gamma_soil=project.soil_gamma)
        overrides["fnd_w"] = footing.width * 1000.0
        overrides["fnd_depth"] = project.foundation_depth * 1000.0
    p = P.from_project(project, sections, **overrides)

    out = object_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    f2d, f3d = out / f"{prefix}_KM_2D.dxf", out / f"{prefix}_3D.dxf"
    build_2d(p, str(f2d))
    build_3d_file(p, str(f3d), lod)
    return f2d, f3d, p


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Генератор DXF ферменного арочного ангара по объекту")
    ap.add_argument("object_dir",
                    help="каталог объекта, например objects/2026-chelny-12x20")
    ap.add_argument("--purlins", type=int, default=11,
                    help="рядов прогонов по дуге (расчётом не подтверждено)")
    ap.add_argument("--lod", choices=["full", "frame"], default="full",
                    help="full — с решёткой прогонов, frame — без неё")
    ap.add_argument("--font", default="ISOCPEUR.TTF")
    ap.add_argument("--prefix", default="angar_ferm")
    a = ap.parse_args()

    f2d, f3d, p = draw_object(a.object_dir, lod=a.lod, prefix=a.prefix,
                              n_purlin=a.purlins, font=a.font)

    print(f"Ферменная арка: пролёт {p.span:.0f}, длина {p.length:.0f}")
    print(f"  R оси {p.R:.0f}, пояса R {p.r_lo:.0f} / {p.r_up:.0f}, "
          f"дуга {p.arc_len:.0f} мм")
    print(f"  ферма h={p.truss_h:.0f} ({p.span/p.truss_h:.0f}·h = L), "
          f"{p.n_panel} панелей по {p.arc_len/p.n_panel:.0f} мм")
    print(f"  пояса □{sec(p.chord)}, "
          f"решётка □{sec(p.lattice)}")
    print(f"  прогоны-фермы h={p.purlin_h:.0f}, "
          f"пояса □{sec(p.purlin_chord)}, "
          f"{p.n_purlin} рядов")
    print(f"  арок {p.n_arch} с шагом {p.bay:.0f}, конёк +{(p.wall_h+p.rise)/1000:.3f}")
    print(f"Записано: {f2d}, {f3d}")


if __name__ == "__main__":
    main()
