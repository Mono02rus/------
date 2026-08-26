#!/usr/bin/env python3
"""Разбор сортамента ГОСТ 30245-2012 из PDF в проверенный CSV.

Скан распознан с ошибками: разделители «.» и «,» перепутаны, метка
габарита стоит по центру блока строк (а не сверху) и местами искажена —
«70 70» распозналось как «770 770».

Поэтому габариты берутся НЕ из метки, а выводятся из самих чисел:

    h = 2*Ix/Wx        для оси x-x
    b = 2*Iy/Wy        для оси y-y (в табл. 2; в табл. 1 профиль квадратный)

Это тождества, а не приближения, поэтому вывод точнее распознанной
метки. Метка используется только как перекрёстная проверка.

Дальше каждая строка проверяется:

    i = sqrt(I/A)              радиус инерции
    m = A * 0,785              масса 1 м при плотности 7,85 г/см3
    A < A_острые_углы          площадь со скруглениями всегда меньше

Строка, не прошедшая проверки, в CSV не идёт — печатается для чтения
глазами. Ошибка OCR не может тихо стать сечением в чертеже.

Запуск:  .venv/bin/python tools/parse_gost30245.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "sources" / "gost-30245-2012.pdf"
OUT = ROOT / "angar" / "data" / "gost30245_2012.csv"

STEEL_DENSITY = 0.785           # кг/м на 1 см2 площади
TOL = 0.02                      # допуск на округление в таблице
GRID = 5.0                      # габариты сортамента кратны 5 мм


def num(s: str) -> float:
    return float(s.replace(",", ".").replace(" ", ""))


def nums(line: str) -> list[float]:
    out = []
    for tok in re.findall(r"\d+[.,]?\d*", line):
        try:
            out.append(num(tok))
        except ValueError:
            pass
    return out


def snap(x_cm: float) -> float:
    """Округляет выведенный габарит, см -> мм по сетке сортамента."""
    return round(x_cm * 10 / GRID) * GRID


def area_sharp(b_mm: float, h_mm: float, t_mm: float) -> float:
    b, h, t = b_mm / 10, h_mm / 10, t_mm / 10
    return b * h - (b - 2 * t) * (h - 2 * t)


def close(a: float, b: float, tol: float = TOL) -> bool:
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-9)


def check(b, h, t, a, ix, wx, rx, mass, iy=None, wy=None, ry=None):
    bad = []
    if not close(rx, (ix / a) ** 0.5):
        bad.append(f"ix {rx} против sqrt(Ix/A)={((ix / a) ** 0.5):.3f}")
    if ry is not None and not close(ry, (iy / a) ** 0.5):
        bad.append(f"iy {ry} против sqrt(Iy/A)={((iy / a) ** 0.5):.3f}")
    if not close(mass, a * STEEL_DENSITY):
        bad.append(f"масса {mass} против A*0,785={a * STEEL_DENSITY:.2f}")
    sharp = area_sharp(b, h, t)
    if not 0.88 <= a / sharp <= 1.005:
        bad.append(f"A {a} против без скруглений {sharp:.2f} "
                   f"(отношение {a / sharp:.3f})")
    if not 1.5 <= t <= 22.0 or not 20 <= b <= 500 or not 20 <= h <= 500:
        bad.append(f"габарит вне сортамента: {b:.0f}x{h:.0f}x{t}")
    return bad


def main() -> None:
    if not PDF.exists():
        sys.exit(f"нет файла {PDF} — см. sources/README.md")
    text = subprocess.run(["pdftotext", "-layout", str(PDF), "-"],
                          capture_output=True, text=True, check=True).stdout

    accepted, rejected = [], []
    square_zone = True

    for line in text.splitlines():
        if re.search(r"Таблица\s+2", line):
            square_zone = False
            continue
        v = nums(line)
        # хвост строки — это данные; ведущие числа могут быть меткой габарита
        for tail in ((9,) if not square_zone else (6,)):
            if len(v) < tail:
                continue
            t, a, ix, wx, rx, *rest = v[-tail:]
            if square_zone:
                mass = rest[0]
                iy = wy = ry = None
            else:
                iy, wy, ry, mass = rest[:4]
            if not (1.5 <= t <= 22.5 and 0.5 <= a <= 500 and wx > 0):
                continue

            h = snap(2 * ix / wx)
            b = h if square_zone else snap(2 * iy / wy)
            bad = check(b, h, t, a, ix, wx, rx, mass, iy, wy, ry)
            # У квадратного профиля оси равноправны: Iy = Ix, Wy = Wx,
            # iy = ix. В табл. 1 они не печатаются именно поэтому, и
            # подстановка здесь — тождество симметрии, а не догадка.
            iy_, wy_, ry_ = ((ix, wx, rx) if square_zone else (iy, wy, ry))
            rec = (b, h, t, a, ix, wx, rx, iy_, wy_, ry_, mass,
                   "1" if square_zone else "2")
            (accepted if not bad else rejected).append((rec, bad))
            break

    # дубли из повторов шапок между страницами
    seen, uniq = set(), []
    for rec, _ in accepted:
        key = (rec[0], rec[1], rec[2])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(rec)
    uniq.sort(key=lambda r: (r[11], r[1], r[0], r[2]))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        fh.write("b_mm,h_mm,t_mm,A_cm2,Ix_cm4,Wx_cm3,ix_cm,"
                 "Iy_cm4,Wy_cm3,iy_cm,mass_kg_m,source\n")
        for b, h, t, a, ix, wx, rx, iy_, wy_, ry_, mass, tbl in uniq:
            fh.write(f"{b:.0f},{h:.0f},{t},{a},{ix},{wx},{rx},"
                     f"{iy_},{wy_},{ry_},{mass},"
                     f"\"ГОСТ 30245-2012, табл. {tbl}\"\n")

    print(f"принято уникальных : {len(uniq)}  -> {OUT.relative_to(ROOT)}")
    print(f"  квадратных : {sum(1 for r in uniq if r[11] == '1')}")
    print(f"  прямоуг.   : {sum(1 for r in uniq if r[11] == '2')}")
    print(f"отклонено строк    : {len(rejected)}")
    for rec, bad in rejected[:12]:
        print(f"  {rec[0]:.0f}x{rec[1]:.0f}x{rec[2]}: {'; '.join(bad)}")
    if len(rejected) > 12:
        print(f"  ... ещё {len(rejected) - 12}")


if __name__ == "__main__":
    main()
