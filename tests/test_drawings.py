"""Чертежи от того же входа, что и расчёт.

До этого шага сечения жили в чертеже дважды: в `dataclass P` своими
умолчаниями и в расчёте своими. Поменять сечение в генераторе, не
пересчитав раму, было можно — и это ровно тот способ выпустить чертёж
без основания, о котором предупреждает `AGENTS.md`. Тесты здесь держат
не «файл создался», а невозможность рассогласования: `P` без входных
данных не собирается, а изменение `входные.yaml` доезжает до DXF.
"""

import shutil

import ezdxf
import pytest

from angar import drawings, loads, norms, run as run_mod, secondary

INPUT = "objects/2026-chelny-12x20/входные.yaml"
OBJECT_DIR = "objects/2026-chelny-12x20"

# Множество размеров чертежа объекта Челнов — контроль из AGENTS.md.
# 1800 — ширина подошвы фундамента. Пока она была умолчанием `drawings.P`,
# на чертеже стояло 1200; с появлением расчёта основания по СП 22 размер
# приезжает из подбора, и это ровно то, ради чего дубль выпиливался.
EXPECTED_DIMS = [1800, 3000, 5000, 8000, 12000, 20000]


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    """Начертить Челны в отдельном каталоге, не трогая рабочий out/."""
    obj = tmp_path_factory.mktemp("челны")
    shutil.copy(INPUT, obj / "входные.yaml")
    f2d, f3d, p = drawings.draw_object(obj)
    return f2d, f3d, p


# --------------------------------------------------------------------------
# Дубля сечений больше нет
# --------------------------------------------------------------------------


def test_parameters_cannot_be_built_without_the_project():
    """`P()` без аргументов не создаётся — умолчаний у расчётных полей нет.

    Пока они были, чертёж собирался с прошлогодними сечениями молча.
    """
    with pytest.raises(TypeError):
        drawings.P()


def test_from_project_takes_geometry_and_sections_from_the_calculation():
    """Габариты и схема — из входных, сечения — из подбора; метры в мм."""
    p = loads.read_input(INPUT)
    s, _results, _picked = run_mod.iterate(p)
    d = drawings.P.from_project(p, s)

    assert d.span == pytest.approx(p.span * 1000)
    assert d.length == pytest.approx(p.length * 1000)
    assert d.wall_h == pytest.approx(p.wall_h * 1000)
    assert d.rise == pytest.approx(p.rise * 1000)
    assert d.bay == pytest.approx(p.bay * 1000)
    assert d.truss_h == pytest.approx(p.truss_h * 1000)
    assert d.n_panel == p.n_panel
    assert d.tie_d == pytest.approx(p.tie_diameter * 1000)

    # сечения — ровно подобранные, а не прежние □80x80x4 / □50x50x3
    assert d.chord == (s.chord.h, s.chord.b, s.chord.t)
    assert d.lattice == (s.lattice.h, s.lattice.b, s.lattice.t)
    assert d.col == (s.column.h, s.column.b, s.column.t)


def test_picked_sections_reach_the_drawing(drawn):
    """Подбор дал □50x50x3.5 — именно он и оказался на чертеже."""
    _f2d, _f3d, d = drawn
    p = loads.read_input(INPUT)
    s, _results, _picked = run_mod.iterate(p)
    assert d.chord == (s.chord.h, s.chord.b, s.chord.t)
    assert d.chord != (80.0, 80.0, 4.0), "это прежний хардкод, а не подбор"


# --------------------------------------------------------------------------
# Целостность DXF
# --------------------------------------------------------------------------


def test_dxf_audits_clean(drawn):
    """`doc.audit()` без ошибок — оба файла."""
    f2d, f3d, _d = drawn
    for path in (f2d, f3d):
        auditor = ezdxf.readfile(str(path)).audit()
        assert not auditor.errors, f"{path}: {auditor.errors}"


def test_dimensions_are_not_multiplied_by_dimlfac(drawn):
    """Грабля ezdxf: `dimlfac` = 100 в стиле EZDXF выводит размеры ×100.

    Проверка прямая — множество размеров обязано совпасть с натурой,
    12000 мм пролёта, а не 1200000.
    """
    f2d, _f3d, _d = drawn
    doc = ezdxf.readfile(str(f2d))
    dims = sorted({round(e.get_measurement())
                   for e in doc.modelspace().query("DIMENSION")})
    assert dims == EXPECTED_DIMS


def test_3d_model_is_meshes_not_solids(drawn):
    """3DSOLID `ezdxf` не пишет — объём даётся замкнутыми MESH."""
    _f2d, f3d, _d = drawn
    msp = ezdxf.readfile(str(f3d)).modelspace()
    assert len(msp.query("MESH")) > 0
    assert len(msp.query("3DSOLID")) == 0


# --------------------------------------------------------------------------
# Главное: чертёж следует за входом
# --------------------------------------------------------------------------


def test_changed_input_changes_the_drawing(tmp_path):
    """Пролёт 12 -> 15 м: и сечения, и размеры на чертеже обязаны поехать.

    Это и есть смысл этапа: рассогласовать расчёт и чертёж нельзя, потому
    что источник у них один.
    """
    obj = tmp_path / "объект15"
    obj.mkdir()
    text = open(INPUT, encoding="utf-8").read().replace(
        "пролёт: 12.0", "пролёт: 15.0")
    (obj / "входные.yaml").write_text(text, encoding="utf-8")

    f2d, _f3d, d = drawings.draw_object(obj)
    assert d.span == pytest.approx(15000)

    dims = sorted({round(e.get_measurement())
                   for e in ezdxf.readfile(str(f2d)).modelspace()
                   .query("DIMENSION")})
    assert 15000 in dims and 12000 not in dims

    # больший пролёт — больше усилия — тяжелее пояс
    base = loads.read_input(INPUT)
    s_base, _r, _p = run_mod.iterate(base)
    assert d.chord[0] > s_base.chord.h


def test_purlins_and_rails_reach_the_drawing(drawn):
    """Прогоны и фахверк на чертеже — подобранные, а не умолчания.

    Пока это был блок «принято конструктивно», чертёж рисовал прогоны
    □60×40×3 с решёткой □25×25×2 — притом что □25×25×2 вообще вне
    ГОСТ 30245, — а расчёт давал □50×50×3 и □40×40×3.
    """
    _f2d, _f3d, d = drawn
    p = loads.read_input(INPUT)
    s, _results, _picked = run_mod.iterate(p)
    sec = secondary.pick_secondary(
        p, {c.name: c for c in loads.snow_cases(p)}["С1"],
        loads.wind_load(p), loads.dead_load(p),
        gamma_n_val=norms.gamma_n(p.kc_class).value)
    assert d.purlin_chord == (sec.purlin.chord.h, sec.purlin.chord.b,
                              sec.purlin.chord.t)
    assert d.purlin_lat != (25, 25, 2), "это позиция вне ГОСТ 30245"
    assert d.rail == (sec.rail.profile.h, sec.rail.profile.b,
                      sec.rail.profile.t)


def test_detailing_block_still_keeps_its_defaults():
    """Что расчётом ПО-ПРЕЖНЕМУ не подтверждено, остаётся умолчанием.

    Узловые детали, связи и оформление движок не подбирает — они
    вынесены отдельным блоком и переопределяются, не трогая расчётные
    поля.
    """
    p = loads.read_input(INPUT)
    s, _results, _picked = run_mod.iterate(p)
    d = drawings.P.from_project(p, s)
    assert d.flange_t == 14.0 and d.gusset_t == 10.0
    assert d.base_plate == (400, 400, 20)
    assert d.brace_d == 20.0
    d2 = drawings.P.from_project(p, s, flange_t=16.0)
    assert d2.flange_t == 16.0 and d2.chord == d.chord
