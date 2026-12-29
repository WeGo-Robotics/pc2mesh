"""
원본 점의 색을 텍스처에 입히는 것 (31번 --color-cloud, 38·43번 --texture-color scan)을 본다.
앞쪽 시험은 34번 bake_texture 를 작은 네모 하나로 보고 (몇 초), 뒤쪽 시험은 가구 있는 합성 방을 진짜로 돌린다.

네모의 꼭짓점 색은 회색 하나로 두고 줄무늬는 점에만 넣는다. 그래서 텍스처에 줄무늬가 보이면 점에서 온 색이다.

실행:
  pytest tests/test_scan_color.py
"""
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
m31 = importlib.import_module("31_prepare")
m34 = importlib.import_module("34_export")
m43 = importlib.import_module("43_object_models")

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
SCRIPT_TIMEOUT_S = 300   # 합성 방에서 스크립트 하나에 주는 시간 [s]

SIDE = 0.16          # 네모 한 변 [m]
STRIPE = 0.04        # 줄무늬 하나의 폭 [m]
SPACING = 0.004      # 점 간격 [m]
EDGE = 0.012         # 줄무늬 경계에서 이 안은 색이 섞이므로 보지 않는다 [m]
GRAY = 0.5


def quad():
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector([[0, 0, 0], [SIDE, 0, 0], [SIDE, SIDE, 0], [0, SIDE, 0]]),
                                  o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3]]))
    m.paint_uniform_color((GRAY, GRAY, GRAY))
    return m


def stripes(x):
    """x 위치 → 0(검정) 또는 1(흰색)."""
    return (np.floor(x / STRIPE) % 2).astype(float)


def cloud(z=0.0, color=None, x_max=SIDE):
    g = np.arange(0, SIDE + SPACING / 2, SPACING)
    x, y = (a.ravel() for a in np.meshgrid(g[g <= x_max + 1e-9], g))
    c = stripes(x) if color is None else np.full(len(x), color)
    return np.c_[x, y, np.full(len(x), z)].astype(np.float32), np.repeat((c * 255).astype(np.uint8)[:, None], 3, axis=1)


def look(textured, n=4000, seed=0):
    """네모 위 아무 점들의 (x 위치 [m], 텍스처에서 읽은 밝기 0~1). 시뮬레이터처럼 UV로 읽는다."""
    rng = np.random.default_rng(seed)
    T, V = np.asarray(textured.triangles), np.asarray(textured.vertices)
    uv = np.asarray(textured.triangle_uvs).reshape(-1, 3, 2)
    w = rng.dirichlet((1, 1, 1), n)
    k = rng.integers(len(T), size=n)
    img = np.asarray(textured.textures[0])
    p = np.einsum("nc,ncd->nd", w, uv[k]) * img.shape[0]
    row = np.clip((img.shape[0] - p[:, 1]).astype(int), 0, img.shape[0] - 1)
    col = np.clip(p[:, 0].astype(int), 0, img.shape[1] - 1)
    return np.einsum("nc,ncd->nd", w, V[T[k]])[:, 0], img[row, col].mean(axis=1) / 255


def away_from_edges(x):
    d = np.abs(x / STRIPE - np.round(x / STRIPE)) * STRIPE
    return d > EDGE


def test_without_scan_the_texture_has_only_vertex_colors():
    _, got = look(m34.bake_texture(quad())[0])
    assert np.abs(got - GRAY).max() < 0.01


def test_detail_between_vertices_comes_from_the_scan():
    textured, cell, size = m34.bake_texture(quad(), scan=cloud())
    x, got = look(textured)
    ok = away_from_edges(x)
    assert np.abs(got[ok] - stripes(x[ok])).max() < 0.05
    plain, cell0, size0 = m34.bake_texture(quad())
    assert (cell, size) == (cell0, size0)
    assert np.array_equal(np.asarray(textured.triangle_uvs), np.asarray(plain.triangle_uvs))
    assert np.array_equal(np.asarray(textured.triangles), np.asarray(plain.triangles))


def test_surface_the_scan_never_saw_keeps_the_vertex_color():
    """왼쪽 절반에만 점이 있다. 점에서 COLOR_RADIUS 넘게 먼 곳(벽 치마 같은 곳)은 꼭짓점 색 그대로다."""
    x, got = look(m34.bake_texture(quad(), scan=cloud(color=1.0, x_max=SIDE / 2))[0])
    texel = SIDE / 10    # 텍스처 한 칸의 크기보다 넉넉하게 띄워서 본다 [m]
    assert np.abs(got[x < SIDE / 2 - texel] - 1.0).max() < 0.01
    assert np.abs(got[x > SIDE / 2 + m34.COLOR_RADIUS + texel] - GRAY).max() < 0.01


def test_the_near_side_of_a_thin_board_wins():
    """얇은 판: 앞면 점(흰색) 1 cm 뒤에 뒷면 점(검정)이 있어도 앞면 색이 나온다."""
    _, got = look(m34.bake_texture(quad(), scan=tuple(np.concatenate(p) for p in zip(cloud(0.0, 1.0), cloud(-0.01, 0.0))))[0])
    assert got.min() > 0.95


def test_one_point_is_enough_to_search():
    """점이 찾는 이웃 수(COLOR_NEIGHBORS)보다 적어도 된다."""
    scan = np.float32([[SIDE / 2, SIDE / 2, 0]]), np.uint8([[255, 255, 255]])
    _, got = look(m34.bake_texture(quad(), scan=scan)[0])
    assert got.max() > 0.99 and got.min() < GRAY + 0.01


@pytest.mark.parametrize("points, colors", [(0, 0), (5, 0)], ids=["empty", "no-color"])
def test_a_scan_without_colors_is_refused(points, colors):
    with pytest.raises(ValueError, match="색"):
        m34.bake_texture(quad(), scan=(np.zeros((points, 3), np.float32), np.zeros((colors, 3), np.uint8)))


def test_colors_are_found_where_the_mesh_was_before_it_moved():
    """물체 모델은 원점으로 옮긴 뒤 굽는다. at 으로 원래 자리를 주면 색이 그대로다."""
    moved = quad().translate((5, 5, 0))
    x, got = look(m34.bake_texture(moved, scan=cloud(), at=np.asarray(quad().vertices))[0])
    x = x - 5
    ok = away_from_edges(x)
    assert np.abs(got[ok] - stripes(x[ok])).max() < 0.05


def test_near_scan_keeps_a_margin_around_the_box():
    points = np.float32([[-2 * m34.COLOR_RADIUS, 0, 9], [-m34.COLOR_RADIUS / 2, 0, 9], [0, 0, 9], [0.5, 1.5, 9], [2, 0, 9]])
    kept, colors = m34.near_scan((points, np.arange(15, dtype=np.uint8).reshape(5, 3)), (0, 0), (1, 1))
    assert np.array_equal(kept, points[1:3]) and colors[:, 0].tolist() == [3, 6]


def test_one_per_cell_keeps_one_point_in_each_cell():
    P = np.float64([[0, 0, 0], [0.001, 0, 0], [0.005, 0, 0], [0, 0.005, 0], [0.0055, 0, 0], [0, 0, -0.005]])
    kept = P[m31.one_per_cell(P, 0.004)]
    cells = lambda A: {tuple(c) for c in np.floor((A - P.min(axis=0)) / 0.004).astype(int)}
    assert len(kept) == len(cells(P)) == len(cells(kept)) == 4


def test_before_feet_undoes_extend_feet():
    z = np.linspace(m43.FLOOR_BAND, 1.0, 200)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.c_[z, z, z]), o3d.utility.Vector3iVector([[0, 1, 2]]))
    assert np.allclose(m43.before_feet(np.asarray(m43.extend_feet(m).vertices)), np.c_[z, z, z])


# ── 합성 방을 진짜로 ───────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def room(tmp_path_factory):
    """가구 있는 합성 방을 꼭짓점 색과 원본 점 색으로 한 번씩. {색: tiles 폴더}, 작업 폴더"""
    path = tmp_path_factory.mktemp("scan_color")
    for script in ROOT.glob("*.py"):
        shutil.copy(script, path)

    def run(script, *args, code=0):
        p = subprocess.run([sys.executable, script, *args], cwd=path, env=ENV, capture_output=True, text=True, timeout=SCRIPT_TIMEOUT_S)
        assert p.returncode == code, f"{script} 끝난 값 {p.returncode}\n{p.stdout[-2500:]}\n{p.stderr[-2500:]}"
        return p.stdout + p.stderr

    run("21_make_synth_room.py", "--clutter", "--no-view")
    ply = str(path / "data" / "synth_clutter.ply")   # 합성 방에는 색이 없다. 줄무늬를 넣는다
    pcd = o3d.io.read_point_cloud(ply)
    pcd.colors = o3d.utility.Vector3dVector(np.repeat(stripes(np.asarray(pcd.points).sum(axis=1))[:, None], 3, axis=1))
    o3d.io.write_point_cloud(ply, pcd)
    run("31_prepare.py", "data/synth_clutter.ply", "--name", "room", "--no-view", "--color-cloud")
    run("32_clean_normals.py", "room", "--no-view")
    run("42_objects.py", "room")
    out = {}
    for color in ("vertex", "scan"):
        run("43_object_models.py", "room", "--texture-color", color)
        run("38_tiles.py", "room", "--grid", "2x1", "--with-objects", "--tile-workers", "2", "--texture-color", color, "--out", f"data/{color}")
        out[color] = path / "data" / color
    return out, path, run


def test_only_the_visual_side_changes(room):
    """충돌용 메시와 월드 배치는 색을 어떻게 입히든 바이트까지 같다."""
    out, _, _ = room
    files = {c: sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()) for c, d in out.items()}
    assert files["vertex"] == files["scan"]
    same = [f for f in files["scan"] if not Path(f).name.startswith(("visual.obj", "texture", "objects.json"))]
    assert sum(f.endswith("collision.obj") for f in same) > 2, "타일 2개와 물체가 있어야 한다"
    assert not [f for f in same if (out["vertex"] / f).read_bytes() != (out["scan"] / f).read_bytes()]
    assert [f for f in files["scan"] if f.endswith(".jpg") and (out["vertex"] / f).read_bytes() != (out["scan"] / f).read_bytes()]


def test_scan_color_never_uses_more_triangles(room):
    out, _, _ = room
    count = lambda p: sum(line.startswith("f ") for line in p.open())
    for a in sorted(out["vertex"].rglob("visual.obj")):
        b = out["scan"] / a.relative_to(out["vertex"])
        assert 0 < count(b) <= count(a), a.parent.name


def test_scan_color_without_the_cloud_says_what_to_run(room):
    """31번을 --color-cloud 없이 다시 돌리면 전의 색 점군이 지워지고, 38번은 무엇을 돌려야 하는지 알린다."""
    _, path, run = room
    run("31_prepare.py", "data/synth_clutter.ply", "--name", "room", "--no-view")
    assert not (path / "data" / "room" / "color_cloud.npz").exists()
    assert "--color-cloud" in run("38_tiles.py", "room", "--texture-color", "scan", code=1)
