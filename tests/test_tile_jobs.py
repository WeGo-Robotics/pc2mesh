"""
38번이 타일을 여러 프로세스로 나눠 만드는 것 (--tile-workers)을 본다.

앞쪽 시험은 가짜 타일 함수로 일꾼 관리만 본다 (몇 초): 결과 순서, 동시에 도는 수, 일꾼이 죽거나 오류를 낼 때, 부모가 죽을 때.
뒤쪽 시험은 합성 방을 진짜로 돌려, 차례로 만든 것과 견주고 같은 입력을 두 번 돌리면 파일이 같은지 본다.

실행:
  pytest tests/test_tile_jobs.py
"""
import ctypes
import importlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
m38 = importlib.import_module("38_tiles")

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
TILES = [dict(name=f"t{i}") for i in range(4)]
SCRIPT_TIMEOUT_S = 300      # 합성 방에서 스크립트 하나에 주는 시간 [s]
PR_SET_DUMPABLE = 4         # 리눅스 prctl: 0이면 죽을 때 덤프를 남기지 않는다
GONE_WAIT_S = 10            # 부모가 죽은 뒤 일꾼이 사라지기를 기다리는 시간 [s]
TRIANGLES_REL_TOL = 0.02    # 차례로 만든 것과 삼각형 수 차이의 상한 (비율). Poisson 스레드 수가 달라 똑같지는 않다

SEAM_TOUCH_TOL = 0.03       # 이음매 1 cm 이내 비율이 차례로 만든 것보다 낮아도 되는 폭 (비율). 차례로만 여러 번 돌려도 0.01쯤 흔들린다

def mesh(offset=0.0):
    m = o3d.geometry.TriangleMesh.create_box()
    m.translate((offset, 0, 0))
    m.compute_vertex_normals()
    m.paint_uniform_color((0.2, 0.4, 0.6))
    return m


def fake_build(tile, n_threads):
    print(f"\n===== {tile['name']} =====")
    i = int(tile["name"][1:])
    time.sleep(0.1 * (4 - i))      # 뒤 타일이 먼저 끝난다
    return dict(name=tile["name"], n_threads=n_threads, pid=os.getpid()), mesh(i), mesh(i + 10)


# ── 일꾼 관리 (가짜 타일) ─────────────────────────────────────────────────────────────────

def test_results_come_back_in_tile_order_with_one_poisson_thread(capfd):
    rows = m38.build_parallel(TILES, fake_build, workers=4)
    assert [entry["name"] for entry, _, _ in rows] == ["t0", "t1", "t2", "t3"]
    assert {entry["n_threads"] for entry, _, _ in rows} == {1}, "동시에 도는 Poisson 은 스레드 하나여야 한다"
    assert os.getpid() not in {entry["pid"] for entry, _, _ in rows}
    for i, (_, visual, collision) in enumerate(rows):   # 메시가 프로세스를 건너와도 그대로다
        for got, want in ((visual, mesh(i)), (collision, mesh(i + 10))):
            for part in ("vertices", "triangles", "vertex_normals", "vertex_colors"):
                assert np.array_equal(np.asarray(getattr(got, part)), np.asarray(getattr(want, part))), part
    out = capfd.readouterr().out
    assert sorted(re.findall(r"^===== (\S+) =====$", out, re.M)) == ["t0", "t1", "t2", "t3"], out


def test_no_more_than_the_given_workers_run_at_once():
    def build(tile, n_threads):
        t0 = time.monotonic()
        time.sleep(0.4)
        return dict(name=tile["name"], span=(t0, time.monotonic())), mesh(), mesh()

    spans = [entry["span"] for entry, _, _ in m38.build_parallel(TILES, build, workers=2)]
    most = max(sum(a <= t < b for a, b in spans) for t, _ in spans)
    assert most == 2, f"일꾼 2개로 동시에 {most}개가 돌았다"


@pytest.mark.parametrize("how, reason", [("segfault", "SIGSEGV"), ("exit", "3"), ("error", "ValueError: 점이 없다")])
def test_dead_worker_fails_at_once_and_names_the_tile(how, reason, capfd):
    """일꾼 하나가 죽으면 나머지를 내리고 바로 실패한다. 어느 타일이 왜 죽었는지 말한다 (끝없이 기다리지 않는다)."""
    def build(tile, n_threads):
        if tile["name"] != "t1":
            time.sleep(60)
        if how == "segfault":
            ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0)   # 우분투의 충돌 보고 (apport)가 십몇 초 붙잡고 /var/crash 에 파일을 남긴다
            os.kill(os.getpid(), signal.SIGSEGV)
        if how == "exit":
            os._exit(3)
        raise ValueError("점이 없다")

    t0 = time.monotonic()
    with pytest.raises(SystemExit) as e:
        m38.build_parallel(TILES, build, workers=4)
    assert time.monotonic() - t0 < 10, "나머지 타일이 끝나기를 기다렸다"
    assert "t1" in str(e.value) and reason in str(e.value), e.value
    assert "\n" not in str(e.value), "부르는 쪽은 마지막 한 줄을 사유로 쓴다"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="부모가 죽을 때 같이 끝나는 것은 리눅스에서만 된다 (prctl)")
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_workers_die_with_the_parent(tmp_path, sig):
    """취소: 부르는 쪽이 38번만 죽여도 일꾼이 남아 돌지 않는다."""
    code = ("import importlib, os, sys, time\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "m38 = importlib.import_module('38_tiles')\n"
            "def build(tile, n_threads):\n"
            f"    open(os.path.join({str(tmp_path)!r}, tile['name']), 'w').write(str(os.getpid()))\n"
            "    time.sleep(120)\n"
            "m38.build_parallel([dict(name='t0'), dict(name='t1')], build, workers=2)\n")
    p = subprocess.Popen([sys.executable, "-c", code], env=ENV)
    try:
        pids = []
        for name in ("t0", "t1"):
            until = time.monotonic() + 60
            while not ((tmp_path / name).is_file() and (tmp_path / name).read_text()):
                assert time.monotonic() < until and p.poll() is None, "일꾼이 뜨지 않았다"
                time.sleep(0.05)
            pids.append(int((tmp_path / name).read_text()))
        p.send_signal(sig)
        p.wait(10)
        until = time.monotonic() + GONE_WAIT_S
        while any(Path(f"/proc/{pid}").exists() for pid in pids) and time.monotonic() < until:
            time.sleep(0.05)
        left = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
        for pid in left:
            os.kill(pid, signal.SIGKILL)
        assert not left, f"부모가 죽었는데 일꾼이 남았다: {left}"
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_worker_count_must_be_positive():
    p = subprocess.run([sys.executable, "38_tiles.py", "없는이름", "--tile-workers", "0"], cwd=ROOT, env=ENV,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 2 and "--tile-workers" in p.stderr, p.stderr


# ── 합성 방을 진짜로 ───────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def room(tmp_path_factory):
    """합성 방을 2x2 타일로: 차례로 한 번, 일꾼 4개로 두 번. {이름: (출력, tiles 폴더, 보고)}"""
    path = tmp_path_factory.mktemp("tile_jobs")
    for script in ROOT.glob("*.py"):
        shutil.copy(script, path)

    def run(script, *args):
        p = subprocess.run([sys.executable, script, *args], cwd=path, env=ENV, capture_output=True, text=True, timeout=SCRIPT_TIMEOUT_S)
        assert p.returncode == 0, f"{script} 실패 ({p.returncode})\n{p.stdout[-2500:]}\n{p.stderr[-2500:]}"
        return p.stdout

    run("21_make_synth_room.py", "--no-view")
    run("31_prepare.py", "data/synth_room.ply", "--name", "synth_room", "--no-view")
    run("32_clean_normals.py", "synth_room", "--no-view")
    out = {}
    for tag, workers in (("one", 1), ("four", 4), ("again", 4)):
        text = run("38_tiles.py", "synth_room", "--grid", "2x2", "--tile-workers", str(workers), "--out", f"data/{tag}")
        report = json.loads((path / "data" / "synth_room" / "tiles_report.json").read_text())
        out[tag] = (text, path / "data" / tag, report)
    return out


def test_parallel_tiles_match_the_sequential_ones(room):
    (_, a, one), (_, b, four) = room["one"], room["four"]
    files = lambda d: sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
    assert files(a) == files(b)
    for name in ("world.sdf", "tiles.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert [t["name"] for t in one["tiles"]] == [t["name"] for t in four["tiles"]]
    for kind in ("visual_triangles", "collision_triangles"):
        x, y = one["totals"][kind], four["totals"][kind]
        assert abs(x - y) <= TRIANGLES_REL_TOL * x, f"{kind}: 차례로 {x:,}, 일꾼 4개 {y:,}"


def test_parallel_tile_seams_are_as_closed_as_the_sequential_ones(room):
    """이음매마다 차례로 만든 것과 견준다. 고정 기준을 쓰지 않는 까닭: 2x2에서는 차례로 만들어도 충돌용 한 곳이 약 80 %다."""
    (_, _, one), (_, _, four) = room["one"], room["four"]
    assert len(four["seams"]) == 8, "2x2 타일은 이웃이 4쌍이고 보기용·충돌용을 따로 잰다"
    for a, b in zip(one["seams"], four["seams"]):
        assert (a["pair"], a["kind"]) == (b["pair"], b["kind"])
        assert b["touch"] >= a["touch"] - SEAM_TOUCH_TOL, f"{a['pair']} {a['kind']}: 차례로 {a['touch']:.1%}, 일꾼 4개 {b['touch']:.1%}"


def test_same_input_gives_the_same_files(room):
    """Poisson 스레드가 하나고 타일마다 시드를 다시 고정하므로, 일꾼 배분과 상관없이 결과 파일이 같다."""
    (_, a, _), (_, b, _) = room["four"], room["again"]
    differ = [str(p.relative_to(a)) for p in sorted(a.rglob("*")) if p.is_file() and p.read_bytes() != (b / p.relative_to(a)).read_bytes()]
    assert not differ, f"두 번 돌린 결과가 다르다: {differ}"
