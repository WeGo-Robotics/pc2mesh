"""
실행 계약 시험 (진짜 스크립트): 합성 방 하나를 pc2mesh run 으로 끝까지 돌린다. 1분쯤 걸린다.

test_run_contract.py 는 가짜 스크립트로 계약만 본다. 여기서는 진짜 31 → 32 → 38번 (그리고 42 → 43번)이 껍데기를 거쳐
끝까지 돌고, 나온 월드 묶음이 검사를 지나는지 본다. 스크립트를 복사하지 않고 저장소에서 바로 돌린다
(껍데기가 중간 결과를 작업 폴더로 돌리므로 저장소의 data/ 를 건드리지 않는다. 그것도 여기서 확인한다).

실행:
  pytest tests/test_run_synth.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ENV = {k: v for k, v in os.environ.items() if not k.startswith("PC2MESH_")}
ENV.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")


def listing():
    """저장소의 파일과 고친 시각 (저장소를 건드렸는지 견주는 데 쓴다).
    data/ 는 이 시험이 쓰는 이름 (synth_…)만 본다. 다른 작업이 같은 때에 data/ 의 자기 폴더에 쓰고 있을 수 있다."""
    skip = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "data"}
    paths = [p for p in ROOT.rglob("*") if not skip & set(p.relative_to(ROOT).parts)]
    for mine in ROOT.glob("data/synth_*"):
        paths += [mine, *mine.rglob("*")] if mine.is_dir() else [mine]
    return {str(p.relative_to(ROOT)): p.stat().st_mtime_ns for p in paths if p.is_file()}


class Synth:
    def __init__(self, tmp):
        self.tmp = tmp
        self.before = listing()
        # 합성 방 만들기 (21번)도 임시 폴더에 쓴다
        self.script("21_make_synth_room.py", "--no-view")
        self.script("21_make_synth_room.py", "--clutter", "--no-view")

    def script(self, name, *args):
        proc = subprocess.run([sys.executable, str(ROOT / name), *args], cwd=ROOT, env={**ENV, "PC2MESH_DATA_DIR": str(self.tmp / "data")},
                              capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]

    def run(self, name, **sections):
        work, out, cfg = self.tmp / f"{name}_work", self.tmp / f"{name}_out", self.tmp / f"{name}.json"
        cfg.write_text(json.dumps({"schema": "pc2mesh_config/v1", **sections}), encoding="utf-8")
        proc = subprocess.run([sys.executable, "-m", "pc2mesh", "run", "--input", str(self.tmp / "data" / f"{name}.ply"),
                               "--work", str(work), "--out", str(out), "--config", str(cfg)],
                              cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=1800)
        assert proc.returncode == 0, f"pc2mesh run 이 {proc.returncode} 로 끝났다\n--- 표준 오류 끝부분\n{proc.stderr[-3000:]}"
        lines = [json.loads(line) for line in proc.stdout.splitlines()]
        return out, lines, json.loads((out / "result.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return Synth(tmp_path_factory.mktemp("run_synth"))


@pytest.fixture(scope="module")
def room(synth):
    return synth.run("synth_room", tiles={"grid": "2x1"})


@pytest.fixture(scope="module")
def clutter(synth):
    return synth.run("synth_clutter", tiles={"grid": "2x1"}, objects={"enabled": True, "method": "geometry"})


def check_progress(lines, stages):
    values = [line["progress"] for line in lines]
    assert values == sorted(values) and values[0] == 0.0
    assert lines[-1] == {"progress": 1.0, "stage": "done"}
    seen = []
    for line in lines:
        if not seen or seen[-1] != line["stage"]:
            seen.append(line["stage"])
    assert seen == stages + ["done"]


def test_room_runs_to_a_valid_world(room):
    out, lines, r = room
    check_progress(lines, ["prepare", "normals", "tiles", "validate"])
    assert [(line["done"], line["total"]) for line in lines if line["stage"] == "tiles" and "total" in line] == [(0, 2), (1, 2)], \
        "타일 진행이 안 나왔다 (38번의 출력 글이 바뀌었나?)"
    assert r["ok"] is True and r["error"] is None
    assert [(s["id"], s["state"]) for s in r["stages"]] == [("prepare", "done"), ("normals", "done"), ("tiles", "done"), ("validate", "done")]
    assert r["world"] == {"dir": "world", "name": "synth_room_world", "tiles": 2, "objects": 0}
    metrics = {s["id"]: s["metrics"] for s in r["stages"]}
    assert metrics["prepare"]["points"] > 100_000 and metrics["prepare"]["voxel"] == 0.02
    assert metrics["normals"]["visibility"] == "cpu" and metrics["normals"]["radius"] > 0 and metrics["normals"]["unseen_ratio"] < 0.05, \
        "법선 지표가 안 나왔다 (32번이 저장하는 배열이 바뀌었나?)"
    assert metrics["tiles"]["tiles"] == 2 and metrics["tiles"]["seams"] == 1 and metrics["tiles"]["seam_touch_min"] > 0.9
    assert metrics["validate"]["errors"] == 0 and metrics["validate"]["models"] == 2
    tiles = r["stages"][2]["items"]
    assert [t["id"] for t in tiles] == ["f1_struct_x0y0", "f1_struct_x1y0"]
    assert all(0 < t["visual_triangles"] <= 1_000_000 and 0 < t["collision_triangles"] <= 100_000 for t in tiles)
    assert sorted(p.name for p in out.iterdir()) == ["result.json", "world"]


def test_room_world_passes_validate(room):
    out, _lines, _r = room
    proc = subprocess.run([sys.executable, "-m", "pc2mesh", "validate", str(out / "world")], cwd=ROOT, env=ENV,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    doc = json.loads(proc.stdout)
    assert doc["ok"] is True and [p for p in doc["problems"] if p["severity"] == "error"] == []
    assert doc["stats"]["tiles"] == 2 and doc["stats"]["seams"][0]["floor_ratio"] is not None


def test_clutter_separates_objects(clutter):
    out, lines, r = clutter
    check_progress(lines, ["prepare", "normals", "segment", "objects", "tiles", "validate"])
    done = [(line["done"], line["total"]) for line in lines if line["stage"] == "objects" and "total" in line]
    assert done and done[-1][0] == done[-1][1], "물체 진행이 안 나왔다 (43번의 출력 글이 바뀌었나?)"
    assert r["ok"] is True
    models = r["stages"][3]["metrics"]["models"]
    assert models >= 5 and r["world"] == {"dir": "world", "name": "synth_clutter_world", "tiles": 2, "objects": models}
    assert r["stages"][2]["metrics"]["method"] == "geometry"
    assert (out / "world" / "objects.json").is_file() and (out / "world" / "models" / "f1_obj_000" / "model.sdf").is_file()
    assert r["stages"][-1]["metrics"]["models"] == 2 + models


def test_repository_is_untouched(synth, room, clutter):
    """run 은 저장소에 아무것도 쓰지 않는다. 스크립트 옆 data/ 에도 이 시험의 폴더 (synth_…)가 생기거나 바뀌지 않는다."""
    assert listing() == synth.before
