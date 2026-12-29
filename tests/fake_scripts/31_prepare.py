"""가짜 31번: inspect.json 과 prepared.ply 를 쓴다."""
import argparse
import json
import os

import _fake
from common import DATA_DIR

_fake.begin("31")
ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("--name")
ap.add_argument("--up", default="z")
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--voxel", type=float, default=0.02)
ap.add_argument("--color-cloud", action="store_true")
ap.add_argument("--no-view", action="store_true")
a = ap.parse_args()
folder = DATA_DIR / a.name
folder.mkdir(parents=True, exist_ok=True)
(folder / "prepared.ply").write_text("ply\n")
(folder / "inspect.json").write_text(json.dumps(dict(
    points_raw=1000, points=800, voxel=a.voxel, size_m=[8.0, 4.0, 3.0], height_m=3.0, tilt_deg=0.0,
    has_colors=os.environ.get("FAKE_COLORS", "1") == "1")))
print(f"[불러오기] {a.input}: 점 1,000개")
