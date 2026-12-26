"""가짜 42번 (SAM 3): GPU 파이썬이 폴더를 인자로 받아 바로 돌린다. 그림마다 한 줄을 낸다."""
import argparse
import json
import os
from pathlib import Path

import _fake

_fake.begin("42sam3")
ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--cam-spacing", type=float, default=2.0)
ap.add_argument("--max-views", type=int, default=400)
ap.add_argument("--cam-height", type=float, default=1.4)
ap.add_argument("--min-views", type=int, default=2)
ap.add_argument("--min-coverage", type=float, default=0.3)
a = ap.parse_args()
folder = Path(a.folder)
n = int(os.environ.get("FAKE_OBJECTS", "2"))
print(f"[카메라] 3개 (높이 {a.cam_height} m)")
for i in range(3):
    print(f"  그림 {i + 1}/3: 물체 {n}개")
(folder / "objects.npz").write_bytes(b"")
(folder / "objects.json").write_text(json.dumps(dict(objects=[dict(id=i, kind="standing", points=500) for i in range(n)])))
print(f"[물체] {n}개")
