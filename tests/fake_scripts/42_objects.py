"""가짜 42번 (기하 방식): objects.npz 와 objects.json 을 쓴다. FAKE_OBJECTS 가 덩어리 수다 (기본 2)."""
import argparse
import json
import os

import numpy as np

import _fake
from common import DATA_DIR

_fake.begin("42")
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--gap", type=float, default=0.10)
a = ap.parse_args()
folder = DATA_DIR / a.name
n = int(os.environ.get("FAKE_OBJECTS", "2"))
np.savez(folder / "objects.npz", labels=np.zeros(10, dtype=int))
(folder / "objects.json").write_text(json.dumps(dict(objects=[dict(id=i, kind="standing", points=500) for i in range(n)])))
print(f"[물체] {n}개")
