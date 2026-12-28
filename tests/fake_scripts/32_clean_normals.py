"""가짜 32번: normals.ply 와 지표 배열을 쓴다. PC2MESH_GPU_PYTHON 이 있으면 GPU 로 한 척한다."""
import argparse
import os

import numpy as np

import _fake
from common import DATA_DIR

_fake.begin("32")
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--radius", type=float)
ap.add_argument("--scene", choices=["auto", "room", "open"], default="auto")
ap.add_argument("--sensor-height", type=float, default=2.0)
ap.add_argument("--final", choices=["auto", "tangent", "virtual", "hybrid"], default="auto")
ap.add_argument("--no-view", action="store_true")
a = ap.parse_args()
folder = DATA_DIR / a.name
gpu = os.environ.get("PC2MESH_GPU_PYTHON")
if gpu and os.environ.get("FAKE_GPU_FALLBACK"):
    print(f"  GPU 보이는 센서 찾기 실패 (끝난 값 1), CPU로 한다: {gpu}")
elif gpu:
    print("  GPU 보이는 센서 찾기: 점 800개, 센서 4개, 0.1초")
(folder / "normals.ply").write_text("ply\n")
np.savez(folder / "virtual_choice.npz", index=np.zeros(10, dtype=int), seen=np.array([True] * 9 + [False]))
np.save(folder / "disagree.npy", np.array([False] * 8 + [True] * 2))
print(f"저장: {folder / 'normals.ply'}")
