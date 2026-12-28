"""가짜 common.py: 진짜와 같이 DATA_DIR 은 PC2MESH_DATA_DIR 이고, 없으면 저장소의 data/ 다."""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("PC2MESH_DATA_DIR") or Path(__file__).parent / "data")
