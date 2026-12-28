"""시험용 월드 묶음: 38번이 tiles/ 에 쓰는 것과 같은 모양을 삼각형 몇 개로 만든다.

test_run_contract.py 의 검사 시험과, 가짜 번호 스크립트 (fake_scripts/) 가 같이 쓴다.
"""
import json
import shutil
from pathlib import Path

MODEL_SDF = """<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="scene">
      <visual name="visual">
        <geometry><mesh><uri>visual.obj</uri></mesh></geometry>
      </visual>
      <collision name="collision">
        <geometry><mesh><uri>collision.obj</uri></mesh></geometry>
      </collision>
    </link>
  </model>
</sdf>
"""
MODEL_CONFIG = """<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>pc2mesh 시험</description>
</model>
"""
WORLD_SDF = """<?xml version="1.0"?>
<sdf version="1.9">
  <world name="{name}">
    <gravity>0 0 -9.81</gravity>
{includes}  </world>
</sdf>
"""


def jpeg(path, width=8, height=8, **save):
    """단색 JPEG 한 장."""
    from PIL import Image

    Image.new("RGB", (width, height), (120, 130, 140)).save(path, "JPEG", **save)


def quad_obj(bounds, z=0.0, *, mtl=None, normals=False, triangles=2):
    """z 높이의 수평 사각형 OBJ. 삼각형 수를 늘리려면 꼭짓점이 많은 다각형 한 줄을 더한다 (면 수는 꼭짓점 수 - 2 로 센다)."""
    x0, y0, x1, y1 = bounds
    lines = ["# pc2mesh 시험"]
    if mtl:
        lines.append(f"mtllib {mtl}")
    lines += [f"v {x} {y} {z}" for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    if normals:
        lines += ["vn 0 0 1"] * 4
    if mtl:
        lines += ["vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1", "usemtl visual_0"]
    ref = (lambda i: f"{i}/{i}/{i}") if (mtl and normals) else (lambda i: f"{i}/{i}") if mtl else (lambda i: f"{i}//{i}") if normals else str
    lines += ["f " + " ".join(ref(i) for i in tri) for tri in ((1, 2, 3), (1, 3, 4))]
    if triangles > 2:   # 같은 꼭짓점을 되풀이하는 다각형: 넓이는 없고 면 수만 는다
        lines.append("f " + " ".join(ref(1 + i % 4) for i in range(triangles)))
    return "\n".join(lines) + "\n"


def write_model(models, name, bounds, *, z=0.0, texture=(8, 8), visual_triangles=2, collision_triangles=2,
                collision_normals=True, visual_bounds=None):
    """모델 폴더 하나. bounds 는 메시가 덮는 xy 범위 (모델 좌표)."""
    d = Path(models) / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "model.config").write_text(MODEL_CONFIG.format(name=name), encoding="utf-8")
    (d / "model.sdf").write_text(MODEL_SDF.format(name=name), encoding="utf-8")
    (d / "visual.obj").write_text(quad_obj(visual_bounds or bounds, z, mtl="visual.mtl", normals=True, triangles=visual_triangles))
    (d / "visual.mtl").write_text(f"newmtl visual_0\nKd 1.000 1.000 1.000\nmap_Kd texture_{name}.jpg\n")
    jpeg(d / f"texture_{name}.jpg", *texture)
    shutil.copyfile(d / f"texture_{name}.jpg", d / "texture.jpg")
    (d / "collision.obj").write_text(quad_obj(bounds, z, normals=collision_normals, triangles=collision_triangles))
    return d


def write_world(folder, tiles, objects=(), *, name="test_world", models=None):
    """월드 묶음 폴더. tiles 는 [(모델 이름, (x0, y0, x1, y1))], objects 는 [(모델 이름, (x, y))].
    models 는 모델 이름 → write_model 에 더 줄 인자다. 물체 모델은 원점 둘레 0.4 m 짜리이고 world.sdf 의 pose 로 놓인다."""
    folder, models = Path(folder), models or {}
    (folder / "models").mkdir(parents=True, exist_ok=True)
    includes = ""
    for model, bounds in tiles:
        write_model(folder / "models", model, bounds, **models.get(model, {}))
        includes += f"    <include>\n      <uri>model://{model}</uri>\n      <name>{model}</name>\n    </include>\n"
    rows = []
    for i, (model, (x, y)) in enumerate(objects):
        write_model(folder / "models", model, (-0.2, -0.2, 0.2, 0.2), **{"z": 0.5, **models.get(model, {})})
        includes += (f"    <include>\n      <uri>model://{model}</uri>\n      <name>{model}</name>\n"
                     f"      <pose>{x} {y} 0 0 0 0</pose>\n    </include>\n")
        rows.append(dict(name=model, id=i, pose=[x, y, 0.0, 0.0, 0.0, 0.0], kind="standing", points=500,
                         visual_triangles=2, collision_triangles=2, texture_px=8))
    (folder / "world.sdf").write_text(WORLD_SDF.format(name=name, includes=includes), encoding="utf-8")
    doc = dict(schema="world_tiles/v1", tiles=[dict(model=m, level="1F", bounds=list(b)) for m, b in tiles])
    (folder / "tiles.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    if rows:
        (folder / "objects.json").write_text(json.dumps(dict(prefix="f1_obj", objects=rows), indent=1), encoding="utf-8")
    (folder / "README.txt").write_text("시험용 월드 묶음\n", encoding="utf-8")
    return folder
