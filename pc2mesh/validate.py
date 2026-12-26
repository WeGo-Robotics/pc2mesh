"""pc2mesh validate: 월드 묶음 계약 검사.

월드 묶음은 38번이 tiles/ 에 쓰는 폴더다 (world.sdf, tiles.json, models/, 물체를 뺐으면 objects.json).
플랫폼의 메시 가져오기가 경고를 낼 것을 여기서 먼저 잡는다. 기준 숫자와 재는 법은 플랫폼 (mesh_budget.py)과 같다.

  실패  파일       world.sdf 가 읽히고, include 마다 models/ 에 모델이 있고, include 이름이 겹치지 않는다
        타일 표    tiles.json 이 world_tiles/v1 이고 (정한 필드만), 타일마다 월드에 한 번 배치된다
        모델       모델 폴더의 파일이 다 있고, 메시의 면이 있는 꼭짓점만 가리키고 좌표가 유한한 수이고,
                   충돌 OBJ 에 꼭짓점 법선(vn)이 있고, 텍스처가 JPEG 다
        타일 경계  메시가 bounds 를 0.10 m 넘지 않고, 이웃 타일의 bounds 가 겹치거나 벌어지지 않는다 (0.01 m)
  정책  예산       모델 하나의 보기용 100만·충돌용 10만 삼각형, 텍스처 긴 변 8192 px, 월드 보기용 합 3,000만
                   (충돌용은 collision.obj 의 면을 그대로 센다: 바닥 패치와 벽 치마를 더한 뒤의 수)
                   budget 이 "warn" 이면 경고, "error" 면 실패다. 넘어도 쓸 수 있는 묶음이라 기본은 경고다
  경고  바닥 이음매 이웃 타일 사이 경계 띠 (±0.10 m)의 바닥 덮임이 안쪽 띠 (0.3~0.6 m) 의 0.5 배 이상이다
"""
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TILES_SCHEMA = "world_tiles/v1"
VISUAL_MAX = 1_000_000         # 모델 하나의 보기용 삼각형
COLLISION_MAX = 100_000        # 모델 하나의 충돌용 삼각형
TEXTURE_PX_MAX = 8192          # 텍스처 긴 변
WORLD_VISUAL_MAX = 30_000_000  # 월드의 보기용 삼각형 합 (메시 파일마다 한 번)
TOUCH_TOL = 0.01               # 경계가 이만큼 안에서 맞닿으면 이웃이다 [m]
GAP_NEAR = 1.0                 # 이보다 좁게 떨어진 경계는 틈으로 본다 [m]
EXTENT_TOL = 0.10              # 메시가 경계를 이보다 넘으면 이웃과 겹친다 [m]
SEAM_RES = 0.01                # 바닥 덮임을 재는 줄 폭 [m]
SEAM_STRIP = 0.10              # 경계선 양쪽 이 폭에서 가장 덜 덮인 줄
SEAM_BAND = (0.3, 0.6)         # 견줄 안쪽 띠 (경계선에서 떨어진 거리)
SEAM_REF_PCT = 10              # 안쪽 띠 줄 덮임의 이 백분위수와 견준다
SEAM_WARN = 0.5                # 경계 띠 덮임이 안쪽의 이 비율보다 낮으면 틈
SEAM_MIN_SPAN = 0.5            # 이보다 짧게 맞닿은 경계는 보지 않는다 [m]
SEAM_MIN_FLOOR = 0.2           # 안쪽 띠 바닥 덮임이 이보다 낮으면 바닥을 못 본 것으로 둔다
FLOOR_BAND = 0.15              # 보기용 바닥: 수평이고 z 가 0 에서 이만큼 안
SEAM_SAMPLES_MAX = 20_000_000
MTL_MAPS = ("map_kd", "map_ka", "map_ks", "map_ke", "map_d", "map_bump", "bump", "norm", "map_pr", "map_pm", "map_ns", "disp")

ABSENT = np.iinfo(np.int64).min   # 면이 적지 않은 번호 (vt, vn)
_FACE = re.compile(rb"(?m)^f[ \t]+([^\r\n]*)")
_VERT = re.compile(rb"(?m)^v[ \t]+([^\r\n]*)")
_NORMAL = re.compile(rb"(?m)^vn[ \t]")
_TEXCOORD = re.compile(rb"(?m)^vt[ \t]")
_MTLLIB = re.compile(rb"(?m)^mtllib[ \t]+([^\r\n]+)")
_MODEL_URI = re.compile(r"^model://([^/]+)")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


# ── 파일 읽기 ──

def _face_refs(tokens):
    """면의 꼭짓점 표기 (v, v/vt, v//vn, v/vt/vn) → (N, 3) 정수 [v, vt, vn]. 적지 않은 자리는 ABSENT, 읽을 수 없는 것은 0 (없는 번호)."""
    n, text = len(tokens), b" ".join(tokens)
    slashes, doubles = text.count(b"/"), text.count(b"//")
    columns = {(0, 0): (0,), (n, 0): (0, 1), (2 * n, n): (0, 2), (2 * n, 0): (0, 1, 2)}.get((slashes, doubles)) if n else None
    out = np.full((n, 3), ABSENT, dtype=np.int64)
    if columns:   # 표기가 한 가지인 파일 (Open3D 가 쓴 OBJ): 한꺼번에 읽는다
        try:
            flat = np.array(text.replace(b"/", b" ").split(), dtype=np.int64)
        except (ValueError, OverflowError):
            flat = np.zeros(0)
        if len(flat) == n * len(columns) and all(t.count(b"/") == tokens[0].count(b"/") for t in tokens):
            out[:, columns] = flat.reshape(n, -1)
            return out
    for i, token in enumerate(tokens):
        parts = token.split(b"/")
        try:
            out[i, :len(parts)] = [int(p) if p or k == 0 else ABSENT for k, p in enumerate(parts)]
        except (ValueError, OverflowError):
            out[i] = 0
    return out


def _vertices(lines):
    """v 줄 → (N, 3) 좌표. 읽을 수 없는 줄은 NaN 이다."""
    rows = [line.split()[:3] for line in lines]
    try:
        V = np.array(rows, dtype=float)
        if V.shape == (len(rows), 3):
            return V
    except ValueError:
        pass
    V = np.full((len(rows), 3), np.nan)
    for i, row in enumerate(rows):
        try:
            V[i] = [float(x) for x in row]
        except ValueError:
            pass
    return V


def read_obj(path):
    """OBJ 에서 검사에 쓰는 것: 삼각형 수 (다각형은 꼭짓점 수 - 2), 삼각형 좌표 (M, 3, 3), vn 줄 수, mtllib 이름, 깨진 면과 꼭짓점의 수.
    깨진 면 (꼭짓점이 셋보다 적거나, 없는 v·vt·vn 을 가리킨다)은 삼각형 수에는 들어가고 좌표에는 없다."""
    data = Path(path).read_bytes()
    faces = [f.split() for f in _FACE.findall(data)]
    V, normals = _vertices(_VERT.findall(data)), len(_NORMAL.findall(data))
    size = np.array([len(f) for f in faces], dtype=np.int64)
    refs = _face_refs([t for f in faces for t in f])
    face_of = np.repeat(np.arange(len(faces)), size)
    bad_ref = np.zeros(len(refs), dtype=bool)
    for k, count in enumerate((len(V), len(_TEXCOORD.findall(data)), normals)):
        ref = refs[:, k]
        at = np.where(ref < 0, ref + count, ref - 1)   # 음수는 끝에서 센다
        bad_ref |= (ref != ABSENT) & ((at < 0) | (at >= count))
        if k == 0:
            vertex = at
    bad = size < 3
    bad[face_of[bad_ref]] = True
    # 다각형은 부채꼴로 나눈다: (첫 꼭짓점, j, j + 1)
    fans = np.maximum(size - 2, 0)
    first = np.repeat(np.cumsum(size) - size, fans)
    j = np.arange(fans.sum()) - np.repeat(np.cumsum(fans) - fans, fans) + 1
    corner = np.stack([first, first + j, first + j + 1], axis=1)[~np.repeat(bad, fans)]
    return dict(triangles=int(fans.sum()), tris=V[vertex[corner]] if len(corner) else np.zeros((0, 3, 3)), normals=normals,
                mtllibs=[m.decode("utf-8", errors="replace").strip() for m in _MTLLIB.findall(data)],
                bad_faces=int(bad.sum()), bad_vertices=int((~np.isfinite(V).all(axis=1)).sum()))


def jpeg_size(path):
    """JPEG 의 (가로, 세로). JPEG 가 아니거나 읽지 못하면 None. 머리만 읽는다."""
    with open(path, "rb") as f:
        if f.read(2) != b"\xff\xd8":
            return None
        while True:
            b = f.read(1)
            while b and b != b"\xff":
                b = f.read(1)
            while b == b"\xff":
                b = f.read(1)
            if not b:
                return None
            marker = b[0]
            if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:   # 길이가 없는 표시
                continue
            head = f.read(2)
            if len(head) < 2:
                return None
            length = int.from_bytes(head, "big")
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):   # SOF: 그림 크기가 여기 있다
                d = f.read(5)
                if len(d) < 5:
                    return None
                return int.from_bytes(d[3:5], "big"), int.from_bytes(d[1:3], "big")
            f.seek(length - 2, 1)


def pose_matrix(text):
    """SDF <pose> (x y z roll pitch yaw) → 4x4."""
    v = [float(x) for x in (text or "").split()] + [0.0] * 6
    x, y, z, roll, pitch, yaw = v[:6]
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    m = np.eye(4)
    m[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    m[:3, 3] = (x, y, z)
    return m


# ── 바닥 이음매 (플랫폼 mesh_budget.py 의 seam_ratio 와 같은 계산) ──

def _cover(tris2, ox, oy, res, w, h, density=6.0, seed=3):
    """xy 삼각형 (N, 3, 2)이 덮는 칸 [h, w]. 넓이에 비례해 점을 뿌린다."""
    g = np.zeros((h, w), dtype=bool)
    if len(tris2) == 0:
        return g
    a, b, c = tris2[:, 0], tris2[:, 1], tris2[:, 2]
    area = 0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    n = np.ceil(area / (res * res) * density).astype(np.int64) + 1
    if n.sum() > SEAM_SAMPLES_MAX:
        n = np.maximum(1, (n * (SEAM_SAMPLES_MAX / n.sum())).astype(np.int64))
    idx = np.repeat(np.arange(len(tris2)), n)
    rng = np.random.default_rng(seed)
    su, v = np.sqrt(rng.random(len(idx))), rng.random(len(idx))
    p = (1 - su)[:, None] * a[idx] + (su * (1 - v))[:, None] * b[idx] + (su * v)[:, None] * c[idx]
    p = np.concatenate([p, a, b, c])
    col = np.floor((p[:, 0] - ox) / res).astype(np.int64)
    row = np.floor((p[:, 1] - oy) / res).astype(np.int64)
    ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    g[row[ok], col[ok]] = True
    return g


def seam_ratio(floor, axis, at, span):
    """경계선 (axis 가 x 면 x = at)을 따라 span 구간의 바닥 이음. floor 는 두 타일의 바닥 삼각형 (N, 3, 3).
    경계 띠에서 가장 덜 덮인 줄 ÷ 안쪽 띠의 덜 덮인 줄 (하위 10%). 바닥을 못 본 곳이면 None."""
    if len(floor) == 0:
        return None
    t = floor[:, :, :2] if axis == "x" else floor[:, :, [1, 0]]   # 경계선이 세로가 되게 돌린다
    reach = SEAM_BAND[1] + 0.05
    lo, hi = t.min(axis=1), t.max(axis=1)
    keep = (hi[:, 0] >= at - reach) & (lo[:, 0] <= at + reach) & (hi[:, 1] >= span[0]) & (lo[:, 1] <= span[1])
    w = int(round(2 * reach / SEAM_RES))
    h = max(1, int(math.ceil((span[1] - span[0]) / SEAM_RES)))
    cov = _cover(t[keep], at - reach, span[0], SEAM_RES, w, h)
    col = cov.mean(axis=0)
    u = at - reach + (np.arange(w) + 0.5) * SEAM_RES - at
    band = col[(np.abs(u) >= SEAM_BAND[0]) & (np.abs(u) <= SEAM_BAND[1])]
    strip = col[np.abs(u) <= SEAM_STRIP]
    ref = float(np.percentile(band, SEAM_REF_PCT)) if band.size else 0.0
    if band.size == 0 or band.mean() < SEAM_MIN_FLOOR or ref <= 0:
        return None
    return round(float(strip.min() / ref), 3)


def _floor_ring(tris, bounds):
    """타일 경계 근처 (안팎 SEAM_BAND 끝까지)의 수평 바닥 삼각형만."""
    if len(tris) == 0:
        return tris
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    a2 = np.linalg.norm(n, axis=1)
    nz = np.divide(np.abs(n[:, 2]), a2, out=np.zeros(len(tris)), where=a2 > 1e-12)
    zc = tris[:, :, 2].mean(axis=1)
    f = tris[(nz > 0.95) & (np.abs(zc) <= FLOOR_BAND)]
    if len(f) == 0:
        return f
    x0, y0, x1, y1 = bounds
    r = SEAM_BAND[1] + 0.1
    lo, hi = f[:, :, :2].min(axis=1), f[:, :, :2].max(axis=1)
    near = (lo[:, 0] <= x0 + r) | (hi[:, 0] >= x1 - r) | (lo[:, 1] <= y0 + r) | (hi[:, 1] >= y1 - r)
    return f[near]


# ── 검사 ──

class Report:
    def __init__(self, budget):
        self.problems, self.over_budget = [], self.error if budget == "error" else self.warning

    def error(self, code, message, model=None):
        self.problems.append(dict(code=code, severity="error", message=message, **({"model": model} if model else {})))

    def warning(self, code, message, model=None):
        self.problems.append(dict(code=code, severity="warning", message=message, **({"model": model} if model else {})))


def _n(v):
    return f"{v:,}"


def _read_tiles(path, rep):
    """tiles.json 을 읽어 타일 목록을 돌려준다. 형식이 틀리면 실패를 적고 None."""
    if not path.is_file():
        rep.error("tiles.missing", "tiles.json 이 없다")
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        rep.error("tiles.invalid", f"tiles.json 을 읽지 못했다: {e}")
        return None
    why = None
    if not isinstance(doc, dict) or doc.get("schema") != TILES_SCHEMA:
        why = f'schema 가 "{TILES_SCHEMA}" 가 아니다'
    elif set(doc) - {"schema", "tiles"}:
        why = "모르는 필드: " + ", ".join(sorted(set(doc) - {"schema", "tiles"}))
    elif not isinstance(doc.get("tiles"), list) or not doc["tiles"]:
        why = "tiles 가 비었다"
    else:
        seen = set()
        for i, t in enumerate(doc["tiles"]):
            where = f"tiles[{i}]"
            if not isinstance(t, dict):
                why = f"{where} 가 객체가 아니다"
            elif set(t) - {"model", "level", "bounds", "sha256"}:
                why = f"{where} 에 모르는 필드: " + ", ".join(sorted(set(t) - {"model", "level", "bounds", "sha256"})) + " (타일마다의 수치는 result.json 에 둔다)"
            elif not isinstance(t.get("model"), str) or not t["model"]:
                why = f"{where}.model 이 없다"
            elif t["model"] in seen:
                why = f"타일 모델이 두 번 나온다: {t['model']}"
            elif not isinstance(t.get("level", ""), str):
                why = f"{where}.level 이 글이 아니다"
            elif "sha256" in t and t["sha256"] is not None and not (isinstance(t["sha256"], str) and _SHA256.match(t["sha256"])):
                why = f"{where}.sha256 이 64자 16진수가 아니다"
            else:
                b = t.get("bounds")
                ok = (isinstance(b, list) and len(b) == 4
                      and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in b))
                if not ok:
                    why = f"{where}.bounds 는 수 넷 (x0, y0, x1, y1) 이다"
                elif not (b[2] > b[0] and b[3] > b[1]):
                    why = f"{where}.bounds 는 x0 < x1, y0 < y1 이다 ({b})"
            if why:
                break
            seen.add(t["model"])
    if why:
        rep.error("tiles.invalid", f"tiles.json 이 {TILES_SCHEMA} 형식이 아니다: {why}")
        return None
    return [dict(model=t["model"], level=t.get("level", ""), bounds=[float(v) for v in t["bounds"]]) for t in doc["tiles"]]


def _model_meshes(folder, name, rep):
    """모델 폴더의 model.config → SDF → 보기용·충돌용 메시 파일. 못 읽으면 실패를 적고 None."""
    config = folder / "model.config"
    if not config.is_file():
        rep.error("model.file_missing", f"모델 {name}: model.config 가 없다", name)
        return None
    try:
        sdf_name = (ET.parse(config).getroot().findtext("sdf") or "").strip()
        sdf = folder / sdf_name
        root = ET.parse(sdf).getroot().find("model") if sdf_name and sdf.is_file() else None
    except ET.ParseError as e:
        rep.error("model.sdf", f"모델 {name}: model.config 나 SDF 를 읽지 못했다 ({e})", name)
        return None
    if root is None:
        rep.error("model.file_missing", f"모델 {name}: model.config 가 가리키는 SDF ({sdf_name or '없음'}) 가 없다", name)
        return None
    found = {}
    for kind in ("visual", "collision"):
        uris = [(g.findtext("geometry/mesh/uri") or "").strip() for g in root.iter(kind)]
        uris = [u for u in uris if u]
        if len(uris) != 1:
            rep.error("model.sdf", f"모델 {name}: SDF 의 {kind} 메시는 하나여야 한다 ({len(uris)}개)", name)
            return None
        m = _MODEL_URI.match(uris[0])
        path = folder.parent / uris[0][len("model://"):] if m else folder / uris[0]
        if not path.is_file():
            rep.error("model.file_missing", f"모델 {name}: {kind} 메시 {uris[0]} 가 없다", name)
            return None
        found[kind] = path
    return found


def _textures(obj_path, mtllibs, name, rep):
    """보기용 OBJ 의 재질 파일이 가리키는 텍스처들. 없는 파일은 실패로 적는다."""
    out = []
    for lib in mtllibs:
        mtl = obj_path.parent / lib
        if not mtl.is_file():
            rep.error("model.file_missing", f"모델 {name}: 재질 파일 {lib} 가 없다", name)
            continue
        for line in mtl.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0].lower() in MTL_MAPS:
                tex = mtl.parent / parts[-1]
                if tex.is_file():
                    out.append(tex)
                else:
                    rep.error("model.file_missing", f"모델 {name}: 텍스처 {parts[-1]} 가 없다", name)
    return out


def validate_world(folder, budget="warn"):
    """월드 묶음 폴더를 검사한다. dict(ok, policy, problems, stats) 를 돌려준다. ok 는 실패가 하나도 없다는 뜻이다."""
    t0 = time.time()
    folder, rep = Path(folder), Report(budget)
    stats = dict(models=0, tiles=0, objects=0, visual_triangles=0, collision_triangles=0, seams=[])

    def done():
        stats["seconds"] = round(time.time() - t0, 1)
        return dict(ok=not any(p["severity"] == "error" for p in rep.problems), policy=dict(budget=budget), problems=rep.problems, stats=stats)

    # 파일: world.sdf 와 include
    world_sdf = folder / "world.sdf"
    try:
        world = ET.parse(world_sdf).getroot().find("world")
    except (OSError, ET.ParseError) as e:
        world, why = None, str(e)
    else:
        why = "<world> 가 없다"
    if world is None:
        rep.error("world.unreadable", f"world.sdf 를 읽지 못했다: {why}")
        return done()
    includes, names = {}, set()   # 모델 이름 → include 목록
    for inc in world.findall("include"):
        uri = (inc.findtext("uri") or "").strip()
        m = _MODEL_URI.match(uri)
        if not m:
            rep.error("world.include", f"world.sdf 의 include uri 가 model://<이름> 꼴이 아니다: {uri or '(비었다)'}")
            continue
        name = (inc.findtext("name") or m.group(1)).strip()
        if name in names:
            rep.error("world.include", f"world.sdf 의 include 이름이 겹친다: {name}")
        names.add(name)
        includes.setdefault(m.group(1), []).append(inc)
    models_root = folder / "models"
    for name in sorted(includes):
        if not (models_root / name).is_dir():
            rep.error("world.model_missing", f"world.sdf 가 include 한 모델 {name} 이 models/ 에 없다", name)

    # 타일 표
    tiles = _read_tiles(folder / "tiles.json", rep) or []
    stats["tiles"] = len(tiles)
    tile_names = {t["model"] for t in tiles}
    for t in tiles:
        placed = len(includes.get(t["model"], []))
        if placed != 1:
            rep.error("tiles.placement", f"타일 {t['model']}: 월드에 {placed}번 배치되었다 (한 번이어야 한다)", t["model"])

    # 모델과 예산. 타일은 경계 검사에 쓸 삼각형도 읽는다
    geom = {}           # 타일 이름 → 보기용·충돌용 삼각형 (월드 좌표)
    visual_files = {}   # 보기용 메시 파일 → 삼각형 수 (월드 합은 파일마다 한 번)
    for name in sorted(includes):
        d = models_root / name
        if not d.is_dir():
            continue
        stats["models"] += 1
        meshes = _model_meshes(d, name, rep)
        if meshes is None:
            continue
        is_tile = name in tile_names
        visual, collision = read_obj(meshes["visual"]), read_obj(meshes["collision"])
        for label, mesh in (("보기용", visual), ("충돌용", collision)):
            if mesh["bad_faces"] or mesh["bad_vertices"]:
                rep.error("model.mesh", f"모델 {name}: {label} 메시가 깨졌다 (없는 꼭짓점을 가리키거나 읽을 수 없는 면 {_n(mesh['bad_faces'])}개, "
                                        f"좌표가 유한한 수가 아닌 꼭짓점 {_n(mesh['bad_vertices'])}개)", name)
        visual_files[str(meshes["visual"].resolve())] = visual["triangles"]
        stats["collision_triangles"] += collision["triangles"]
        if visual["triangles"] == 0 or collision["triangles"] == 0:
            rep.error("model.empty", f"모델 {name}: 삼각형이 없는 메시가 있다 (보기용 {_n(visual['triangles'])}, 충돌용 {_n(collision['triangles'])})", name)
        if collision["normals"] == 0:
            rep.error("model.collision_normals", f"모델 {name}: 충돌 OBJ 에 꼭짓점 법선 (vn) 이 없다", name)
        if visual["triangles"] > VISUAL_MAX:
            rep.over_budget("budget.visual", f"모델 {name}: 보기용 삼각형 {_n(visual['triangles'])}개 (예산 {_n(VISUAL_MAX)})", name)
        if collision["triangles"] > COLLISION_MAX:
            rep.over_budget("budget.collision", f"모델 {name}: 충돌용 삼각형 {_n(collision['triangles'])}개 (예산 {_n(COLLISION_MAX)})", name)
        textures = _textures(meshes["visual"], visual["mtllibs"], name, rep)
        if not visual["mtllibs"]:
            rep.error("model.texture", f"모델 {name}: 보기용 OBJ 에 재질 파일 (mtllib) 이 없다", name)
        elif not textures:
            rep.error("model.texture", f"모델 {name}: 재질 파일이 텍스처를 가리키지 않는다", name)
        for tex in textures:
            size = jpeg_size(tex)
            if size is None:
                rep.error("model.texture", f"모델 {name}: 텍스처 {tex.name} 가 JPEG 가 아니다", name)
            elif max(size) > TEXTURE_PX_MAX:
                rep.over_budget("budget.texture", f"모델 {name}: 텍스처 {tex.name} 긴 변 {max(size)} px (예산 {TEXTURE_PX_MAX})", name)
        if is_tile and len(includes[name]) == 1:
            pose = includes[name][0].find("pose")
            mat = pose_matrix(pose.text) if pose is not None and pose.text else None
            place = (lambda t: t @ mat[:3, :3].T + mat[:3, 3]) if mat is not None else (lambda t: t)
            geom[name] = dict(visual=place(visual["tris"]), collision=place(collision["tris"]))
    stats["objects"] = stats["models"] - sum(1 for t in tiles if (models_root / t["model"]).is_dir())
    stats["visual_triangles"] = sum(visual_files.values())
    if stats["visual_triangles"] > WORLD_VISUAL_MAX:
        rep.over_budget("budget.world", f"월드 보기용 삼각형이 {_n(stats['visual_triangles'])}개다 (예산 {_n(WORLD_VISUAL_MAX)})")

    # 타일 경계: 메시가 bounds 를 넘는지
    rings = {}
    for t in tiles:
        g = geom.get(t["model"])
        if g is None:
            continue
        x0, y0, x1, y1 = t["bounds"]
        for kind, label in (("visual", "보기용"), ("collision", "충돌용")):
            tris = g[kind]
            if len(tris) == 0:
                continue
            lo, hi = tris[:, :, :2].reshape(-1, 2).min(axis=0), tris[:, :, :2].reshape(-1, 2).max(axis=0)
            out = max(x0 - lo[0], y0 - lo[1], hi[0] - x1, hi[1] - y1)
            if out > EXTENT_TOL:
                rep.error("tiles.extent", f"타일 {t['model']}: {label} 메시가 경계 밖으로 {out:.2f} m 나간다 (허용 {EXTENT_TOL:g} m)", t["model"])
        rings[t["model"]] = _floor_ring(g["visual"], t["bounds"])
    geom.clear()

    # 타일 경계: 이웃 bounds 의 겹침·틈, 그리고 바닥 이음매
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            a, b = tiles[i], tiles[j]
            if a["level"] != b["level"]:
                continue
            A, B = a["bounds"], b["bounds"]
            ix = min(A[2], B[2]) - max(A[0], B[0])
            iy = min(A[3], B[3]) - max(A[1], B[1])
            if ix > TOUCH_TOL and iy > TOUCH_TOL:
                rep.error("tiles.bounds_overlap", f"타일 {a['model']} 와 {b['model']} 의 경계가 {min(ix, iy):.2f} m 겹친다 (tiles.json bounds)")
                continue
            for axis, gap, along in (("x", ix, iy), ("y", iy, ix)):
                if along <= SEAM_MIN_SPAN:
                    continue
                if TOUCH_TOL < -gap < GAP_NEAR:
                    rep.error("tiles.bounds_gap", f"타일 {a['model']} 와 {b['model']} 의 경계 사이가 {-gap:.2f} m 떨어져 있다 (tiles.json bounds)")
                elif abs(gap) <= TOUCH_TOL:
                    k0, k1 = (0, 2) if axis == "x" else (1, 3)
                    at = A[k1] if abs(A[k1] - B[k0]) <= TOUCH_TOL else A[k0]
                    o0, o1 = (1, 3) if axis == "x" else (0, 2)
                    span = (max(A[o0], B[o0]), min(A[o1], B[o1]))
                    ratio = None
                    if a["model"] in rings and b["model"] in rings:
                        ratio = seam_ratio(np.concatenate([rings[a["model"]], rings[b["model"]]]), axis, at, span)
                    stats["seams"].append(dict(a=a["model"], b=b["model"], axis=axis, at=round(at, 3), floor_ratio=ratio))
                    if ratio is not None and ratio < SEAM_WARN:
                        rep.warning("tiles.seam", f"타일 {a['model']} 와 {b['model']} 사이 ({axis} = {at:g} m) 바닥에 틈이 있다: "
                                                  f"경계를 따라 가장 덜 덮인 줄이 안쪽의 {ratio:.0%} 만 덮였다")
    return done()


def main(folder, budget="warn", out=None, err=None):
    """pc2mesh validate <폴더>: 문제를 표준 오류에 한 줄씩, 결과를 표준 출력에 JSON 으로 쓴다. 실패가 없으면 0, 있으면 1, 폴더가 없으면 2."""
    import sys

    out, err = out or sys.stdout, err or sys.stderr
    folder = Path(folder)
    if not folder.is_dir():
        print(f"월드 묶음 폴더가 없다: {folder}", file=err)
        return 2
    result = validate_world(folder, budget)
    for p in result["problems"]:
        print(f"[{'실패' if p['severity'] == 'error' else '경고'}] {p['code']}: {p['message']}", file=err)
    n_err = sum(p["severity"] == "error" for p in result["problems"])
    s = result["stats"]
    print(f"월드 묶음 검사: 모델 {s['models']}개 (타일 {s['tiles']}개), 보기용 삼각형 {_n(s['visual_triangles'])}개, "
          f"실패 {n_err}건, 경고 {len(result['problems']) - n_err}건 ({s['seconds']:g}초)", file=err)
    print(json.dumps(result, ensure_ascii=False, indent=1), file=out)
    return 0 if result["ok"] else 1
