#!/usr/bin/env python3
"""
Learning New Crops Without Forgetting Where to Look:
Continual Learning for Stone-Fruit Disease Recognition on Edge Devices  (one script, one command)

The model is taught one crop at a time (e.g. apricot -> +peach -> +plum, class-incremental, one growing
22-class head). For every method, backbone, crop order and seed it records
  * accuracy on every crop seen so far after every step (forgetting, backward transfer, plasticity),
  * occlusion maps of the pathologist-boxed test photos after every step (does the model stop looking at
    the old crops' lesions?), judged against a retraining noise floor (same history, other seed),
  * INT8 (ONNX Runtime) accuracy, size and latency of the final models.

Methods     finetune, replay, ewc, lwf (ViT-B and ConvNeXt-B); l2p, coda (ViT-B only); joint (upper bound)
Orders      0: Apricot>Peach>Plum (collection order)  1: Peach>Plum>Apricot  2: Plum>Apricot>Peach
Seeds       0, 1, 2
Test data   fold 0 of the Paper-1 leakage-free 5-fold split (pHash + camera-time groups); same inner split

Stages (every unit of work is resumable; run the same command again after a power cut):
  1 index    reuse Paper-1 index.csv / boxes.json (or build them the same way)
  2 cache    reuse the Paper-1 image cache (or build it)
  3 preflight  every code path on a tiny subset with the real backbones (~10-20 min); stops early on error
  4 tune     EWC strength chosen on the inner-validation split (order 0, seed 0)
  5 units    base step 1 (shared by finetune/replay/ewc/lwf), CL methods, joint, INT8 of final models
  6 report   REPORT.md, CSV tables, figures (PNG 300 dpi + PDF)

Run:   python3 stonefruit_cl.py --data ~/stonefruit/data
"""
import argparse
import copy
import gc
import hashlib
import itertools
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXT = {".jpg", ".jpeg", ".png"}
CROPS = {"apricot": "Apricot", "peach": "Peach", "plum": "Plum"}
ORDERS = [("Apricot", "Peach", "Plum"), ("Peach", "Plum", "Apricot"), ("Plum", "Apricot", "Peach")]
MAP_RES = 112
SEED = 42

BACKBONES = {
    "vit_b":      dict(timm="vit_base_patch16_224.augreg2_in21k_ft_in1k", size=224, micro=32, lr=3e-5, vit=True,
                       label="ViT-B/16"),
    "convnext_b": dict(timm="convnext_base.fb_in22k_ft_in1k", size=224, micro=32, lr=1e-4, vit=False,
                       label="ConvNeXt-B"),
}
TEST_BACKBONES = {   # tiny untrained stand-ins, only for testing the code without a GPU / internet
    "vit_b":      dict(timm="vit_base_patch16_224", size=32, micro=8, lr=1e-3, vit=True, label="ViT-B/16",
                       kwargs=dict(img_size=32, depth=2, embed_dim=48, num_heads=2)),
    "convnext_b": dict(timm="convnext_atto", size=32, micro=8, lr=1e-3, vit=False, label="ConvNeXt-B"),
}
ALL_METHODS = ["finetune", "replay", "replay5", "replay10", "ewc", "lwf", "l2p", "coda", "joint"]
DEFAULT_METHODS = ["finetune", "replay", "ewc", "lwf", "l2p", "coda", "joint"]
SHARED = {"finetune", "replay", "replay5", "replay10", "ewc", "lwf"}        # these share the step-1 model ("base")
PROMPT = {"l2p", "coda"}                              # ViT only, frozen backbone
METHOD_LABEL = {"finetune": "Fine-tuning", "replay": "Replay", "replay5": "Replay (5/class)",
                "replay10": "Replay (10/class)", "ewc": "EWC", "lwf": "LwF", "l2p": "L2P",
                "coda": "CODA-Prompt", "joint": "Joint (upper bound)"}
METHOD_COLOR = {"finetune": "#257de0", "replay": "#f47230", "replay5": "#c2410c", "replay10": "#e8590c", "ewc": "#00b894", "lwf": "#f2a600",
                "l2p": "#ee7fac", "coda": "#008a17", "joint": "#666666"}
INT8_VARIANTS = {"sel": dict(per_channel=True, ops="MatMul,Gemm,Conv",
                             label="INT8 per-channel, MatMul/Gemm/Conv only"),
                 "tensor": dict(per_channel=False, ops="all", label="INT8 per-tensor, all operators"),
                 "sel_allcal": dict(per_channel=True, ops="MatMul,Gemm,Conv", calib="all",
                                    label="INT8 per-channel, MatMul/Gemm/Conv, calibrated on all three crops")}

# ----------------------------------------------------------------------------- helpers
LOG = None
_LOCK = None


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(msg + "\n")


def _fsync_replace(tmp, dst):
    os.replace(tmp, dst)
    try:
        fd = os.open(str(Path(dst).parent), os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
    except OSError:
        pass


def write_text(p, s):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(s)
        f.flush()
        os.fsync(f.fileno())
    _fsync_replace(tmp, p)


def save_npz(p, **kw):
    p = Path(p)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **kw)
        f.flush()
        os.fsync(f.fileno())
    _fsync_replace(tmp, p)


def load_npz(p):
    """Returns a dict, or None if the file is missing or damaged (e.g. by a power cut)."""
    p = Path(p)
    if not p.exists():
        return None
    try:
        with np.load(p) as d:
            return {k: d[k] for k in d.files}
    except Exception:
        return None


def save_torch(obj, p):
    import torch
    p = Path(p)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    _fsync_replace(tmp, p)


def load_torch(p, dev="cpu"):
    import torch
    try:
        return torch.load(p, map_location=dev, weights_only=True)
    except Exception:
        return None


def flag(out, name):
    return Path(out) / "state" / f"{name}.done"


def is_done(out, name):
    return flag(out, name).exists()


def mark_done(out, name, info=None):
    write_text(flag(out, name), json.dumps(info or {}, indent=1))


def canon_class(folder):
    f = folder.lower().replace("_", " ")
    if "healthy" in f:
        return "Healthy"
    if "bacterial" in f:
        return "Bacterial_spot"
    if "brown" in f:
        return "Brown_rot"
    if "gum" in f:
        return "Gummosis"
    if "canker" in f:
        return "Canker"
    if "crown" in f or "gall" in f:
        return "Crown_gall"
    if "nutr" in f:
        return "Nutrient_deficiency"
    if "water" in f or "other" in f:
        return "Water_stress"
    if "wilt" in f or "dieback" in f or "die back" in f:
        return "Wilting"
    if "shot" in f and ("leaf" in f or "leaves" in f):
        return "Shot_hole_leaf"
    if "shot" in f:
        return "Shot_hole_fruit"
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m, running = len(ok), 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i]))
        out[i] = running
    return out


def softmax(z, T=1.0):
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def wilcoxon_p(d):
    from scipy import stats
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 6 or not np.any(d != 0):
        return np.nan
    try:
        return float(stats.wilcoxon(d).pvalue)
    except Exception:
        return np.nan


# ============================================================================= stage 1: index (as in Paper 1)
def _photo_info(path):
    from PIL import Image, ImageOps
    import cv2
    try:
        im = Image.open(path)
        ex = im.getexif()
        model = str(ex.get(272, "") or "").strip()
        dt = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        t = None
        if dt:
            try:
                t = time.mktime(time.strptime(str(dt).strip()[:19], "%Y:%m:%d %H:%M:%S"))
            except Exception:
                t = None
        im.draft("RGB", (256, 256))
        im = ImageOps.exif_transpose(im).convert("L")
        w0, h0 = Image.open(path).size
        orient = ex.get(274, 1)
        W, H = (h0, w0) if orient in (5, 6, 7, 8) else (w0, h0)
        g = cv2.resize(np.asarray(im, dtype=np.float32), (32, 32), interpolation=cv2.INTER_AREA)
        d = cv2.dct(g)[:8, :8].flatten()
        bits = d > np.median(d[1:])
        ph = int("".join("1" if b else "0" for b in bits), 2)
        return dict(width=W, height=H, camera=model, time=t, phash=ph, ok=True)
    except Exception as e:
        return dict(ok=False, err=str(e))


def build_index(args, out):
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold
    root = Path(args.data).expanduser()
    rows = []
    for crop_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        crop = CROPS.get(crop_dir.name.lower())
        if not crop:
            continue
        for cls_dir in sorted(p for p in crop_dir.iterdir() if p.is_dir()):
            cls = canon_class(cls_dir.name)
            if cls is None:
                log(f"  WARNING: unknown class folder skipped: {cls_dir}")
                continue
            for p in sorted(cls_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in EXT:
                    rows.append(dict(path=str(p), crop=crop, cls=cls, label=f"{crop}/{cls}"))
    if not rows:
        sys.exit(f"No photos found under {root}. Expected folders Apricot/, Peach/, Plum/ inside it.")
    log(f"Found {len(rows)} photo files")
    with ThreadPoolExecutor(16) as ex:
        hashes = list(ex.map(sha256, [r["path"] for r in rows]))
    for r, h in zip(rows, hashes):
        r["sha256"] = h
    labels_of = defaultdict(set)
    for r in rows:
        labels_of[r["sha256"]].add(r["label"])
    conflict = {h for h, s in labels_of.items() if len(s) > 1}
    seen, kept, n_dup = set(), [], 0
    for r in rows:
        if r["sha256"] in conflict:
            continue
        if r["sha256"] in seen:
            n_dup += 1
            continue
        seen.add(r["sha256"])
        kept.append(r)
    n_conf = sum(1 for r in rows if r["sha256"] in conflict)
    log(f"Removed {n_dup} exact duplicates and {n_conf} files stored under two labels")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 2)) as ex:
        infos = list(ex.map(_photo_info, [r["path"] for r in kept], chunksize=8))
    kept2 = []
    for r, i in zip(kept, infos):
        if i["ok"]:
            r.update({k: v for k, v in i.items() if k != "ok"})
            kept2.append(r)
    if len(kept2) < len(kept):
        log(f"  {len(kept) - len(kept2)} unreadable photos skipped")
    df = pd.DataFrame(kept2).reset_index(drop=True)
    parent = list(range(len(df)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    for crop, sub in df.groupby("crop"):
        idx = sub.index.to_numpy()
        hs = np.array([int(x) for x in sub["phash"]], dtype=np.uint64)
        for k in range(len(idx) - 1):
            x = np.bitwise_xor(hs[k], hs[k + 1:]).view(np.uint8).reshape(-1, 8)
            for j in np.nonzero(pop[x].sum(1) <= 5)[0]:
                union(idx[k], idx[k + 1 + j])
        timed = sub[sub["time"].notna()].sort_values(["camera", "time"])
        prev, size = None, 0
        for i, r in timed.iterrows():
            if prev is not None and r["camera"] == df.at[prev, "camera"] \
                    and r["time"] - df.at[prev, "time"] <= 10 and size < 15:
                union(prev, i)
                size += 1
            else:
                size = 1
            prev = i
    roots = [find(i) for i in range(len(df))]
    gid = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    df["group"] = [gid[r] for r in roots]
    classes = sorted(df["label"].unique())
    df["y"] = df["label"].map({c: i for i, c in enumerate(classes)})
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    df["fold"] = -1
    for f, (_, te) in enumerate(sgkf.split(df, df["y"], df["group"])):
        df.loc[te, "fold"] = f
    df["phash"] = df["phash"].astype(str)

    boxes = {}
    ann_json = root / "lesion_annotations_fixed.json"
    ann_dir = root / "Annotation_Photos"
    if ann_json.exists() and ann_dir.exists():
        coco = json.loads(ann_json.read_text())
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        per_img = defaultdict(list)
        for a in coco["annotations"]:
            per_img[a["image_id"]].append(a)
        by_hash = {h: i for i, h in enumerate(df["sha256"])}
        n_miss = n_rot = 0
        for im in coco["images"]:
            p = ann_dir / im["file_name"]
            if not p.exists():
                n_miss += 1
                continue
            i = by_hash.get(sha256(p))
            if i is None:
                n_miss += 1
                continue
            W, H = int(df.at[i, "width"]), int(df.at[i, "height"])
            if (im["width"], im["height"]) != (W, H):
                n_rot += 1
                continue
            disease = cats[per_img[im["id"]][0]["category_id"]] if per_img[im["id"]] else None
            boxes[int(i)] = dict(width=W, height=H, disease=disease,
                                 boxes=[[float(v) for v in a["bbox"]] for a in per_img[im["id"]]])
        log(f"Linked {len(boxes)} boxed photos ({n_miss} not found, {n_rot} with a different orientation skipped)")
    else:
        log(f"  No box file found (looked for {ann_json} and {ann_dir}): explanation scores will be skipped")
    df.to_csv(out / "index.csv", index=False)
    write_text(out / "classes.json", json.dumps(classes, indent=1))
    write_text(out / "boxes.json", json.dumps({str(k): v for k, v in boxes.items()}))
    summary = dict(photos=len(df), exact_duplicates=n_dup, label_conflicts=n_conf,
                   groups=int(df["group"].nunique()), boxed_photos=len(boxes),
                   per_class=df["label"].value_counts().sort_index().to_dict())
    write_text(out / "dataset_summary.json", json.dumps(summary, indent=1))
    log(f"Index: {len(df)} photos, {len(classes)} classes, {summary['groups']} groups")


def reuse_index(src, out):
    """Copy the Paper-1 index (same photos, same folds, same boxes) and link its image cache."""
    src = Path(src).expanduser()
    need = ["index.csv", "classes.json", "boxes.json"]
    if not all((src / n).exists() for n in need):
        return False
    for n in need + ["dataset_summary.json"]:
        if (src / n).exists() and src.resolve() != out.resolve():
            shutil.copyfile(src / n, out / n)
    import pandas as pd
    n_rows = len(pd.read_csv(out / "index.csv"))
    cdir = src / "cache"
    if cdir.exists():
        (out / "cache").mkdir(exist_ok=True)
        for c in cdir.glob("img_*.npy"):
            dst = out / "cache" / c.name
            try:
                if np.load(c, mmap_mode="r").shape[0] == n_rows and not dst.exists() and c.resolve() != dst.resolve():
                    os.symlink(c.resolve(), dst)
            except Exception:
                pass
    return True


# ============================================================================= stage 2: image cache
def _load_square(args_):
    path, size = args_
    from PIL import Image, ImageOps
    import cv2
    im = Image.open(path)
    im.draft("RGB", (size, size))
    im = ImageOps.exif_transpose(im).convert("RGB")
    return cv2.resize(np.asarray(im), (size, size), interpolation=cv2.INTER_AREA)


def cache_size(input_size):
    return int(round(input_size * 1.15))


def cache_path(out, input_size):
    return Path(out) / "cache" / f"img_{cache_size(input_size)}.npy"


def build_cache(out, df, input_size):
    p = cache_path(out, input_size)
    if p.exists():
        try:
            if np.load(p, mmap_mode="r").shape[0] == len(df):
                return p
        except Exception:
            pass
        p.unlink()
    S = cache_size(input_size)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + "_tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(df), S, S, 3))
    log(f"Caching {len(df)} photos at {S}x{S} ...")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 2)) as ex:
        for i, arr in enumerate(ex.map(_load_square, [(q, S) for q in df["path"]], chunksize=4)):
            mm[i] = arr
    mm.flush()
    del mm
    _fsync_replace(tmp, p)
    return p


# ============================================================================= data
class PhotoSet:
    def __init__(self, cache_file, idx, labels, size, train):
        self.cache_file, self.idx, self.labels = cache_file, np.asarray(idx), np.asarray(labels)
        self.size, self.train, self.mm = size, train, None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        import cv2
        import torch
        if self.mm is None:
            self.mm = np.load(self.cache_file, mmap_mode="r")
        img = np.array(self.mm[self.idx[k]])
        img = augment(img, self.size) if self.train else \
            cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(np.ascontiguousarray(img)), int(self.labels[k])


def augment(img, size):
    """Same augmentation as Paper 1."""
    import cv2
    r = np.random
    if r.rand() < 0.5:
        img = img[:, ::-1]
    if r.rand() < 0.3:
        img = img[::-1]
    S = img.shape[0]
    if r.rand() < 0.7:
        M = cv2.getRotationMatrix2D((S / 2, S / 2), r.uniform(-25, 25), 1.0)
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (S, S), borderMode=cv2.BORDER_REFLECT_101)
    if r.rand() < 0.5:
        for _ in range(10):
            area = r.uniform(0.6, 1.0) * S * S
            ratio = math.exp(r.uniform(math.log(3 / 4), math.log(4 / 3)))
            w, h = int(round(math.sqrt(area * ratio))), int(round(math.sqrt(area / ratio)))
            if w <= S and h <= S:
                x0, y0 = r.randint(0, S - w + 1), r.randint(0, S - h + 1)
                img = img[y0:y0 + h, x0:x0 + w]
                break
    img = cv2.resize(np.ascontiguousarray(img), (size, size), interpolation=cv2.INTER_AREA)
    f = img.astype(np.float32)
    if r.rand() < 0.6:
        f = f * r.uniform(0.75, 1.25)
        m = f.mean()
        f = (f - m) * r.uniform(0.75, 1.25) + m
    if r.rand() < 0.4:
        g = f.mean(2, keepdims=True)
        f = g + (f - g) * r.uniform(0.75, 1.25)
    if r.rand() < 0.3:
        f = cv2.GaussianBlur(f, (5, 5), r.uniform(0.1, 1.5))
    if r.rand() < 0.3:
        f = f + r.normal(0, 0.03 * 255, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def worker_init(wid):
    import torch
    s = torch.initial_seed() % 2 ** 32
    np.random.seed((s + wid) % 2 ** 32)
    random.seed(s + wid)


def box_mask(b, res=MAP_RES):
    m = np.zeros((res, res), np.float32)
    sx, sy = res / b["width"], res / b["height"]
    for x, y, w, h in b["boxes"]:
        x0, y0 = int(math.floor(x * sx)), int(math.floor(y * sy))
        x1, y1 = max(x0 + 1, int(math.ceil((x + w) * sx))), max(y0 + 1, int(math.ceil((y + h) * sy)))
        m[max(0, y0):min(res, y1), max(0, x0):min(res, x1)] = 1
    return m


def lesion_share(heat, mask):
    """Share of positive occlusion evidence inside the boxes (Paper 1 'relevance mass')."""
    h = np.clip(heat.astype(np.float64), 0, None)
    if mask.sum() <= 0:
        return np.nan
    if h.sum() <= 0:
        return 0.0
    return float((h * mask).sum() / h.sum())


def map_rho(a, b):
    from scipy import stats
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    r = stats.spearmanr(a, b).correlation
    return float(r) if np.isfinite(r) else 0.0


def upsample(m, res=MAP_RES):
    import cv2
    return cv2.resize(m.astype(np.float32), (res, res), interpolation=cv2.INTER_LINEAR)


# ============================================================================= models
_CLS = {}


def prompt_classes():
    """L2P and CODA-Prompt on a frozen timm ViT (defined lazily so the INT8 worker does not import torch)."""
    if _CLS:
        return _CLS
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def prefix_attn(attn, x, pk, pv):
        B, N, C = x.shape
        H = attn.num_heads
        hd = C // H
        qkv = attn.qkv(x).reshape(B, N, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attn.q_norm(q), attn.k_norm(k)
        pk = pk.reshape(B, -1, H, hd).permute(0, 2, 1, 3)
        pv = pv.reshape(B, -1, H, hd).permute(0, 2, 1, 3)
        k = torch.cat([pk, k], 2)
        v = torch.cat([pv, v], 2)
        o = F.scaled_dot_product_attention(q, k, v)
        o = o.transpose(1, 2).reshape(B, N, C)
        return attn.proj_drop(attn.proj(o))

    class PromptViT(nn.Module):
        def __init__(self, vit, n_classes, kind, n_tasks, cfg):
            super().__init__()
            self.vit, self.kind, self.n_tasks, self.cur_task = vit, kind, n_tasks, 0
            for p in self.vit.parameters():
                p.requires_grad_(False)
            D = vit.embed_dim
            self.head = nn.Linear(D, n_classes)
            self.extra_loss = None
            self.last_idx = None
            if kind == "l2p":
                self.topn = min(cfg["l2p_topn"], cfg["l2p_pool"])
                self.prompt = nn.Parameter(torch.empty(cfg["l2p_pool"], cfg["l2p_len"], D).uniform_(-1, 1))
                self.key = nn.Parameter(torch.empty(cfg["l2p_pool"], D).uniform_(-1, 1))
            else:
                depth = len(vit.blocks)
                self.layers = [l for l in range(cfg["coda_layers"]) if l < depth]
                self.per_task = max(1, cfg["coda_pool"] // n_tasks)
                M, L = self.per_task * n_tasks, cfg["coda_len"] + cfg["coda_len"] % 2
                self.P = nn.ParameterList([nn.Parameter(torch.zeros(M, L, D)) for _ in self.layers])
                self.K = nn.ParameterList([nn.Parameter(torch.zeros(M, D)) for _ in self.layers])
                self.A = nn.ParameterList([nn.Parameter(torch.zeros(M, D)) for _ in self.layers])

        def train(self, mode=True):
            super().train(mode)
            self.vit.eval()                 # frozen backbone: always in eval mode
            return self

        @staticmethod
        def _ortho(W, s, e):
            with torch.no_grad():
                flat = W.data.view(W.shape[0], -1)
                d = flat.shape[1]
                new = torch.randn(e - s, d)
                if e <= d:
                    if s > 0:
                        Q, _ = torch.linalg.qr(flat[:s].detach().cpu().float().T)
                        new = new - (new @ Q) @ Q.T
                    q, _ = torch.linalg.qr(new.T)
                    new = q.T
                else:
                    new = F.normalize(new, dim=1)
                flat[s:e] = new.to(flat.device, flat.dtype)

        def begin_task(self, t):
            """CODA: components of task t are initialised orthogonal to the earlier ones (Gram-Schmidt)."""
            self.cur_task = int(t)
            if self.kind == "coda":
                s, e = t * self.per_task, (t + 1) * self.per_task
                for plist in (self.P, self.K, self.A):
                    for W in plist:
                        self._ortho(W, s, e)

        def query(self, x):
            with torch.no_grad():
                return self.vit.forward_features(x)[:, 0]

        def forward(self, x):
            v = self.vit
            q = self.query(x)
            t = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
            B = x.shape[0]
            if self.kind == "l2p":
                sim = F.normalize(q, dim=1) @ F.normalize(self.key, dim=1).T
                top = torch.topk(sim, self.topn, dim=1)
                self.last_idx = top.indices
                P = self.prompt[top.indices]
                P = P.reshape(B, -1, P.shape[-1])
                npre = v.num_prefix_tokens
                t = torch.cat([t[:, :npre], P, t[:, npre:]], 1)
                t = v.norm(v.blocks(t))
                feat = t[:, npre:npre + P.shape[1]].mean(1)
                self.extra_loss = (1 - top.values).sum(1).mean() if self.training else None
            else:
                s0, s1 = self.cur_task * self.per_task, (self.cur_task + 1) * self.per_task
                for li, blk in enumerate(v.blocks):
                    if li in self.layers:
                        k = self.layers.index(li)
                        P, K, A = self.P[k][:s1], self.K[k][:s1], self.A[k][:s1]
                        if self.training and s0 > 0:      # earlier tasks' components are frozen
                            P = torch.cat([P[:s0].detach(), P[s0:]])
                            K = torch.cat([K[:s0].detach(), K[s0:]])
                            A = torch.cat([A[:s0].detach(), A[s0:]])
                        a = q.unsqueeze(1) * A.unsqueeze(0)
                        alpha = (F.normalize(a, dim=2) * F.normalize(K, dim=1).unsqueeze(0)).sum(2)
                        Lp, D = P.shape[1], P.shape[2]
                        pr = (alpha @ P.reshape(P.shape[0], Lp * D)).reshape(B, Lp, D)
                        h = Lp // 2
                        t = t + blk.drop_path1(blk.ls1(prefix_attn(blk.attn, blk.norm1(t), pr[:, :h], pr[:, h:])))
                        t = t + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(t))))
                    else:
                        t = blk(t)
                feat = v.norm(t)[:, 0]
                self.extra_loss = None
            return self.head(feat)

    _CLS["PromptViT"] = PromptViT
    return _CLS


def get_head(model):
    if hasattr(model, "kind") and hasattr(model, "vit"):
        return model.head
    return model.get_classifier()


def build_model(spec, method, n_classes, pretrained, cfg, n_tasks=3):
    import timm
    import torch
    torch.manual_seed(12345)        # backbone construction is the same in every run (frozen ViT in tests)
    if method in PROMPT:
        vit = timm.create_model(spec["timm"], pretrained=pretrained, num_classes=0, **spec.get("kwargs", {}))
        dcfg = timm.data.resolve_data_config({}, model=vit)
        model = prompt_classes()["PromptViT"](vit, n_classes, method, n_tasks, cfg)
    else:
        model = timm.create_model(spec["timm"], pretrained=pretrained, num_classes=n_classes, **spec.get("kwargs", {}))
        dcfg = timm.data.resolve_data_config({}, model=model)
    return model, (tuple(dcfg["mean"]), tuple(dcfg["std"]))


def trainable_state(model):
    """Prompt models: only prompts, keys and head are saved (the ViT is frozen and reloaded)."""
    sd = model.state_dict()
    if hasattr(model, "vit") and hasattr(model, "kind"):
        sd = {k: v for k, v in sd.items() if not k.startswith("vit.")}
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def load_state(model, sd):
    res = model.load_state_dict(sd, strict=False)
    bad = [k for k in res.missing_keys if not k.startswith("vit.")] + list(res.unexpected_keys)
    if bad:
        raise RuntimeError(f"checkpoint does not match the model: {bad[:5]}")


# ============================================================================= unit context
def run_seed(f, o, s):
    return SEED + 1000 * s + 7 * f + (500 if o < 0 else 101 * o)


def unit_name(u):
    k = u[0]
    if k == "base":
        _, f, bb, o, s = u
        return f"base_f{f}_{bb}_o{o}_s{s}"
    if k == "method":
        _, f, bb, m, o, s = u
        return f"{m}_f{f}_{bb}_o{o}_s{s}"
    if k == "joint":
        _, f, bb, s = u
        return f"joint_f{f}_{bb}_s{s}"
    if k == "tune":
        _, f, bb = u
        return f"tune_ewc_f{f}_{bb}"
    if k == "int8":
        _, f, bb, m, o, s = u
        return f"int8_{m}_f{f}_{bb}_o{o}_s{s}"
    raise ValueError(u)


def run_dir(out, f, bb, m, o, s):
    base = Path(out) / "runs" / f"f{f}" / bb
    if m == "joint":
        return base / "joint" / f"s{s}"
    if m == "base":
        return base / "base" / f"o{o}_s{s}"
    return base / m / f"o{o}_s{s}"


def step_dir(out, f, bb, m, o, s, k):
    """Where the predictions/maps of step k of a run live (step 1 of finetune/replay/ewc/lwf is the shared base)."""
    if m in SHARED and k == 1:
        return run_dir(out, f, bb, "base", o, s)
    return run_dir(out, f, bb, m, o, s)


class Ctx:
    def __init__(self, args, out, bb, fold):
        import pandas as pd
        import torch
        from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
        self.args, self.out, self.bb, self.fold = args, Path(out), bb, fold
        self.df = pd.read_csv(self.out / "index.csv")
        self.classes = json.loads((self.out / "classes.json").read_text())
        self.boxes = json.loads((self.out / "boxes.json").read_text())
        self.y = self.df["y"].to_numpy()
        self.nC = len(self.classes)
        self.cls_of_crop = {c: [i for i, n in enumerate(self.classes) if n.split("/")[0] == c]
                            for c in CROPS.values()}
        self.spec = (TEST_BACKBONES if args.test_models else BACKBONES)[bb]
        self.size = self.spec["size"]
        self.cache_file = cache_path(self.out, self.size)
        self.dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        self.amp = torch.bfloat16 if self.dev.type == "cuda" and torch.cuda.is_bf16_supported() else None
        df = self.df
        te = df.index[df["fold"] == fold].to_numpy()
        tr_all = df.index[df["fold"] != fold].to_numpy()
        sub = df.loc[tr_all]
        try:                          # same inner split as Paper 1
            inner = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED + fold)
            a, b = next(inner.split(sub, sub["y"], sub["group"]))
        except ValueError:
            a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED + fold).split(sub, groups=sub["group"]))
        tr, va = tr_all[a], tr_all[b]
        if args.preflight:            # tiny subset, every code path
            rs = np.random.RandomState(0)
            pick = lambda ix, n: np.sort(rs.choice(ix, min(n, len(ix)), replace=False))
            boxed = set(int(k) for k in self.boxes)
            tr2, va2, te2 = [], [], []
            for c in CROPS.values():
                m = (df["crop"] == c).to_numpy()
                tr2.append(pick(tr[m[tr]], args.pf_train))
                va2.append(pick(va[m[va]], args.pf_test))
                tc = te[m[te]]
                tb = [i for i in tc if int(i) in boxed][:args.pf_boxed]
                te2.append(np.union1d(pick(tc, args.pf_test), np.array(tb, dtype=int)))
            tr, va, te = np.concatenate(tr2), np.concatenate(va2), np.concatenate(te2)
        self.tr, self.va, self.te = tr, va, te
        crop = df["crop"].to_numpy()
        self.tr_c = {c: tr[crop[tr] == c] for c in CROPS.values()}
        self.te_c = {c: te[crop[te] == c] for c in CROPS.values()}
        self.boxed_te_c = {c: [int(i) for i in self.te_c[c] if str(int(i)) in self.boxes] for c in CROPS.values()}
        self.mean = self.std = None

    def cfg(self):
        a = self.args
        return dict(l2p_pool=a.l2p_pool, l2p_len=a.l2p_len, l2p_topn=a.l2p_topn,
                    coda_pool=a.coda_pool, coda_len=a.coda_len, coda_layers=a.coda_layers)

    def fresh(self, method, seed, pretrained=None):
        """New model: pretrained backbone, head initialised with the run's seed."""
        import torch
        pre = (not self.args.no_pretrained) if pretrained is None else pretrained
        model, (mean, std) = build_model(self.spec, method, self.nC, pre, self.cfg())
        torch.manual_seed(seed)
        h = get_head(model)
        torch.nn.init.trunc_normal_(h.weight, std=0.02)
        torch.nn.init.zeros_(h.bias)
        self.mean, self.std = mean, std
        return model.to(self.dev)


def set_seed(s):
    import torch
    torch.manual_seed(s)
    np.random.seed(s % 2 ** 32)
    random.seed(s)


# ============================================================================= training / evaluation
class Trainer:
    def __init__(self, C, model):
        import torch
        self.C, self.model = C, model
        self.mean_t = torch.tensor(C.mean, device=C.dev).view(1, 3, 1, 1) * 255
        self.std_t = torch.tensor(C.std, device=C.dev).view(1, 3, 1, 1) * 255
        self.nw = C.args.workers

    def prep(self, xb):
        return (xb.to(self.C.dev, non_blocking=True).permute(0, 3, 1, 2).float() - self.mean_t) / self.std_t

    def loader(self, idx, train, bs):
        import torch
        C = self.C
        ds = PhotoSet(C.cache_file, idx, C.y[idx], C.size, train)
        kw = dict(num_workers=self.nw, pin_memory=C.dev.type == "cuda", worker_init_fn=worker_init)
        if train:
            cnt = Counter(C.y[idx].tolist())
            w = np.array([1.0 / cnt[c] for c in C.y[idx]])
            smp = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(idx), True)
            return torch.utils.data.DataLoader(ds, batch_size=bs, sampler=smp, drop_last=len(idx) > bs,
                                               persistent_workers=self.nw > 0, **kw)
        return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, **kw)

    def predict(self, idx):
        import torch
        self.model.eval()
        outs = []
        with torch.no_grad():
            for xb, _ in self.loader(idx, False, max(8, self.C.spec["micro"] * 2)):
                outs.append(self.model(self.prep(xb)).float().cpu())
        return torch.cat(outs).numpy() if outs else np.zeros((0, self.C.nC), np.float32)

    def fit(self, idx, epochs, groups, loss_fn, tag):
        """groups: list of (params, lr, weight_decay). Returns training stats. Retries with smaller
        micro-batches (gradient accumulation) if the GPU runs out of memory."""
        import torch
        C = self.C
        start = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        micro = min(C.spec["micro"], C.args.batch)
        while True:
            try:
                return self._fit(idx, epochs, groups, loss_fn, tag, micro)
            except torch.cuda.OutOfMemoryError:
                if micro <= 1:
                    raise
            gc.collect()
            torch.cuda.empty_cache()
            micro //= 2
            log(f"  [{tag}] GPU out of memory: restarting this step with micro-batch {micro}")
            self.model.load_state_dict(start)

    def _fit(self, idx, epochs, groups, loss_fn, tag, micro):
        import torch
        C = self.C
        t0 = time.time()
        eff = C.args.batch
        accum = max(1, eff // micro)
        opt = torch.optim.AdamW([{"params": p, "lr": lr, "weight_decay": wd} for p, lr, wd in groups if p])
        steps_ep = max(1, len(idx) // eff)
        total = steps_ep * epochs
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / steps_ep if s < steps_ep
            else 0.5 * (1 + math.cos(math.pi * (s - steps_ep) / max(1, total - steps_ep))))
        params = [p for g in groups for p in g[0]]
        dl = self.loader(idx, True, micro)
        hist = []
        for ep in range(epochs):
            self.model.train()
            opt.zero_grad(set_to_none=True)
            run, k = 0.0, 0
            for xb, yb in dl:
                x = self.prep(xb)
                yb = yb.to(C.dev)
                with torch.autocast(C.dev.type, dtype=C.amp, enabled=C.amp is not None):
                    logits = self.model(x).float()
                loss = loss_fn(logits, yb, x) / accum
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"loss is {loss.item()} (step {k})")
                loss.backward()
                k += 1
                run += loss.item() * accum
                if k % accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 5.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
            if k % accum:
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            hist.append(round(run / max(1, k), 4))
        del dl
        gc.collect()
        log(f"  [{tag}] {epochs} epochs on {len(idx)} photos, loss {hist[0]:.3f} -> {hist[-1]:.3f} "
            f"({(time.time() - t0) / 60:.1f} min)")
        return dict(loss_history=hist, seconds=time.time() - t0, n_train=int(len(idx)), micro_batch=micro)

    # ------------------------------------------------------------------ occlusion (as in Paper 1)
    def norm_np(self, a):
        return ((a.transpose(2, 0, 1).astype(np.float32) - np.array(self.C.mean).reshape(3, 1, 1) * 255)
                / (np.array(self.C.std).reshape(3, 1, 1) * 255)).astype(np.float32)

    def occlusion_maps(self, run, idx, seen):
        import cv2
        C = self.C
        G = C.args.occ_grid
        seen = np.asarray(seen)
        pos = {c: k for k, c in enumerate(seen)}
        ds = PhotoSet(C.cache_file, idx, C.y[idx], C.size, False)
        maps = []
        for n in range(len(ds)):
            img, target = ds[n][0].numpy(), ds[n][1]
            S = img.shape[0]
            x = self.norm_np(img)
            fill = self.norm_np(cv2.GaussianBlur(img, (0, 0), S / G))
            cells = np.linspace(0, S, G + 1).round().astype(int)
            wins = [(cells[i], cells[min(i + 2, G)], cells[j], cells[min(j + 2, G)], i, j)
                    for i in range(G - 1) for j in range(G - 1)]
            batch = [x]
            for y0, y1, x0, x1, _, _ in wins:
                z = x.copy()
                z[:, y0:y1, x0:x1] = fill[:, y0:y1, x0:x1]
                batch.append(z)
            arr = np.stack(batch).astype(np.float32)
            probs = []
            for s in range(0, len(arr), C.args.occ_batch):
                probs.append(softmax(run(arr[s:s + C.args.occ_batch])[:, seen])[:, pos[target]])
            p = np.concatenate(probs)
            heat, cnt = np.zeros((G, G)), np.zeros((G, G))
            for (_, _, _, _, i, j), pv in zip(wins, p[1:]):
                heat[i:i + 2, j:j + 2] += p[0] - pv
                cnt[i:i + 2, j:j + 2] += 1
            maps.append(upsample(heat / np.maximum(cnt, 1)).astype(np.float16))
        return np.stack(maps) if maps else np.zeros((0, MAP_RES, MAP_RES), np.float16)

    def torch_run(self):
        import torch

        def run(a):
            with torch.no_grad():
                return self.model(torch.from_numpy(a).to(self.C.dev)).float().cpu().numpy()
        return run


def ce_on(logits, yb, cls_idx, smoothing, lut):
    import torch.nn.functional as F
    return F.cross_entropy(logits[:, cls_idx], lut[yb], label_smoothing=smoothing)


def make_lut(C, cls_list):
    import torch
    lut = torch.full((C.nC,), -100, dtype=torch.long)
    for k, c in enumerate(cls_list):
        lut[c] = k
    return lut.to(C.dev)


def eval_and_save(T, d, k, seen, do_occ=True, val_only=False):
    """Predictions (all test + inner-val photos, raw 22 logits) and occlusion maps of the boxed test photos
    of all crops seen so far."""
    C = T.C
    pf = d / f"step{k}_pred.npz"
    if load_npz(pf) is None:
        if val_only:
            save_npz(pf, te=np.zeros(0, int), va=C.va, logits_te=np.zeros((0, C.nC), np.float32),
                     logits_va=T.predict(C.va))
        else:
            save_npz(pf, te=C.te, va=C.va, logits_te=T.predict(C.te), logits_va=T.predict(C.va))
    of = d / f"step{k}_occ.npz"
    if do_occ and not C.args.skip_occlusion and load_npz(of) is None:
        crops_seen = sorted({C.classes[c].split("/")[0] for c in seen})
        idx = [i for c in crops_seen for i in C.boxed_te_c[c]]
        t0 = time.time()
        maps = T.occlusion_maps(T.torch_run(), idx, seen)
        save_npz(of, idx=np.array(idx, dtype=int), maps=maps)
        log(f"  occlusion maps for {len(idx)} boxed photos ({(time.time() - t0) / 60:.1f} min)")


def seen_classes(C, order, k):
    return sorted(c for crop in ORDERS[order][:k] for c in C.cls_of_crop[crop])


def mem_of(m, args):
    """replay5 / replay10: 5 / 10 stored photos per class; replay: --mem-per-class."""
    return int(m[6:]) if m.startswith("replay") and m[6:].isdigit() else args.mem_per_class


def replay_buffer(C, order, k, seed, mem=None):
    """Fixed memory: `mem` random training photos of every class of the earlier crops."""
    mem = C.args.mem_per_class if mem is None else mem
    buf = []
    for j, crop in enumerate(ORDERS[order][:k - 1]):
        for c in C.cls_of_crop[crop]:
            pool = C.tr_c[crop][C.y[C.tr_c[crop]] == c]
            rs = np.random.RandomState((seed * 31 + c * 7 + j) % 2 ** 31)
            if len(pool):
                buf.extend(rs.choice(pool, min(mem, len(pool)), replace=False).tolist())
    return np.array(sorted(buf), dtype=int)


# ----------------------------------------------------------------------------- EWC
def fisher_diag(T, idx, seen, n, seed):
    """Empirical Fisher: mean squared per-photo gradient of the log-likelihood of the true class."""
    import torch
    import torch.nn.functional as F
    C, model = T.C, T.model
    rs = np.random.RandomState(seed)
    sel = rs.choice(idx, min(n, len(idx)), replace=False)
    names = [n_ for n_, p in model.named_parameters() if p.requires_grad]
    fis = {n_: torch.zeros_like(p) for n_, p in model.named_parameters() if p.requires_grad}
    lut = make_lut(C, seen)
    model.eval()
    ds = PhotoSet(C.cache_file, sel, C.y[sel], C.size, False)
    for k in range(len(ds)):
        xb, yb = ds[k]
        model.zero_grad(set_to_none=True)
        with torch.autocast(C.dev.type, dtype=C.amp, enabled=C.amp is not None):
            logits = model(T.prep(xb[None])).float()
        loss = F.cross_entropy(logits[:, seen], lut[torch.tensor([yb], device=C.dev)])
        loss.backward()
        for n_, p in model.named_parameters():
            if p.grad is not None and n_ in fis:
                fis[n_] += p.grad.detach().float() ** 2
    model.zero_grad(set_to_none=True)
    for n_ in names:
        fis[n_] /= max(1, len(ds))
    return fis


# ============================================================================= units
def unit_base(args, out, f, bb, o, s):
    """Step 1 (first crop) with plain fine-tuning: the shared start of finetune / replay / ewc / lwf."""
    C = Ctx(args, out, bb, f)
    d = run_dir(out, f, bb, "base", o, s)
    d.mkdir(parents=True, exist_ok=True)
    seed = run_seed(f, o, s)
    model = C.fresh("finetune", seed)
    T = Trainer(C, model)
    seen = seen_classes(C, o, 1)
    ck = d / "step1.pt"
    if not (d / "step1.json").exists() or load_torch(ck) is None:
        set_seed(seed + 17)
        lut = make_lut(C, seen)
        idx = C.tr_c[ORDERS[o][0]]
        st = T.fit(idx, args.epochs, ft_groups(model, C.spec["lr"]),
                   lambda lg, yb, x: ce_on(lg, yb, seen, 0.1, lut), f"{bb} base o{o} s{s} step 1")
        save_torch(trainable_state(model), ck)
        write_text(d / "step1.json", json.dumps(dict(st, crop=ORDERS[o][0]), indent=1))
    else:
        load_state(model, load_torch(ck, C.dev))
    eval_and_save(T, d, 1, seen)


def ft_groups(model, lr):
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 or n_.endswith(".bias") else decay).append(p)
    return [(decay, lr, 0.05), (no_decay, lr, 0.0)]


def prompt_groups(model, lr):
    return [([p for p in model.parameters() if p.requires_grad], lr, 0.0)]


def ewc_lambda(out, bb, args):
    if args.ewc_lambda is not None:
        return args.ewc_lambda
    p = Path(out) / "ewc_lambda.json"
    if p.exists():
        d = json.loads(p.read_text())
        if bb in d:
            return float(d[bb])
    return 10.0


def unit_method(args, out, f, bb, m, o, s, lam=None, val_only=False, d=None):
    """One continual-learning run (one method, backbone, order, seed): steps 1..3 (or 2..3 for methods that
    start from the shared base model). Each step is saved; a restart continues after the last saved step."""
    import torch
    import torch.nn.functional as F
    C = Ctx(args, out, bb, f)
    d = d or run_dir(out, f, bb, m, o, s)
    d.mkdir(parents=True, exist_ok=True)
    seed = run_seed(f, o, s)
    model = C.fresh(m, seed)
    T = Trainer(C, model)
    crops = ORDERS[o]
    first = 2 if m in SHARED else 1
    lam = ewc_lambda(out, bb, args) if lam is None else lam

    def ck(k):
        return (step_dir(out, f, bb, m, o, s, k) / f"step{k}.pt") if k == 1 and m in SHARED else d / f"step{k}.pt"

    # resume: last step whose checkpoint and record are intact
    last = first - 1
    for k in range(3, first - 1, -1):
        if (d / f"step{k}.json").exists() and load_torch(ck(k)) is not None:
            last = k
            break
    if m in SHARED and last < first:
        if load_torch(ck(1)) is None:
            raise RuntimeError(f"base model missing: {ck(1)} (delete state/base_* flag of this run to retrain it)")
        last = 1
    if last >= 1:
        if m in PROMPT:
            model.begin_task(last - 1)
        load_state(model, load_torch(ck(last), C.dev))
    if last >= 3:                                 # all steps trained: make sure outputs exist
        if m in PROMPT:
            model.cur_task = 2
        eval_and_save(T, d, 3, seen_classes(C, o, 3), do_occ=not val_only, val_only=val_only)
        return

    # EWC state for the next step: Fisher sum and anchor after the last finished step
    ewc = None
    if m == "ewc":
        ewc = load_torch(d / f"ewc_step{last}.pt", C.dev)
        if ewc is None:
            ewc = build_ewc_state(T, C, args, f, bb, o, s, last, d)
    for k in range(last + 1, 4):
        seen = seen_classes(C, o, k)
        cur = C.cls_of_crop[crops[k - 1]]
        old = seen_classes(C, o, k - 1)
        idx = C.tr_c[crops[k - 1]]
        set_seed(seed + 17 * k)
        tag = f"{bb} {m} o{o} s{s} step {k}" + (f" lambda={lam:g}" if m == "ewc" else "")
        if m in PROMPT:
            model.begin_task(k - 1)
            lut = make_lut(C, cur)
            coef = args.l2p_pull if m == "l2p" else 0.0

            def loss_fn(lg, yb, x):
                loss = ce_on(lg, yb, cur, 0.0, lut)       # logits of earlier crops masked (L2P / CODA)
                if model.extra_loss is not None and coef:
                    loss = loss + coef * model.extra_loss
                return loss
            st = T.fit(idx, args.prompt_epochs, prompt_groups(model, args.prompt_lr), loss_fn, tag)
        else:
            lut = make_lut(C, seen)
            groups = ft_groups(model, C.spec["lr"])
            if m == "finetune":
                fn = lambda lg, yb, x: ce_on(lg, yb, seen, 0.1, lut)
            elif m.startswith("replay"):
                buf = replay_buffer(C, o, k, seed, mem_of(m, args))
                idx = np.concatenate([idx, buf])
                fn = lambda lg, yb, x: ce_on(lg, yb, seen, 0.1, lut)
            elif m == "lwf":
                teacher = copy.deepcopy(model).eval()
                for p in teacher.parameters():
                    p.requires_grad_(False)
                Tk = args.lwf_T

                def fn(lg, yb, x, teacher=teacher):
                    with torch.no_grad(), torch.autocast(C.dev.type, dtype=C.amp, enabled=C.amp is not None):
                        tl = teacher(x).float()[:, old]
                    kd = F.kl_div(F.log_softmax(lg[:, old] / Tk, 1), F.softmax(tl / Tk, 1),
                                  reduction="batchmean") * Tk * Tk
                    return ce_on(lg, yb, seen, 0.1, lut) + args.lwf_alpha * kd
            elif m == "ewc":
                plist = [(p, ewc["anchor"][n_], ewc["fisher"][n_]) for n_, p in model.named_parameters()
                         if n_ in ewc["fisher"]]
                scale = lam / max(float(ewc["c"]), 1e-30)

                def fn(lg, yb, x):
                    pen = sum(((p - a) ** 2 * w).sum() for p, a, w in plist)
                    return ce_on(lg, yb, seen, 0.1, lut) + scale * pen
            else:
                raise ValueError(m)
            st = T.fit(idx, args.epochs, groups, fn, tag)
            if m == "lwf":
                del teacher
        save_torch(trainable_state(model), d / f"step{k}.pt")
        if m == "ewc" and k < 3:
            ewc = update_ewc(T, C, args, ewc, o, k, seed)
            save_torch(ewc, d / f"ewc_step{k}.pt")
        write_text(d / f"step{k}.json", json.dumps(dict(st, crop=crops[k - 1], ewc_lambda=lam if m == "ewc" else None),
                                                   indent=1))
        eval_and_save(T, d, k, seen, do_occ=not val_only, val_only=val_only)
        # the previous step's checkpoint is no longer needed (step-1 base is managed by the scheduler)
        if k - 1 >= first and not args.keep_checkpoints:
            (d / f"step{k - 1}.pt").unlink(missing_ok=True)
            (d / f"ewc_step{k - 1}.pt").unlink(missing_ok=True)
        gc.collect()
        if C.dev.type == "cuda":
            torch.cuda.empty_cache()
    if not args.keep_checkpoints:                 # Fisher/anchor files are large (2 x model size)
        for q in d.glob("ewc_step*.pt"):
            q.unlink(missing_ok=True)


def build_ewc_state(T, C, args, f, bb, o, s, last, d):
    """EWC after the shared step 1: Fisher of crop 1, anchor = step-1 weights, scale c = Fisher-weighted squared
    distance moved during step 1 (makes lambda scale-free: lambda = 1 means 'moving as far as step 1 did costs 1')."""
    if last != 1:
        raise RuntimeError("EWC state missing for a later step; delete the run folder to restart it")
    seed = run_seed(f, o, s)
    init = {k: v.detach().clone() for k, v in C.fresh("finetune", seed).named_parameters()}
    model = T.model
    fis = fisher_diag(T, C.tr_c[ORDERS[o][0]], seen_classes(C, o, 1), args.fisher_n, seed)
    anchor = {n_: p.detach().clone() for n_, p in model.named_parameters() if n_ in fis}
    c = float(sum(((anchor[n_] - init[n_].to(anchor[n_].device)) ** 2 * fis[n_]).sum() for n_ in fis))
    del init
    st = dict(fisher=fis, anchor=anchor, c=c)
    save_torch(st, d / "ewc_step1.pt")
    return st


def update_ewc(T, C, args, ewc, o, k, seed):
    fis = fisher_diag(T, C.tr_c[ORDERS[o][k - 1]], seen_classes(C, o, k), args.fisher_n, seed + k)
    new = {n_: ewc["fisher"][n_] + fis[n_] for n_ in ewc["fisher"]}
    anchor = {n_: p.detach().clone() for n_, p in T.model.named_parameters() if n_ in new}
    return dict(fisher=new, anchor=anchor, c=ewc["c"])


def unit_joint(args, out, f, bb, s):
    """Upper bound: all three crops at once."""
    C = Ctx(args, out, bb, f)
    d = run_dir(out, f, bb, "joint", -1, s)
    d.mkdir(parents=True, exist_ok=True)
    seed = run_seed(f, -1, s)
    model = C.fresh("joint", seed)
    T = Trainer(C, model)
    seen = list(range(C.nC))
    ck = d / "step3.pt"
    if not (d / "step3.json").exists() or load_torch(ck) is None:
        set_seed(seed + 17)
        lut = make_lut(C, seen)
        st = T.fit(C.tr, args.epochs, ft_groups(model, C.spec["lr"]),
                   lambda lg, yb, x: ce_on(lg, yb, seen, 0.1, lut), f"{bb} joint s{s}")
        save_torch(trainable_state(model), ck)
        write_text(d / "step3.json", json.dumps(st, indent=1))
    else:
        load_state(model, load_torch(ck, C.dev))
    eval_and_save(T, d, 3, seen)


def unit_tune(args, out, f, bb):
    """EWC strength: grid on the inner-validation split (order 0, seed 0), best mean final accuracy over crops."""
    res = {}
    for lam in [float(x) for x in args.ewc_grid.split(",")]:
        d = Path(out) / "runs" / f"f{f}" / bb / "tune_ewc" / f"lam{lam:g}"
        rf = d / "result.json"
        if rf.exists():
            res[lam] = json.loads(rf.read_text())["val_acc"]
            continue
        unit_method(args, out, f, bb, "ewc", 0, 0, lam=lam, val_only=True, d=d)
        C = Ctx(args, out, bb, f)
        p = load_npz(d / "step3_pred.npz")
        accs = []
        seen = np.array(seen_classes(C, 0, 3))
        for crop in ORDERS[0]:
            mk = np.isin(p["va"], np.where(C.df["crop"].to_numpy() == crop)[0])
            if mk.any():
                lg = p["logits_va"][mk]
                accs.append(float((seen[lg[:, seen].argmax(1)] == C.y[p["va"][mk]]).mean()))
        res[lam] = float(np.mean(accs)) if accs else 0.0
        write_text(rf, json.dumps(dict(val_acc=res[lam], per_crop=accs)))
        for q in d.glob("*.pt"):
            q.unlink()
        log(f"  EWC tuning {bb}: lambda {lam:g} -> mean final inner-val accuracy {res[lam]:.3f}")
    best = max(res, key=lambda k: (res[k], -k))
    p = Path(out) / "ewc_lambda.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d[bb] = best
    d[f"{bb}_grid"] = {f"{k:g}": v for k, v in res.items()}
    write_text(p, json.dumps(d, indent=1))
    log(f"  EWC lambda for {bb}: {best:g}")


# ----------------------------------------------------------------------------- INT8
def unit_int8(args, out, f, bb, m, o, s):
    import torch
    import onnxruntime as ort
    C = Ctx(args, out, bb, f)
    d = run_dir(out, f, bb, m, o, s)
    variants = [v.strip() for v in args.int8_variants.split(",") if v.strip()]
    todo = [v for v in variants if load_npz(d / f"pred_int8_{v}.npz") is None]
    fp32 = d / "model_fp32.onnx"
    if todo or not (d / "deploy.json").exists():
        sd = load_torch(d / "step3.pt")
        if sd is None:
            raise RuntimeError(f"final checkpoint missing: {d / 'step3.pt'}")
        model = C.fresh(m, 0)
        if m in PROMPT:
            model.begin_task(2)
        load_state(model, sd)
        model = model.float().cpu().eval()
        with_idx = m == "l2p"                     # L2P: also export which prompts were picked
        if not fp32.exists():
            import torch.nn as nn

            class _WithIdx(nn.Module):
                def __init__(self, net):
                    super().__init__()
                    self.net = net

                def forward(self, x):
                    y = self.net(x)
                    return y, self.net.last_idx
            dummy = torch.randn(1, 3, C.size, C.size)
            names = ["logits", "prompt_idx"] if with_idx else ["logits"]
            kw = dict(input_names=["input"], output_names=names, opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, **{n_: {0: "batch"} for n_ in names}})
            net = _WithIdx(model) if with_idx else model
            tmp = d / "model_fp32_tmp.onnx"
            try:
                torch.onnx.export(net, dummy, str(tmp), dynamo=False, **kw)
            except TypeError:
                torch.onnx.export(net, dummy, str(tmp), **kw)
            os.replace(tmp, fp32)
        T = Trainer(C, model)
        k_chunk = 4 if m in PROMPT else 8

        def make_calib(mode):
            """'available': photos the method still has at the end (last crop; + memory for replay; all for joint).
            'all': training photos of all three crops (as if the old photos were still available for calibration)."""
            if m == "joint" or mode == "all":
                pool = C.tr
            else:
                pool = C.tr_c[ORDERS[o][2]]
                if m.startswith("replay"):
                    pool = np.concatenate([pool, replay_buffer(C, o, 3, run_seed(f, o, s), mem_of(m, args))])
            n_cal = min(args.calib, len(pool))
            if n_cal % k_chunk == 0 and n_cal > 1:
                n_cal -= 1
            rs = np.random.RandomState(SEED + f)
            cidx = rs.choice(pool, n_cal, replace=False)
            cds = PhotoSet(C.cache_file, cidx, C.y[cidx], C.size, False)
            cf = d / f"calib_{mode}.npy"
            cal = np.lib.format.open_memmap(cf, mode="w+", dtype=np.float32, shape=(n_cal, 3, C.size, C.size))
            for k in range(n_cal):
                cal[k] = T.norm_np(cds[k][0].numpy())
            cal.flush()
            del cal
            return cf, n_cal

        so = ort.SessionOptions()
        so.intra_op_num_threads = args.ort_threads

        def ort_predict(path, idx):
            """Returns (logits, prompt indices or None)."""
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            ds = PhotoSet(C.cache_file, idx, C.y[idx], C.size, False)
            outs, extra, buf = [], [], []
            for k in range(len(ds)):
                buf.append(T.norm_np(ds[k][0].numpy()))
                if len(buf) == 16 or k == len(ds) - 1:
                    r_ = sess.run(None, {"input": np.stack(buf)})
                    outs.append(r_[0])
                    if len(r_) > 1:
                        extra.append(r_[1])
                    buf = []
            lg = np.concatenate(outs) if outs else np.zeros((0, C.nC), np.float32)
            return lg, (np.concatenate(extra) if extra else None)

        def save_pred(path, lg, ix, **kw):
            if ix is not None:
                kw["prompt_idx"] = ix
            save_npz(path, te=C.te, logits_te=lg, **kw)

        if load_npz(d / "pred_onnx_fp32.npz") is None:
            save_pred(d / "pred_onnx_fp32.npz", *ort_predict(fp32, C.te))
        dep = json.loads((d / "deploy.json").read_text()) if (d / "deploy.json").exists() else {}
        dep["onnx_fp32"] = dict(mb=fp32.stat().st_size / 1e6, latency_ms_median=latency(fp32, C.size, args))
        calibs = {}
        for v in todo:
            opt = INT8_VARIANTS[v]
            mode = opt.get("calib", "available")
            if mode not in calibs:
                calibs[mode] = make_calib(mode)
            cf, n_cal = calibs[mode]
            q = d / f"model_int8_{v}.onnx"
            t0 = time.time()
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--_quantize", str(fp32), str(q),
                                str(cf), str(k_chunk), "1" if opt["per_channel"] else "0", opt["ops"]],
                               capture_output=True, text=True)
            if r.returncode != 0 or not q.exists():
                tail = "\n".join((r.stderr or "").strip().splitlines()[-6:])
                hint = " (killed: not enough RAM)" if r.returncode in (-9, 137) else ""
                dep[f"int8_{v}"] = dict(failed=True, error=f"exit {r.returncode}{hint}: {tail[-400:]}")
                log(f"  !!! INT8 ({v}) conversion failed{hint}; recorded as failed, run continues\n{tail}")
                save_npz(d / f"pred_int8_{v}.npz", te=C.te, logits_te=np.full((len(C.te), C.nC), np.nan, np.float32),
                         failed=np.array(1))
                continue
            lg, ix = ort_predict(q, C.te)
            save_pred(d / f"pred_int8_{v}.npz", lg, ix, failed=np.array(0))
            dep[f"int8_{v}"] = dict(mb=q.stat().st_size / 1e6, latency_ms_median=latency(q, C.size, args),
                                    n_calibration=int(n_cal), calibration=mode, convert_seconds=time.time() - t0)
            if not args.keep_checkpoints:
                q.unlink(missing_ok=True)
            log(f"  INT8 ({v}, calibration: {mode}) done ({(time.time() - t0) / 60:.1f} min)")
        write_text(d / "deploy.json", json.dumps(dep, indent=1))
        for cf, _ in calibs.values():
            cf.unlink(missing_ok=True)
        if not args.keep_checkpoints:
            fp32.unlink(missing_ok=True)


def latency(path, size, args):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x1 = np.random.RandomState(0).randn(1, 3, size, size).astype(np.float32)
    for _ in range(3):
        s.run(None, {"input": x1})
    ts = []
    for _ in range(args.latency_runs):
        t0 = time.perf_counter()
        s.run(None, {"input": x1})
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def quantize_worker(src, dst, calib_file, k_chunk, per_channel=False, ops="all"):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    cal = np.load(calib_file, mmap_mode="r")
    pre = Path(dst).with_name(Path(dst).stem + "_pre.onnx")
    try:
        quant_pre_process(src, str(pre), skip_symbolic_shape=True)
        model_in = str(pre)
    except Exception as e:
        print("quant_pre_process skipped:", e, file=sys.stderr)
        model_in = src

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.k = 0

        def get_next(self):
            if self.k >= len(cal):
                return None
            self.k += 1
            return {"input": np.array(cal[self.k - 1:self.k])}

    extra = {"CalibMaxIntermediateOutputs": int(k_chunk)}
    if per_channel:
        extra["QDQOpTypePerChannelSupportToAxis"] = {"MatMul": 1}
    tmp = Path(dst).with_name(Path(dst).stem + "_tmp.onnx")
    quantize_static(model_in, str(tmp), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=bool(per_channel), calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=None if ops == "all" else ops.split(","), extra_options=extra)
    os.replace(tmp, dst)
    if pre.exists():
        pre.unlink()


# ============================================================================= scheduler
def unit_process(args, out, u):
    global LOG
    LOG = Path(out) / "pipeline.log"
    try:
        k = u[0]
        if k == "base":
            unit_base(args, out, *u[1:])
        elif k == "method":
            unit_method(args, out, *u[1:])
        elif k == "joint":
            unit_joint(args, out, *u[1:])
        elif k == "tune":
            unit_tune(args, out, *u[1:])
        elif k == "int8":
            unit_int8(args, out, *u[1:])
    except Exception:
        log(f"!!! {unit_name(u)} error:\n{traceback.format_exc()}")
        sys.exit(1)


UNIT_WEIGHT = {"base": 1.0, "joint": 3.3, "tune": 4.0, "int8": 1.5}


def unit_weight(u):
    if u[0] == "method":
        return 4.5 if u[3] in PROMPT else 2.3
    return UNIT_WEIGHT[u[0]]


def plan_units(args, backbones, methods):
    units = []
    folds, seeds, orders = args._folds, args._seeds, args._orders
    int8_seeds = args._int8_seeds
    for s in seeds:
        for f in folds:
            for bb in backbones:
                if "joint" in methods:
                    units.append(("joint", f, bb, s))
                    if s in int8_seeds:
                        units.append(("int8", f, bb, "joint", -1, s))
            for o in orders:
                for bb in backbones:
                    ms = [m for m in methods if m != "joint" and (m not in PROMPT or BACKBONES[bb]["vit"])]
                    if any(m in SHARED for m in ms):
                        units.append(("base", f, bb, o, s))
                    if "ewc" in ms and f == folds[0] and o == orders[0] and s == seeds[0]:
                        units.append(("tune", f, bb))
                    for m in ms:
                        units.append(("method", f, bb, m, o, s))
                        if s in int8_seeds and int8_wanted(args, bb, m, ms):
                            units.append(("int8", f, bb, m, o, s))
    return units


def int8_wanted(args, bb, m, ms):
    """Preflight converts one plain model per backbone plus L2P and CODA (every export path), not all of them."""
    if not args.preflight:
        return True
    plain = "finetune" if "finetune" in ms else next((x for x in ms if x not in PROMPT), None)
    return m in PROMPT or m == plain


def deps(u, args):
    k = u[0]
    if k == "method":
        _, f, bb, m, o, s = u
        d = []
        if m in SHARED:
            d.append(("base", f, bb, o, s))
        if m == "ewc" and args.ewc_lambda is None:
            d.append(("tune", args._folds[0], bb))
        return d
    if k == "tune":
        return []
    if k == "int8":
        _, f, bb, m, o, s = u
        return [("joint", f, bb, s)] if m == "joint" else [("method", f, bb, m, o, s)]
    return []


def cleanup(args, out, units, done):
    """Delete checkpoints that nothing still needs (keeps the disk small)."""
    if args.keep_checkpoints:
        return
    for u in units:
        if u[0] == "base" and u in done:
            _, f, bb, o, s = u
            users = [v for v in units if (v[0] == "method" and v[1] == f and v[2] == bb and v[3] in SHARED
                                          and v[4] == o and v[5] == s) or (v[0] == "tune" and v[1] == f and v[2] == bb
                                                                           and o == args._orders[0] and s == args._seeds[0])]
            if all(v in done for v in users):
                (run_dir(out, f, bb, "base", o, s) / "step1.pt").unlink(missing_ok=True)
        if u[0] in ("method", "joint") and u in done:
            if u[0] == "joint":
                _, f, bb, s = u
                m, o = "joint", -1
            else:
                _, f, bb, m, o, s = u
            iu = ("int8", f, bb, m, o, s)
            if iu not in units or iu in done:
                (run_dir(out, f, bb, m, o, s) / "step3.pt").unlink(missing_ok=True)


def expected_files(args, out, u):
    k = u[0]
    occ = not args.skip_occlusion
    if k == "base":
        _, f, bb, o, s = u
        d = run_dir(out, f, bb, "base", o, s)
        return [d / "step1_pred.npz"] + ([d / "step1_occ.npz"] if occ else [])
    if k == "joint":
        _, f, bb, s = u
        d = run_dir(out, f, bb, "joint", -1, s)
        return [d / "step3_pred.npz"] + ([d / "step3_occ.npz"] if occ else [])
    if k == "method":
        _, f, bb, m, o, s = u
        d = run_dir(out, f, bb, m, o, s)
        ks = [2, 3] if m in SHARED else [1, 2, 3]
        return [d / f"step{j}_pred.npz" for j in ks] + ([d / f"step{j}_occ.npz" for j in ks] if occ else [])
    if k == "int8":
        _, f, bb, m, o, s = u
        d = run_dir(out, f, bb, m, o, s)
        return [d / "pred_onnx_fp32.npz"] + [d / f"pred_int8_{v.strip()}.npz"
                                             for v in args.int8_variants.split(",") if v.strip()]
    return []


def verify_done(args, out, units):
    """A unit counts as finished only if all its result files can be read (guards against damaged files)."""
    n = 0
    for u in units:
        if is_done(out, unit_name(u)):
            bad = [p for p in expected_files(args, out, u) if load_npz(p) is None]
            if bad:
                flag(out, unit_name(u)).unlink(missing_ok=True)
                n += 1
                log(f"  {unit_name(u)}: result file missing or damaged ({bad[0].name}); it will be redone")
    return n


def run_units(args, out, units):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    verify_done(args, out, units)
    done = {u for u in units if is_done(out, unit_name(u))}
    failed = []
    total_w = sum(unit_weight(u) for u in units if u not in done)
    spent_w, t_start = 0.0, time.time()
    for attempt in (1, 2):
        todo = [u for u in units if u not in done]
        if not todo:
            break
        if attempt == 2:
            log(f"Retrying {len(todo)} unit(s) that failed or were skipped")
        failed = []
        for u in todo:
            name = unit_name(u)
            if any(dp not in done for dp in deps(u, args) if dp in units):
                log(f"--- {name}: skipped (needs {[unit_name(dp) for dp in deps(u, args) if dp not in done]})")
                failed.append(name)
                continue
            if args.max_hours and (time.time() - t_start) / 3600 > args.max_hours:
                log(f"Time limit of {args.max_hours} h reached: stopping here (run the same command again to continue)")
                return [unit_name(v) for v in units if v not in done]
            log(f"--- unit {len(done) + 1}/{len(units)}: {name}")
            t0 = time.time()
            p = ctx.Process(target=unit_process, args=(args, str(out), u))
            p.start()
            try:
                p.join()
            except KeyboardInterrupt:
                p.terminate()
                raise
            if p.exitcode == 0:
                mark_done(out, name, {"minutes": (time.time() - t0) / 60})
                done.add(u)
                spent_w += unit_weight(u)
                el = time.time() - t_start
                eta = el / max(spent_w, 1e-9) * max(0.0, total_w - spent_w)
                log(f"--- {name} finished in {(time.time() - t0) / 60:.1f} min | elapsed {el / 3600:.1f} h, "
                    f"estimated remaining {eta / 3600:.1f} h")
                cleanup(args, out, units, done)
            else:
                failed.append(name)
                log(f"!!! {name} FAILED (exit code {p.exitcode}; details above)")
    if failed:
        log(f"Units that did not finish (run the same command again to retry only these): {failed}")
    return failed


# ============================================================================= report
def collect(args, out, backbones, methods):
    """Per run and step: accuracy on every seen crop; per run: final summary; per photo: occlusion records."""
    import pandas as pd
    df = pd.read_csv(out / "index.csv")
    classes = json.loads((out / "classes.json").read_text())
    boxes = json.loads((out / "boxes.json").read_text())
    y = df["y"].to_numpy()
    crop_arr = df["crop"].to_numpy()
    cls_of_crop = {c: np.array([i for i, n in enumerate(classes) if n.split("/")[0] == c]) for c in CROPS.values()}
    all_cls = np.arange(len(classes))

    def seen_of(o, k):
        if o < 0:
            return all_cls
        return np.array(sorted(c for crop in ORDERS[o][:k] for c in cls_of_crop[crop]))

    def preds(lg, seen):
        return seen[np.asarray(lg)[:, seen].argmax(1)]

    acc_rows, runs = [], []
    for f in args._folds:
        for bb in backbones:
            for m in methods:
                if m in PROMPT and not BACKBONES[bb]["vit"]:
                    continue
                for o in ([-1] if m == "joint" else args._orders):
                    for s in args._seeds:
                        steps = [3] if m == "joint" else [1, 2, 3]
                        P = {}
                        for k in steps:
                            p = load_npz(step_dir(out, f, bb, m, o, s, k) / f"step{k}_pred.npz")
                            if p is None or not len(p["te"]):
                                break
                            P[k] = p
                        if len(P) < len(steps):
                            continue
                        R = {}
                        for k, p in P.items():
                            seen = seen_of(o, k)
                            pr = preds(p["logits_te"], seen)
                            te = p["te"]
                            crops_k = list(CROPS.values()) if o < 0 else ORDERS[o][:k]
                            for crop in crops_k:
                                mk = crop_arr[te] == crop
                                if not mk.any():
                                    continue
                                yt = y[te][mk]
                                til = cls_of_crop[crop][np.asarray(p["logits_te"])[mk][:, cls_of_crop[crop]].argmax(1)]
                                R[(k, crop)] = (float((pr[mk] == yt).mean()), float((til == yt).mean()))
                                acc_rows.append(dict(fold=f, backbone=bb, method=m, order=o, seed=s, step=k, crop=crop,
                                                     learned_at=(None if o < 0 else ORDERS[o].index(crop) + 1),
                                                     acc_cil=R[(k, crop)][0], acc_til=R[(k, crop)][1], n=int(mk.sum())))
                        from sklearn.metrics import f1_score
                        pfin = P[3]
                        prf = preds(pfin["logits_te"], all_cls)
                        r = dict(fold=f, backbone=bb, method=m, order=o, seed=s,
                                 final_acc=float(np.mean([R[(3, c)][0] for c in CROPS.values() if (3, c) in R])),
                                 final_acc_til=float(np.mean([R[(3, c)][1] for c in CROPS.values() if (3, c) in R])),
                                 final_macro_f1=float(f1_score(y[pfin["te"]], prf, average="macro",
                                                               labels=sorted(set(y[pfin["te"]].tolist())),
                                                               zero_division=0)))
                        if o >= 0:
                            crops = ORDERS[o]
                            for j, tag in ((0, "cil"), (1, "til")):
                                fg, bwt, plast = [], [], []
                                for ci, c in enumerate(crops):
                                    if (ci + 1, c) in R:
                                        plast.append(R[(ci + 1, c)][j])
                                    if ci < 2 and (3, c) in R:
                                        best = max(R[(l, c)][j] for l in range(ci + 1, 3) if (l, c) in R)
                                        fg.append(best - R[(3, c)][j])
                                        bwt.append(R[(3, c)][j] - R[(ci + 1, c)][j])
                                sfx = "" if tag == "cil" else "_til"
                                r["forgetting" + sfx] = float(np.mean(fg)) if fg else np.nan
                                r["bwt" + sfx] = float(np.mean(bwt)) if bwt else np.nan
                                r["new_crop_acc" + sfx] = float(np.mean(plast)) if plast else np.nan
                                r["avg_incremental_acc" + sfx] = float(np.mean(
                                    [np.mean([R[(k, c)][j] for c in crops[:k] if (k, c) in R]) for k in (1, 2, 3)]))
                            r["first_crop"] = crops[0]
                            r["first_crop_acc_learned"] = R.get((1, crops[0]), (np.nan,))[0]
                            r["first_crop_acc_final"] = R.get((3, crops[0]), (np.nan,))[0]
                        runs.append(r)
    return df, classes, boxes, y, pd.DataFrame(acc_rows), pd.DataFrame(runs), seen_of, preds


def explanation_records(args, out, backbones, methods, df, boxes, y, seen_of, preds):
    """Drift: map of an old crop's photo right after the crop was learned vs after the last step (same run).
    Noise: maps of the same photo from two runs that differ only in the seed, at the step the crop was learned."""
    import pandas as pd
    crop_arr = df["crop"].to_numpy()
    rows = []
    mask_cache = {}

    def mask(i):
        if i not in mask_cache:
            mask_cache[i] = box_mask(boxes[str(i)])
        return mask_cache[i]

    def maps_and_correct(f, bb, m, o, s, k):
        d = step_dir(out, f, bb, m, o, s, k)
        om, p = load_npz(d / f"step{k}_occ.npz"), load_npz(d / f"step{k}_pred.npz")
        if om is None or p is None or not len(p["te"]):
            return None
        pr = dict(zip(p["te"].tolist(), preds(p["logits_te"], seen_of(o, k)).tolist()))
        return {int(i): (mp.astype(np.float32), pr.get(int(i)) == y[int(i)]) for i, mp in zip(om["idx"], om["maps"])}

    for f in args._folds:
        for bb in backbones:
            for m in methods:
                if m == "joint" or (m in PROMPT and not BACKBONES[bb]["vit"]):
                    continue
                for o in args._orders:
                    cache = {}
                    for s in args._seeds:
                        for k in (1, 2, 3):
                            cache[(s, k)] = maps_and_correct(f, bb, m, o, s, k)
                    for ci, crop in enumerate(ORDERS[o][:2]):
                        k = ci + 1
                        for s in args._seeds:
                            A, B = cache[(s, k)], cache[(s, 3)]
                            if A is None or B is None:
                                continue
                            for i, (ma, ca) in A.items():
                                if crop_arr[i] != crop or i not in B:
                                    continue
                                mb, cb = B[i]
                                mk = mask(i)
                                rows.append(dict(kind="drift", fold=f, backbone=bb, method=m, order=o, seed=s, pair="",
                                                 crop=crop, learned_at=k, idx=i, rho=map_rho(ma, mb),
                                                 share_ref=lesion_share(ma, mk), share_other=lesion_share(mb, mk),
                                                 correct_ref=bool(ca), correct_other=bool(cb), box_area=float(mk.mean())))
                        for s1, s2 in itertools.combinations(args._seeds, 2):
                            A, B = cache[(s1, k)], cache[(s2, k)]
                            if A is None or B is None:
                                continue
                            for i, (ma, ca) in A.items():
                                if crop_arr[i] != crop or i not in B:
                                    continue
                                mb, cb = B[i]
                                mk = mask(i)
                                rows.append(dict(kind="noise", fold=f, backbone=bb, method=m, order=o, seed=s1,
                                                 pair=f"{s1}-{s2}", crop=crop, learned_at=k, idx=i, rho=map_rho(ma, mb),
                                                 share_ref=lesion_share(ma, mk), share_other=lesion_share(mb, mk),
                                                 correct_ref=bool(ca), correct_other=bool(cb), box_area=float(mk.mean())))
    X = pd.DataFrame(rows)
    if len(X):
        X["d_share"] = X.share_other - X.share_ref
        X["both_correct"] = X.correct_ref & X.correct_other
    return X


def boot_ci(v, n=2000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    rs = np.random.RandomState(seed)
    b = rs.choice(v, (n, len(v)), replace=True).mean(1)
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def report(args, out, backbones, methods):
    import pandas as pd
    rdir = out / "report"
    rdir.mkdir(exist_ok=True)
    df, classes, boxes, y, A, RUN, seen_of, preds = collect(args, out, backbones, methods)
    if not len(RUN):
        log("Nothing to report yet.")
        return None
    A.to_csv(rdir / "accuracy_per_step_and_crop.csv", index=False)
    RUN.to_csv(rdir / "runs_summary.csv", index=False)

    def ms_(v, d=3):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        if not len(v):
            return "–"
        return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"

    def fmt(v, d=3):
        return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"

    def fp(v):
        return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.2g}"

    # ---- main table + paired tests vs fine-tuning
    cols = ["final_acc", "forgetting", "bwt", "new_crop_acc", "avg_incremental_acc", "final_acc_til",
            "forgetting_til", "final_macro_f1"]
    srows, tests = [], []
    for bb in backbones:
        for m in methods:
            t = RUN[(RUN.backbone == bb) & (RUN.method == m)]
            if not len(t):
                continue
            r = dict(backbone=bb, method=m, runs=len(t))
            for c in cols:
                if c in t:
                    r[c + "_mean"] = t[c].mean()
                    r[c + "_sd"] = t[c].std(ddof=1) if len(t) > 1 else np.nan
            srows.append(r)
            if m not in ("finetune", "joint"):
                ref = RUN[(RUN.backbone == bb) & (RUN.method == "finetune")].set_index(["fold", "order", "seed"])
                me = t.set_index(["fold", "order", "seed"])
                common = me.index.intersection(ref.index)
                for c in ("final_acc", "forgetting"):
                    dd = (me.loc[common, c] - ref.loc[common, c]).to_numpy()
                    tests.append(dict(backbone=bb, method=m, metric=c, n=len(common),
                                      mean_diff_vs_finetune=float(np.mean(dd)) if len(dd) else np.nan,
                                      p=wilcoxon_p(dd)))
    S = pd.DataFrame(srows)
    S.to_csv(rdir / "methods_summary.csv", index=False)
    TS = pd.DataFrame(tests)
    if len(TS):
        TS["p_holm"] = np.nan
        for bb in TS.backbone.unique():
            mk = TS.backbone == bb
            TS.loc[mk, "p_holm"] = holm(TS.loc[mk, "p"].to_numpy())
    TS.to_csv(rdir / "tests_vs_finetune.csv", index=False)

    # ---- explanations
    X = explanation_records(args, out, backbones, methods, df, boxes, y, seen_of, preds)
    E = pd.DataFrame()
    if len(X):
        X.to_csv(rdir / "explanation_per_photo.csv", index=False)
        erows = []
        for bb in backbones:
            for m in methods:
                dr = X[(X.kind == "drift") & (X.backbone == bb) & (X.method == m)]
                nz = X[(X.kind == "noise") & (X.backbone == bb) & (X.method == m)]
                if not len(dr):
                    continue
                key = ["fold", "idx"]
                dbc, nbc = dr[dr.both_correct], nz[nz.both_correct]
                dph = dbc.groupby(key).agg(rho=("rho", "mean"), d=("d_share", "mean"),
                                           absd=("d_share", lambda v: np.abs(v).mean()),
                                           ref=("share_ref", "mean"), oth=("share_other", "mean"))
                nph = nbc.groupby(key).agg(rho=("rho", "mean"), absd=("d_share", lambda v: np.abs(v).mean()))
                com = dph.index.intersection(nph.index)
                r = dict(backbone=bb, method=m,
                         old_crop_photos=int(dr.groupby(key).ngroups),
                         still_correct_share=float(dr.groupby(key).correct_other.mean().mean()),
                         share_final_all=float(dr.share_other.mean()),
                         share_learned_all=float(dr.share_ref.mean()),
                         chance=float(dr.box_area.mean()),
                         photos_both_correct=len(dph), photos_paired=len(com),
                         share_learned=float(dph.ref.mean()) if len(dph) else np.nan,
                         share_final=float(dph.oth.mean()) if len(dph) else np.nan,
                         d_share=float(dph.d.mean()) if len(dph) else np.nan,
                         p_d_share=wilcoxon_p(dph.d.to_numpy()))
                if len(com):
                    rd, rn = dph.rho[com], nph.rho[com]
                    r.update(rho_drift=float(rd.mean()), rho_noise=float(rn.mean()),
                             map_change_ratio=float((1 - rd.mean()) / max(1e-9, 1 - rn.mean())),
                             p_map_change=wilcoxon_p((rn - rd).to_numpy()),
                             absd_drift=float(dph.absd[com].mean()), absd_noise=float(nph.absd[com].mean()),
                             share_change_ratio=float(dph.absd[com].mean() / max(1e-9, nph.absd[com].mean())),
                             p_share_change=wilcoxon_p((dph.absd[com] - nph.absd[com]).to_numpy()))
                    lo, hi = boot_ci((1 - rd.to_numpy()) / max(1e-9, 1 - rn.mean()))
                    r.update(map_change_ratio_ci_lo=lo, map_change_ratio_ci_hi=hi)
                erows.append(r)
        E = pd.DataFrame(erows)
        for c in ("p_map_change", "p_share_change", "p_d_share"):
            if c in E:
                E[c + "_holm"] = holm(E[c].to_numpy())
        E.to_csv(rdir / "explanation_summary.csv", index=False)

    # ---- INT8
    Q = int8_table(args, out, backbones, methods, df, y, seen_of, preds)
    if len(Q):
        Q.to_csv(rdir / "int8_final_models.csv", index=False)

    # ---- REPORT.md
    lam = json.loads((out / "ewc_lambda.json").read_text()) if (out / "ewc_lambda.json").exists() else {}
    dsum = json.loads((out / "dataset_summary.json").read_text()) if (out / "dataset_summary.json").exists() else {}
    L = ["# Learning new crops without forgetting where to look: results", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')}" +
         (" — PREFLIGHT / TEST RUN, numbers are not meaningful" if (args.preflight or args.test_models) else ""), "",
         "## Setup", "",
         f"- {dsum.get('photos', len(df))} photos, {len(classes)} classes, {dsum.get('boxed_photos', len(boxes))} with "
         f"pathologist lesion boxes; test = fold(s) {args._folds} of the Paper-1 grouped 5-fold split, "
         "training = the other folds (Paper-1 inner split held out as validation).",
         "- Class-incremental: one 22-class head; after each step the model predicts among all classes seen so far, "
         "without being told the crop. 'Crop known' (task-incremental) accuracy restricts the prediction to the "
         "photo's own crop.",
         f"- Crop orders: " + "; ".join(f"{o}: {' → '.join(ORDERS[o])}" for o in args._orders) +
         f". Seeds: {args._seeds}.",
         f"- Fine-tuning methods: {args.epochs} epochs per crop, AdamW, warm-up + cosine, label smoothing 0.1, "
         f"class-balanced sampling, bf16 training, FP32 evaluation. Replay: {args.mem_per_class} stored photos per "
         f"earlier class. LwF: distillation T = {args.lwf_T}, weight {args.lwf_alpha}. EWC: online Fisher "
         f"(per-photo, {args.fisher_n} photos per crop); λ chosen on the validation split (order 0, seed 0): "
         + (", ".join(f"{bb} λ = {lam[bb]:g}" for bb in backbones if bb in lam) or "default") + ".",
         f"- Prompt methods (ViT only, frozen backbone, {args.prompt_epochs} epochs per crop, lr {args.prompt_lr:g}, "
         f"logits of earlier crops masked during training): L2P pool {args.l2p_pool}, length {args.l2p_len}, top "
         f"{args.l2p_topn}; CODA-Prompt {args.coda_pool} components, length {args.coda_len}, prefix layers "
         f"0–{args.coda_layers - 1}.", ""]
    L += ["## Accuracy and forgetting (class-incremental)", "",
          "Mean ± SD over runs (crop orders × seeds). Final = mean accuracy over the three crops after the last step. "
          "Forgetting = drop from the best earlier accuracy on a crop to its final accuracy (mean over the two earlier "
          "crops). New crop = accuracy on each crop right after learning it (plasticity). Avg inc. = mean over steps "
          "of the mean accuracy on the crops seen so far.", "",
          "| Backbone | Method | Runs | Final acc. | Forgetting | BWT | New crop | Avg inc. | Final acc. (crop known) "
          "| Forgetting (crop known) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for bb in backbones:
        for m in methods:
            t = RUN[(RUN.backbone == bb) & (RUN.method == m)]
            if not len(t):
                continue
            g = lambda c: ms_(t[c]) if c in t else "–"
            L.append(f"| {BACKBONES[bb]['label']} | {METHOD_LABEL[m]} | {len(t)} | {g('final_acc')} | "
                     f"{g('forgetting')} | {g('bwt')} | {g('new_crop_acc')} | {g('avg_incremental_acc')} | "
                     f"{g('final_acc_til')} | {g('forgetting_til')} |")
    real = RUN[(RUN.order == 0)]
    if len(real):
        L += ["", "### Collection order (Apricot → Peach → Plum): what happens to apricot", "",
              "| Backbone | Method | Apricot acc. after step 1 | after step 3 | change |", "|---|---|---|---|---|"]
        for bb in backbones:
            for m in methods:
                t = real[(real.backbone == bb) & (real.method == m)]
                if len(t) and "first_crop_acc_learned" in t:
                    L.append(f"| {BACKBONES[bb]['label']} | {METHOD_LABEL[m]} | {ms_(t.first_crop_acc_learned)} | "
                             f"{ms_(t.first_crop_acc_final)} | "
                             f"{ms_(t.first_crop_acc_final - t.first_crop_acc_learned)} |")
    if len(TS):
        L += ["", "### Paired comparison with plain fine-tuning", "",
              "Wilcoxon signed-rank test over runs paired by order and seed (n = 9 gives p ≥ 0.004), "
              "Holm-corrected per backbone.", "",
              "| Backbone | Method | Metric | n | Mean difference | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
        for _, r in TS.iterrows():
            L.append(f"| {BACKBONES[r.backbone]['label']} | {METHOD_LABEL[r.method]} | {r.metric} | {r.n} | "
                     f"{fmt(r.mean_diff_vs_finetune)} | {fp(r.p)} | {fp(r.p_holm)} |")
    if len(E):
        L += ["", "## Does the model stop looking at the old crops' lesions?", "",
              "Occlusion maps (Paper-1 method, true class) of the boxed test photos of each earlier crop, right after "
              "the crop was learned and after the last step of the same run. Noise floor: the same photo's maps from "
              "two runs that differ only in the seed, at the step the crop was learned. Paired over photos "
              "(averaged over orders and seeds); only photos that both compared models classify correctly.", "",
              "| Backbone | Method | Old-crop photos | Still correct | Share in lesion: learned → final (both correct) "
              "| p | Map ρ drift | Map ρ noise | Map change × noise [95% CI] | p (Holm) | Share change × noise | p (Holm) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in E.iterrows():
            ci = (f" [{fmt(r.get('map_change_ratio_ci_lo'), 2)}, {fmt(r.get('map_change_ratio_ci_hi'), 2)}]"
                  if np.isfinite(r.get("map_change_ratio_ci_lo", np.nan)) else "")
            L.append(f"| {BACKBONES[r.backbone]['label']} | {METHOD_LABEL[r.method]} | {r.old_crop_photos} | "
                     f"{fmt(r.still_correct_share, 2)} | {fmt(r.share_learned)} → {fmt(r.share_final)} "
                     f"(n={r.photos_both_correct}) | {fp(r.get('p_d_share_holm'))} | {fmt(r.get('rho_drift'))} | "
                     f"{fmt(r.get('rho_noise'))} | {fmt(r.get('map_change_ratio'), 2)}{ci} | "
                     f"{fp(r.get('p_map_change_holm'))} | {fmt(r.get('share_change_ratio'), 2)} | "
                     f"{fp(r.get('p_share_change_holm'))} |")
        L += ["", f"Chance level for the share in lesion (mean box area): {fmt(E.chance.mean())}. "
              "A map-change ratio of 1 means learning the new crops moved the old crop's maps as much as retraining "
              "with another seed does; > 1 with p (Holm) < 0.05 means the model changed where it looks beyond the "
              "retraining noise. 'Still correct' is the share of old-crop boxed photos still classified correctly "
              "at the end."]
    if len(Q):
        L += ["", "## INT8 versions of the final models", "",
              "ONNX Runtime static INT8 (QDQ, min-max). Calibration photos: those the method still has at the end "
              "(last crop; plus the memory for replay; all crops for joint); setting sel_allcal uses all three crops. "
              "'Same L2P prompts': share of photos for which INT8 picks the same 5 prompts as FP32. Accuracy = mean over crops, "
              "class-incremental. Latency: CPU, 4 threads, batch 1, median.", "",
              "| Backbone | Method | INT8 setting | Runs | FP32 acc. | INT8 acc. | Δ | Worst crop Δ | Agreement | "
              "Same L2P prompts | FP32 MB | INT8 MB | FP32 ms | INT8 ms | Failed |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for (bb, m, v), t in Q.groupby(["backbone", "method", "variant"], sort=False):
            L.append(f"| {BACKBONES[bb]['label']} | {METHOD_LABEL[m]} | {v} | {len(t)} | {ms_(t.fp32_acc)} | "
                     f"{ms_(t.int8_acc)} | {ms_(t.d_acc)} | {ms_(t.worst_crop_d)} | {ms_(t.agreement)} | "
                     f"{ms_(t.same_prompts)} | "
                     f"{fmt(t.fp32_mb.mean(), 1)} | {fmt(t.int8_mb.mean(), 1)} | {fmt(t.fp32_ms.mean(), 1)} | "
                     f"{fmt(t.int8_ms.mean(), 1)} | {int(t.failed.sum())} |")
    tim = []
    for p in (out / "state").glob("*.done"):
        try:
            tim.append(json.loads(p.read_text()).get("minutes", 0))
        except Exception:
            pass
    L += ["", "## Files", "",
          "- `methods_summary.csv`, `runs_summary.csv`, `accuracy_per_step_and_crop.csv`, `tests_vs_finetune.csv`",
          "- `explanation_summary.csv`, `explanation_per_photo.csv`, `int8_final_models.csv`",
          "- `figures/` (PNG 300 dpi + PDF)", "",
          f"Total compute of finished units: {sum(tim) / 60:.1f} h."]
    write_text(rdir / "REPORT.md", "\n".join(L) + "\n")
    log(f"Report written: {rdir / 'REPORT.md'}")
    return dict(df=df, boxes=boxes, y=y, A=A, RUN=RUN, E=E, X=X, Q=Q, seen_of=seen_of, preds=preds)


def int8_table(args, out, backbones, methods, df, y, seen_of, preds):
    import pandas as pd
    crop_arr = df["crop"].to_numpy()
    rows = []
    for f in args._folds:
        for bb in backbones:
            for m in methods:
                if m in PROMPT and not BACKBONES[bb]["vit"]:
                    continue
                for o in ([-1] if m == "joint" else args._orders):
                    for s in args._seeds:
                        d = run_dir(out, f, bb, m, o, s)
                        p32 = load_npz(step_dir(out, f, bb, m, o, s, 3) / "step3_pred.npz")
                        dep = json.loads((d / "deploy.json").read_text()) if (d / "deploy.json").exists() else {}
                        onnx = load_npz(d / "pred_onnx_fp32.npz")
                        for v in INT8_VARIANTS:
                            q = load_npz(d / f"pred_int8_{v}.npz")
                            if q is None or p32 is None:
                                continue
                            seen = seen_of(o, 3)
                            idx = {int(i): k for k, i in enumerate(p32["te"])}
                            sel = np.array([idx[int(i)] for i in q["te"]])
                            a = preds(p32["logits_te"][sel], seen)
                            failed = bool(int(q.get("failed", 0))) or not np.isfinite(q["logits_te"]).all()
                            b = preds(np.nan_to_num(q["logits_te"], nan=0.0), seen) if not failed else np.full(len(a), -1)
                            yt = y[q["te"]]
                            pc = []
                            for crop in CROPS.values():
                                mk = crop_arr[q["te"]] == crop
                                if mk.any():
                                    pc.append(((a[mk] == yt[mk]).mean(), (b[mk] == yt[mk]).mean()))
                            gap = np.nan
                            if onnx is not None:
                                gap = float(np.abs(softmax(onnx["logits_te"]) - softmax(p32["logits_te"][sel])).max())
                            psel = povl = np.nan
                            if onnx is not None and "prompt_idx" in q and "prompt_idx" in onnx and not failed:
                                pa, pb = onnx["prompt_idx"], q["prompt_idx"]
                                psel = float((np.sort(pb, 1) == np.sort(pa, 1)).all(1).mean())
                                povl = float(np.mean([len(set(x) & set(z)) / len(x) for x, z in zip(pa, pb)]))
                            dq = dep.get(f"int8_{v}", {})
                            rows.append(dict(fold=f, backbone=bb, method=m, order=o, seed=s, variant=v,
                                             fp32_acc=float(np.mean([x[0] for x in pc])),
                                             int8_acc=float(np.mean([x[1] for x in pc])),
                                             d_acc=float(np.mean([x[1] - x[0] for x in pc])),
                                             worst_crop_d=float(min(x[1] - x[0] for x in pc)),
                                             agreement=float((a == b).mean()), onnx_vs_torch_max_prob_diff=gap,
                                             same_prompts=psel, prompt_overlap=povl, calibration=INT8_VARIANTS[v].get("calib", "available"),
                                             fp32_mb=dep.get("onnx_fp32", {}).get("mb", np.nan),
                                             int8_mb=dq.get("mb", np.nan),
                                             fp32_ms=dep.get("onnx_fp32", {}).get("latency_ms_median", np.nan),
                                             int8_ms=dq.get("latency_ms_median", np.nan), failed=failed))
    return pd.DataFrame(rows)


# ============================================================================= figures
def figures(args, out, backbones, methods, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fdir = out / "report" / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#444444",
                         "ytick.color": "#444444", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300})
    made = []

    def save(fig, name):
        fig.savefig(fdir / f"{name}.png", bbox_inches="tight")
        fig.savefig(fdir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        made.append(name)

    RUN, A, E, X, Q = R["RUN"], R["A"], R["E"], R["X"], R["Q"]
    cl_methods = [m for m in methods if m != "joint"]
    nb = len(backbones)

    def guard(fn, name):
        try:
            fn()
        except Exception:
            log(f"  figure {name} skipped:\n{traceback.format_exc()}")
            if args.preflight:
                raise

    # fig 1: mean accuracy on the crops seen so far, after each step
    def fig1():
        fig, axes = plt.subplots(1, nb, figsize=(3.6 * nb, 3.2), sharey=True, squeeze=False)
        for ax, bb in zip(axes[0], backbones):
            sub = A[(A.backbone == bb) & (A.order >= 0)]
            for m in cl_methods:
                t = sub[sub.method == m]
                if not len(t):
                    continue
                per_run = t.groupby(["fold", "order", "seed", "step"]).acc_cil.mean().unstack("step")
                mu, sd = per_run.mean(), per_run.std(ddof=1) if len(per_run) > 1 else per_run.mean() * 0
                ax.errorbar(mu.index, mu.values, yerr=sd.values, color=METHOD_COLOR[m], lw=2, marker="o", ms=5,
                            capsize=2, label=METHOD_LABEL[m])
            j = RUN[(RUN.backbone == bb) & (RUN.method == "joint")]
            if len(j):
                ax.axhline(j.final_acc.mean(), color=METHOD_COLOR["joint"], ls="--", lw=1.2,
                           label=METHOD_LABEL["joint"])
            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels(["1 crop", "2 crops", "3 crops"])
            ax.set_title(BACKBONES[bb]["label"])
            ax.set_ylim(0, 1.02)
        axes[0][0].set_ylabel("Accuracy on crops seen so far")
        h, l = axes[0][0].get_legend_handles_labels()
        for ax in axes[0][1:]:
            h2, l2 = ax.get_legend_handles_labels()
            for hh, ll in zip(h2, l2):
                if ll not in l:
                    h.append(hh)
                    l.append(ll)
        fig.legend(h, l, loc="lower center", ncol=min(4, len(l)), bbox_to_anchor=(0.5, -0.12))
        save(fig, "fig1_accuracy_over_steps")

    # fig 2: forgetting per method
    def fig2():
        fig, axes = plt.subplots(1, nb, figsize=(3.6 * nb, 3.0), sharey=True, squeeze=False)
        for ax, bb in zip(axes[0], backbones):
            ms = [m for m in cl_methods if len(RUN[(RUN.backbone == bb) & (RUN.method == m)])]
            for x, m in enumerate(ms):
                v = RUN[(RUN.backbone == bb) & (RUN.method == m)].forgetting.to_numpy()
                ax.bar(x, np.nanmean(v), width=0.6, color=METHOD_COLOR[m], alpha=0.85)
                ax.scatter(x + np.linspace(-0.15, 0.15, len(v)), v, s=10, color="#191919", zorder=3, lw=0)
            ax.set_xticks(range(len(ms)))
            ax.set_xticklabels([METHOD_LABEL[m] for m in ms], rotation=30, ha="right")
            ax.set_title(BACKBONES[bb]["label"])
            ax.axhline(0, color="#666666", lw=0.8)
        axes[0][0].set_ylabel("Forgetting (accuracy points lost)")
        save(fig, "fig2_forgetting")

    # fig 3: accuracy matrix in the collection order
    def fig3():
        rows = [(bb, m) for bb in backbones for m in cl_methods
                if len(A[(A.backbone == bb) & (A.method == m) & (A.order == 0)])]
        if not rows:
            return
        n = len(rows)
        ncol = min(6, n)
        nrow = int(math.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(1.9 * ncol, 1.9 * nrow + 0.4), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        im = None
        for ax, (bb, m) in zip(axes.ravel(), rows):
            t = A[(A.backbone == bb) & (A.method == m) & (A.order == 0)]
            M = np.full((3, 3), np.nan)
            for (k, c), v in t.groupby(["step", "crop"]).acc_cil.mean().items():
                M[k - 1, ORDERS[0].index(c)] = v
            ax.axis("on")
            im = ax.imshow(M, vmin=0, vmax=1, cmap="Blues")
            for i in range(3):
                for j in range(3):
                    if np.isfinite(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                                color="white" if M[i, j] > 0.6 else "#191919")
            ax.set_xticks(range(3))
            ax.set_xticklabels([c[:3] for c in ORDERS[0]], fontsize=7)
            ax.set_yticks(range(3))
            ax.set_yticklabels(["step 1", "step 2", "step 3"] if ax in axes[:, 0] else [], fontsize=7)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.grid(False)
            ax.set_title(f"{BACKBONES[bb]['label']}\n{METHOD_LABEL[m]}", fontsize=8)
        fig.subplots_adjust(wspace=0.08, hspace=0.55)
        if im is not None:
            cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6)
            cb.set_label("Accuracy (crop unknown)")
        save(fig, "fig3_accuracy_matrix_collection_order")

    # fig 4: explanation drift vs noise floor, and lesion share
    def fig4():
        if not len(E) or "map_change_ratio" not in E:
            return
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
        labels = []
        for x, (_, r) in enumerate(E.iterrows()):
            c = METHOD_COLOR[r.method]
            mk = "o" if r.backbone == backbones[0] else "s"
            if np.isfinite(r.get("map_change_ratio", np.nan)):
                lo, hi = r.get("map_change_ratio_ci_lo", np.nan), r.get("map_change_ratio_ci_hi", np.nan)
                yerr = [[max(0, r.map_change_ratio - lo)], [max(0, hi - r.map_change_ratio)]] if np.isfinite(lo) else None
                axes[0].errorbar(x, r.map_change_ratio, yerr=yerr, color=c, marker=mk, ms=7, capsize=2, lw=1.5)
            axes[1].plot([x - 0.15, x + 0.15], [r.share_learned, r.share_final], color=c, lw=1.5)
            axes[1].scatter([x - 0.15], [r.share_learned], color="white", edgecolor=c, s=36, zorder=3, lw=1.5)
            axes[1].scatter([x + 0.15], [r.share_final], color=c, s=36, zorder=3)
            labels.append(f"{METHOD_LABEL[r.method]}\n{BACKBONES[r.backbone]['label']}")
        axes[0].axhline(1, color="#666666", ls="--", lw=1)
        axes[0].set_ylabel("Map change ÷ retraining noise")
        axes[0].set_title("(a) old-crop maps: learned → final", fontsize=9)
        axes[1].axhline(E.chance.mean(), color="#666666", ls=":", lw=1)
        axes[1].text(len(E) - 0.5, E.chance.mean(), " chance", va="bottom", ha="right", fontsize=7, color="#666666")
        axes[1].set_ylabel("Share of evidence inside lesion boxes")
        axes[1].set_title("(b) ○ right after learning   ● after last crop", fontsize=9)
        for ax in axes:
            ax.set_xticks(range(len(E)))
            ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        save(fig, "fig4_explanation_drift_vs_noise_floor")

    # fig 5: INT8 vs FP32 final accuracy
    def fig5():
        if not len(Q):
            return
        G = Q.groupby(["backbone", "method", "variant"], sort=False)[["fp32_acc", "int8_acc"]].mean().reset_index()
        fig, ax = plt.subplots(figsize=(max(4.5, 0.55 * len(G) + 1.5), 3.2))
        for x, (_, r) in enumerate(G.iterrows()):
            c = METHOD_COLOR[r.method]
            ax.plot([x, x], [r.fp32_acc, r.int8_acc], color=c, lw=2)
            ax.scatter([x], [r.fp32_acc], color="white", edgecolor=c, s=40, zorder=3, lw=1.5)
            ax.scatter([x], [r.int8_acc], color=c, s=40, zorder=3)
        ax.set_xticks(range(len(G)))
        ax.set_xticklabels([f"{METHOD_LABEL[r.method]}\n{BACKBONES[r.backbone]['label']}" for _, r in G.iterrows()],
                           rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("Final accuracy (mean over crops)")
        ax.set_ylim(0, 1.02)
        ax.set_title("○ FP32   ● INT8", fontsize=9)
        save(fig, "fig5_int8_final_models")

    # fig 6: example maps of one old-crop photo (collection order, seed 0)
    def fig6():
        import cv2
        out_ = out
        f, s, o = args._folds[0], args._seeds[0], 0
        bb = backbones[0]
        ms = [m for m in cl_methods if not (m in PROMPT and not BACKBONES[bb]["vit"])]
        crop = ORDERS[o][0]
        df, boxes, y = R["df"], R["boxes"], R["y"]
        avail = {}
        for m in ms:
            a = load_npz(step_dir(out_, f, bb, m, o, s, 1) / "step1_occ.npz")
            b = load_npz(step_dir(out_, f, bb, m, o, s, 3) / "step3_occ.npz")
            if a is not None and b is not None:
                avail[m] = ({int(i): mp for i, mp in zip(a["idx"], a["maps"])},
                            {int(i): mp for i, mp in zip(b["idx"], b["maps"])})
        if not avail:
            return
        cand = [i for i in next(iter(avail.values()))[0] if df.at[i, "crop"] == crop
                and all(i in v[0] and i in v[1] for v in avail.values())]
        if not cand:
            return
        i = max(cand, key=lambda j: float(box_mask(boxes[str(j)]).mean() < 0.4) + 0.01 * len(boxes[str(j)]["boxes"]))
        cache = np.load(cache_path(out_, (TEST_BACKBONES if args.test_models else BACKBONES)[bb]["size"]),
                        mmap_mode="r")
        img = cv2.resize(np.array(cache[i]), (MAP_RES * 2, MAP_RES * 2), interpolation=cv2.INTER_AREA)
        b = boxes[str(i)]
        sx, sy = img.shape[1] / b["width"], img.shape[0] / b["height"]
        fig, axes = plt.subplots(len(avail), 3, figsize=(5.4, 1.85 * len(avail)), squeeze=False)
        for r_, (m, (a, z)) in enumerate(avail.items()):
            for c_, (title, heat) in enumerate([("photo + boxes", None), ("right after learning", a[i]),
                                                ("after the last crop", z[i])]):
                ax = axes[r_][c_]
                ax.imshow(img)
                if heat is not None:
                    h = np.clip(upsample(heat.astype(np.float32), img.shape[0]), 0, None)
                    ax.imshow(h / (h.max() + 1e-9), cmap="inferno", alpha=0.55, vmin=0, vmax=1)
                for x, y0, w, h_ in b["boxes"]:
                    ax.add_patch(plt.Rectangle((x * sx, y0 * sy), w * sx, h_ * sy, fill=False, ec="#00e5ff", lw=1))
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                if r_ == 0:
                    ax.set_title(title, fontsize=8)
                if c_ == 0:
                    ax.set_ylabel(METHOD_LABEL[m], fontsize=8)
        fig.suptitle(f"{BACKBONES[bb]['label']}, {crop} photo (order {' → '.join(ORDERS[o])}, seed {s})", fontsize=8)
        fig.tight_layout()
        save(fig, "fig6_example_maps")

    for fn, name in ((fig1, "fig1"), (fig2, "fig2"), (fig3, "fig3"), (fig4, "fig4"), (fig5, "fig5"), (fig6, "fig6")):
        guard(fn, name)
    log(f"  figures: {', '.join(made)}")


# ============================================================================= main
def predownload(args, backbones, methods):
    if args.no_pretrained:
        return
    import timm
    for bb in backbones:
        spec = (TEST_BACKBONES if args.test_models else BACKBONES)[bb]
        for attempt in range(4):
            try:
                timm.create_model(spec["timm"], pretrained=True, num_classes=0, **spec.get("kwargs", {}))
                break
            except Exception as e:
                if attempt == 3:
                    raise RuntimeError(f"could not download the weights of {spec['timm']}: {e}")
                log(f"  download of {spec['timm']} failed ({e}); retrying in 30 s")
                time.sleep(30)


def main():
    global LOG
    if len(sys.argv) > 1 and sys.argv[1] == "--_quantize":
        quantize_worker(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]),
                        per_channel=sys.argv[6] == "1", ops=sys.argv[7])
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with Apricot/, Peach/, Plum/ (+ Annotation_Photos/, "
                                                  "lesion_annotations_fixed.json)")
    ap.add_argument("--out", default=None, help="results folder (default: <data>/../results_cl)")
    ap.add_argument("--reuse-index", default=None,
                    help="Paper-1 results folder whose index/folds/boxes/cache are reused (default: <data>/../results)")
    ap.add_argument("--backbones", default="vit_b,convnext_b")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    ap.add_argument("--orders", default="0,1,2")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--folds", default="0", help="test fold(s) of the 5-fold split (each adds ~8 h)")
    ap.add_argument("--epochs", type=int, default=10, help="epochs per crop for the fine-tuning methods and joint")
    ap.add_argument("--prompt-epochs", type=int, default=15)
    ap.add_argument("--prompt-lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--mem-per-class", type=int, default=20)
    ap.add_argument("--lwf-T", type=float, default=2.0)
    ap.add_argument("--lwf-alpha", type=float, default=1.0)
    ap.add_argument("--ewc-lambda", type=float, default=None, help="fix EWC lambda (skips tuning)")
    ap.add_argument("--ewc-grid", default="1,10,100,1000")
    ap.add_argument("--fisher-n", type=int, default=200)
    ap.add_argument("--l2p-pool", type=int, default=10)
    ap.add_argument("--l2p-len", type=int, default=5)
    ap.add_argument("--l2p-topn", type=int, default=5)
    ap.add_argument("--l2p-pull", type=float, default=0.1)
    ap.add_argument("--coda-pool", type=int, default=99)
    ap.add_argument("--coda-len", type=int, default=8)
    ap.add_argument("--coda-layers", type=int, default=5)
    ap.add_argument("--occ-grid", type=int, default=12)
    ap.add_argument("--occ-batch", type=int, default=32)
    ap.add_argument("--skip-occlusion", action="store_true")
    ap.add_argument("--int8-seeds", default="0", help="seeds whose final models get INT8 versions ('all' or e.g. 0,1)")
    ap.add_argument("--int8-variants", default="sel", help="sel (per-channel MatMul/Gemm/Conv) and/or tensor")
    ap.add_argument("--calib", type=int, default=201)
    ap.add_argument("--latency-runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=min(8, max(0, (os.cpu_count() or 4) - 4)))
    ap.add_argument("--ort-threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--max-hours", type=float, default=0, help="stop starting new units after this many hours (0 = off)")
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--only", choices=["report"], default=None, help="only rebuild the report and figures")
    ap.add_argument("--preflight", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--pf-train", type=int, default=24, help=argparse.SUPPRESS)
    ap.add_argument("--pf-test", type=int, default=12, help=argparse.SUPPRESS)
    ap.add_argument("--pf-boxed", type=int, default=3, help=argparse.SUPPRESS)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="(testing) random weights, no downloads")
    ap.add_argument("--test-models", action="store_true", help="(testing) tiny stand-in architectures")
    args = ap.parse_args()

    data = Path(args.data).expanduser().resolve()
    out = Path(args.out).expanduser().resolve() if args.out else data.parent / "results_cl"
    out.mkdir(parents=True, exist_ok=True)
    LOG = out / "pipeline.log"
    import fcntl
    global _LOCK
    _LOCK = open(out / ".lock", "w")
    try:
        fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"Another run is already using {out} (see {LOG}). Not starting a second copy.")
    if args.preflight:
        args.orders, args.seeds, args.epochs, args.prompt_epochs = "0", "0,1", 1, 1   # 2 seeds: noise floor
        args.fisher_n, args.occ_grid, args.calib, args.latency_runs = 8, 4, 9, 2
        args.ewc_grid, args.int8_seeds, args.folds = "1,100", "0", args.folds.split(",")[0]
    args._folds = [int(x) for x in args.folds.split(",")]
    args._seeds = [int(x) for x in args.seeds.split(",")]
    args._orders = [int(x) for x in args.orders.split(",")]
    args._int8_seeds = args._seeds if args.int8_seeds == "all" else \
        [int(x) for x in args.int8_seeds.split(",") if x.strip() != ""]
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    methods = [m for m in ALL_METHODS if m in {x.strip() for x in args.methods.split(",")}]
    for b in backbones:
        if b not in BACKBONES:
            sys.exit(f"Unknown backbone {b}; choose from {list(BACKBONES)}")
    for v in args.int8_variants.split(","):
        if v.strip() and v.strip() not in INT8_VARIANTS:
            sys.exit(f"Unknown INT8 variant {v}; choose from {list(INT8_VARIANTS)}")
    if any(o not in (0, 1, 2) for o in args._orders):
        sys.exit("orders must be among 0,1,2")

    log("=" * 78)
    log(("PREFLIGHT " if args.preflight else "") + "Continual-learning pipeline started:", " ".join(sys.argv[1:]))
    import torch
    log(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    if not torch.cuda.is_available() and not args.cpu:
        sys.exit("No GPU visible to PyTorch. (Use --cpu only for testing.)")

    # ---- stage 1-2: index and cache
    if not is_done(out, "index"):
        src = Path(args.reuse_index).expanduser() if args.reuse_index else data.parent / "results"
        if reuse_index(src, out):
            log(f"Stage 1: reusing the Paper-1 index, folds and boxes from {src}")
        else:
            log("Stage 1: building the index (Paper-1 procedure)")
            build_index(args, out)
        mark_done(out, "index")
    import pandas as pd
    df = pd.read_csv(out / "index.csv")
    specs = TEST_BACKBONES if args.test_models else BACKBONES
    for s in sorted({specs[b]["size"] for b in backbones}):
        p = build_cache(out, df, s)
        log(f"Stage 2: image cache {p.name} ready")
    classes = json.loads((out / "classes.json").read_text())
    crops_found = sorted({c.split("/")[0] for c in classes})
    if crops_found != sorted(CROPS.values()):
        sys.exit(f"Expected the three crops {sorted(CROPS.values())}, found {crops_found}")

    if args.only == "report":
        R = report(args, out, backbones, methods)
        if R:
            figures(args, out, backbones, methods, R)
        log("All done.")
        return

    # ---- stage 3: preflight (tiny subset, every code path, real backbones)
    if not args.preflight and not args.skip_preflight and not is_done(out, "preflight"):
        log("Stage 3: preflight — every method, INT8 export, occlusion and the report on a tiny subset")
        predownload(args, backbones, methods)
        pf = out / "preflight"
        if pf.exists():
            shutil.rmtree(pf)
        pf.mkdir(parents=True)
        cmd = [sys.executable, os.path.abspath(__file__)] + [a for a in sys.argv[1:]] + \
              ["--preflight", "--out", str(pf), "--reuse-index", str(out)]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            log(f"!!! PREFLIGHT FAILED (see {pf / 'pipeline.log'}). Nothing of the long run was started.")
            sys.exit(1)
        mark_done(out, "preflight")
        log("Preflight passed.")

    # ---- stage 4-5: units
    units = plan_units(args, backbones, methods)
    n_todo = sum(1 for u in units if not is_done(out, unit_name(u)))
    log(f"Stage 4-5: {len(units)} units ({n_todo} to do): backbones {backbones}, methods {methods}, "
        f"orders {args._orders}, seeds {args._seeds}, test fold(s) {args._folds}")
    if not args.preflight:
        predownload(args, backbones, methods)
    failed = run_units(args, out, units)

    # ---- stage 6: report
    log("Stage 6: report and figures")
    try:
        R = report(args, out, backbones, methods)
        if R:
            figures(args, out, backbones, methods, R)
    except Exception:
        log(f"!!! report failed:\n{traceback.format_exc()}")
        if args.preflight:
            sys.exit(1)
    if failed:
        log(f"Finished with {len(failed)} unfinished unit(s): {failed}. Run the same command again to retry them.")
        sys.exit(1 if args.preflight else 0)
    log("All done. Results in", out / "report")


if __name__ == "__main__":
    main()
