#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BT0350 - Edge-optimized lightweight vision framework: full experiment pipeline.

Run on Google Colab / Kaggle (GPU runtime).  Stages (resumable, each skips finished work):

  split     near-duplicate grouping (perceptual hash) + stratified group split 70/15/15
  train     FP32 fine-tuning: 3 models x 3 seeds   (checkpoint per run)
  eval      FP32 test accuracy / macro-F1 / size
  quant     PyTorch FX static INT8 PTQ: default recipe on the test set,
            observer x calibration-size ablation on a validation subset
  export    ONNX (FP32) + ONNX Runtime static INT8 files for the edge devices,
            with their test accuracy measured through ONNX Runtime
  gradcam   Grad-CAM figure (correct and wrong predictions)
  aggregate write results.json (consumed by the report builder)

Usage:
  python run_pipeline.py --data /content/PlantVillage --out /content/out all
  python run_pipeline.py --data ... --out ... train --models mobilenetv3_large_100 --seeds 0
"""
import argparse, io, json, os, random, sys, time, warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from pathlib import Path
import numpy as np

MODELS = {"mobilenetv3_large_100": "MobileNetV3-Large",
          "efficientnet_b0": "EfficientNet-B0",
          "mobilevit_s": "MobileViT-S"}
NC, IMG = 38, 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TAU_H = 5                      # perceptual-hash Hamming threshold (Eq. 5.2)
SPLIT_SEED = 42
RATIOS = (0.70, 0.15, 0.15)
DEFAULT_RECIPE = {"observer": "hist", "calib": 500}
OBSERVERS = ["minmax", "hist"]
CALIB_SIZES = [100, 500, 1000]
ABLATION_VAL_N = 2000          # ablations are scored on a fixed validation subset


# ----------------------------------------------------------------------------- utils
def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)

def set_seed(s):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def mean_sd(v):
    v = [float(x) for x in v]
    return [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]

def find_class_root(root):
    """Return the folder that directly contains the 38 class sub-folders."""
    root = Path(root)
    cands = [root] + [p for p in root.rglob("*") if p.is_dir() and len(p.relative_to(root).parts) <= 3]
    for c in cands:
        subs = [d for d in c.iterdir() if d.is_dir()]
        if len(subs) == NC and all(any(f.suffix.lower() in (".jpg", ".jpeg", ".png") for f in d.iterdir()) for d in subs[:3]):
            return c
    sys.exit("Could not find a folder with %d class sub-folders under %s" % (NC, root))


# ----------------------------------------------------------------------------- split
def phash64(path):
    """64-bit perceptual hash: 32x32 grey -> 2-D DCT -> top-left 8x8 -> median threshold."""
    from PIL import Image
    a = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    k = np.arange(32)
    D = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / 64.0)
    low = (D @ a @ D.T)[:8, :8].flatten()
    bits = low > np.median(low[1:])
    return int(np.packbits(bits).view(">u8")[0])

def _hash_job(p):
    try:
        return phash64(p)
    except Exception:
        return 0

_LUT16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
def popcount64(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return _LUT16[x.view(np.uint16).reshape(-1, 4)].sum(1)

def group_duplicates(hashes, tau):
    """Union-find over pairs with Hamming distance <= tau. Returns a group id per image."""
    n = len(hashes); parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    h = np.asarray(hashes, dtype=np.uint64)
    for i in range(n - 1):
        d = popcount64(h[i + 1:] ^ h[i])
        for j in np.nonzero(d <= tau)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b: parent[a] = b
    return [find(i) for i in range(n)]

def stage_split(a):
    from multiprocessing import Pool
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sp = out / "split.json"
    if sp.exists(): log("split exists, skipping"); return
    root = find_class_root(a.data)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    items = []
    for ci, c in enumerate(classes):
        for f in sorted((root / c).iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                items.append((str(f.relative_to(root)), ci))
    log("images:", len(items), "classes:", len(classes), "root:", root)
    with Pool(os.cpu_count() or 2) as pool:
        hashes = pool.map(_hash_job, [str(root / p) for p, _ in items], chunksize=256)
    log("hashes done")
    rng = random.Random(SPLIT_SEED)
    parts = {"train": [], "val": [], "test": []}
    n_groups, dup_imgs = 0, 0
    for ci in range(len(classes)):
        idx = [i for i, (_, y) in enumerate(items) if y == ci]
        gid = group_duplicates([hashes[i] for i in idx], TAU_H)
        groups = {}
        for i, g in zip(idx, gid): groups.setdefault(g, []).append(i)
        glist = sorted(groups.values(), key=lambda m: m[0]); rng.shuffle(glist)
        n_groups += len(glist); dup_imgs += sum(len(g) for g in glist if len(g) > 1)
        N = len(idx); target = dict(zip(parts, [r * N for r in RATIOS])); cur = {k: 0 for k in parts}
        for g in glist:
            k = max(parts, key=lambda q: target[q] - cur[q])
            parts[k].extend([list(items[i]) for i in g]); cur[k] += len(g)
    # verification: no image path in two partitions
    seen = {}
    for k, v in parts.items():
        for p, _ in v:
            assert p not in seen, "overlap!"; seen[p] = k
    stats = {"n_images": len(items), "n_groups": n_groups, "images_in_dup_groups": dup_imgs,
             **{k: len(v) for k, v in parts.items()}, "tau_h": TAU_H}
    json.dump({"root": str(root), "classes": classes, **parts, "stats": stats}, open(sp, "w"))
    log("split written:", stats)


# ----------------------------------------------------------------------------- data / models
def load_split(a):
    return json.load(open(Path(a.out) / "split.json"))

def make_loader(S, part, train=False, n=None, seed=0, batch=64, workers=None, items=None):
    import torch
    from PIL import Image
    from torchvision import transforms as T
    workers = workers if workers is not None else min(4, os.cpu_count() or 2)
    norm = T.Normalize(MEAN, STD)
    tf = (T.Compose([T.RandomResizedCrop(IMG, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                     T.RandomRotation(15), T.ColorJitter(0.2, 0.2, 0.2, 0.05), T.ToTensor(), norm])
          if train else T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), norm]))
    items = items if items is not None else S[part]
    if n is not None:
        items = random.Random(seed).sample(items, min(n, len(items)))
    root = S["root"]
    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(items)
        def __getitem__(self, i):
            p, y = items[i]
            return tf(Image.open(os.path.join(root, p)).convert("RGB")), y
    return torch.utils.data.DataLoader(DS(), batch_size=batch, shuffle=train, num_workers=workers,
                                       pin_memory=train, drop_last=False)

def build_model(name, pretrained=True):
    import timm
    return timm.create_model(name, pretrained=pretrained, num_classes=NC)

def state_size_mb(sd):
    import torch
    b = io.BytesIO(); torch.save(sd, b); return b.getbuffer().nbytes / 1e6

def evaluate(model, loader, device):
    import torch
    from sklearn.metrics import f1_score
    model.eval(); P, Y, L, n = [], [], 0.0, 0
    ce = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for x, y in loader:
            o = model(x.to(device)).float()
            L += ce(o, y.to(device)).item(); n += len(y)
            P.append(o.argmax(1).cpu()); Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    return {"top1": float((P == Y).mean() * 100), "f1": float(f1_score(Y, P, average="macro") * 100), "loss": L / n}


# ----------------------------------------------------------------------------- train
def stage_train(a):
    import math, torch
    S = load_split(a); dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu": log("WARNING: no GPU found - training will be extremely slow")
    (Path(a.out) / "ckpt").mkdir(exist_ok=True)
    for name in a.models:
        for seed in a.seeds:
            ck = Path(a.out) / "ckpt" / f"{name}_s{seed}.pt"
            if ck.exists(): log("skip", ck.name); continue
            set_seed(seed); log("train", name, "seed", seed)
            model = build_model(name).to(dev)
            head = list(model.get_classifier().parameters()); hid = {id(p) for p in head}
            back = [p for p in model.parameters() if id(p) not in hid]
            opt = torch.optim.AdamW([{"params": back, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=0.01)
            tl = make_loader(S, "train", train=True, workers=a.workers); vl = make_loader(S, "val", workers=a.workers)
            total = a.epochs * len(tl); warm = max(1, min(300, total // 10))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                                      0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
            crit = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
            scaler = torch.amp.GradScaler("cuda", enabled=(a.amp and dev == "cuda"))
            best, best_ep, bad, hist = 1e9, 0, 0, []
            for ep in range(1, a.epochs + 1):
                model.train(); t0 = time.time(); tr = 0.0
                for x, y in tl:
                    x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=dev, enabled=(a.amp and dev == "cuda")):
                        loss = crit(model(x), y)
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                    tr += loss.item()
                v = evaluate(model, vl, dev)
                hist.append({"epoch": ep, "train_loss": tr / len(tl), **{"val_" + k: x for k, x in v.items()}})
                log(f"  ep {ep:02d} train {tr/len(tl):.4f} val_loss {v['loss']:.4f} val_acc {v['top1']:.2f} ({time.time()-t0:.0f}s)")
                if v["loss"] < best:
                    best, best_ep, bad = v["loss"], ep, 0
                    state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= a.patience: break
            torch.save({"state": state, "best_epoch": best_ep, "epochs_run": ep, "history": hist}, ck)
            log("saved", ck.name, "best epoch", best_ep)

def load_ckpt(a, name, seed, dev="cpu"):
    import torch
    c = torch.load(Path(a.out) / "ckpt" / f"{name}_s{seed}.pt", map_location="cpu", weights_only=False)
    m = build_model(name, pretrained=False); m.load_state_dict(c["state"]); return m.to(dev).eval(), c

def stage_eval(a):
    import torch
    S = load_split(a); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tl = make_loader(S, "test", workers=a.workers)
    for name in a.models:
        for seed in a.seeds:
            f = Path(a.out) / f"fp32_{name}_s{seed}.json"
            if f.exists(): continue
            m, c = load_ckpt(a, name, seed, dev); r = evaluate(m, tl, dev)
            r.update(size_mb=state_size_mb(m.state_dict()), params_m=sum(p.numel() for p in m.parameters()) / 1e6,
                     best_epoch=c["best_epoch"], epochs_run=c["epochs_run"])
            json.dump(r, open(f, "w")); log("fp32", name, seed, r)


# ----------------------------------------------------------------------------- quantization
QCFG = {"fold": True, "float_se": False}
SE_NAMES = ("SqueezeExcite", "EffectiveSEModule", "SEModule")

def fold_bn(model):
    """Fold timm BatchNormAct2d into the preceding Conv2d (weights merged); the activation stays as its own module.
    Without this, FX quantizes the raw conv output and BN separately, which wrecks MobileNet-style models."""
    import torch.nn as nn
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    n = 0
    for parent in list(model.modules()):
        names = list(parent._modules.keys())
        for i in range(len(names) - 1):
            c, b = parent._modules[names[i]], parent._modules[names[i + 1]]
            if isinstance(c, nn.Conv2d) and isinstance(b, nn.BatchNorm2d) and type(b).__name__ == "BatchNormAct2d":
                parent._modules[names[i]] = fuse_conv_bn_eval(c, b)
                act = getattr(b, "act", None)
                parent._modules[names[i + 1]] = act if act is not None else nn.Identity()
                n += 1
    return n

def fresh(model):
    import copy
    m = copy.deepcopy(model).cpu().eval()
    if QCFG["fold"]: fold_bn(m)
    return m

def quantize_fx(model, observer, calib_loader, official=False):
    """Static INT8 PTQ (Algorithm 5.2). Returns (int8_model, n_fp32_blocks)."""
    import copy, torch
    from torch.ao.quantization import QConfig, QConfigMapping
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    from torch.ao.quantization.fx.custom_config import PrepareCustomConfig
    from torch.ao.quantization.observer import MinMaxObserver, HistogramObserver, PerChannelMinMaxObserver
    eng = "x86" if "x86" in torch.backends.quantized.supported_engines else "fbgemm"
    torch.backends.quantized.engine = eng
    act_cls = MinMaxObserver if observer == "minmax" else HistogramObserver
    qc = QConfig(activation=act_cls.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=(eng != "x86")),
                 weight=PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric))
    ex = (torch.randn(1, 3, IMG, IMG),)
    from torch.ao.quantization import get_default_qconfig_mapping
    m = fresh(model); n_fp32 = 0
    mapping = get_default_qconfig_mapping(eng) if official else get_default_qconfig_mapping(eng).set_global(qc)
    if QCFG["float_se"]:
        for nm, mod in m.named_modules():
            if type(mod).__name__ in SE_NAMES: mapping.set_module_name(nm, None)
    try:
        prepared = prepare_fx(m, mapping, ex)
    except Exception as e:                     # typically MobileViT attention blocks are not FX-traceable
        log("  FX trace failed (", type(e).__name__, ") - keeping transformer blocks in FP32")
        blocks = {type(x) for x in m.modules() if type(x).__name__ in ("MobileVitBlock", "MobileVitV2Block")}
        if not blocks: raise
        n_fp32 = sum(isinstance(x, tuple(blocks)) for x in m.modules())
        pc = PrepareCustomConfig().set_non_traceable_module_classes(list(blocks))
        for b in blocks: mapping.set_object_type(b, None)
        m = fresh(model)
        prepared = prepare_fx(m, mapping, ex, prepare_custom_config=pc)
    with torch.no_grad():
        for x, _ in calib_loader: prepared(x)
    return convert_fx(prepared), n_fp32

def stage_quant(a):
    import torch
    S = load_split(a)
    test_l = make_loader(S, "test", workers=a.workers)
    val_items = random.Random(7).sample(S["val"], min(ABLATION_VAL_N, len(S["val"])))
    val_l = make_loader(S, "val", items=val_items, workers=a.workers)
    pool = random.Random(11).sample(S["train"], max(CALIB_SIZES))      # nested calibration sets
    for name in a.models:
        for seed in a.seeds:
            f = Path(a.out) / f"q_{name}_s{seed}.json"
            if f.exists(): continue
            log("quantize", name, "seed", seed)
            m, _ = load_ckpt(a, name, seed, "cpu")
            res = {"fp32_val_subset": evaluate(m, val_l, "cpu")["top1"], "ablation": {}}
            for obs in OBSERVERS:
                for n in CALIB_SIZES:
                    cl = make_loader(S, "train", items=pool[:n], workers=a.workers)
                    q, nf = quantize_fx(m, obs, cl)
                    acc = evaluate(q, val_l, "cpu")["top1"]; res["ablation"][f"{obs}_{n}"] = acc
                    log(f"  {obs} {n}: val-subset acc {acc:.2f} (fp32 {res['fp32_val_subset']:.2f})")
                    if acc < res["fp32_val_subset"] - 20:
                        log("  !! INT8 accuracy collapsed - run the 'diagnose' stage before trusting these numbers")
                    if obs == DEFAULT_RECIPE["observer"] and n == DEFAULT_RECIPE["calib"]:
                        r = evaluate(q, test_l, "cpu")
                        try: size = state_size_mb(q.state_dict())
                        except Exception: size = None
                        res["default"] = {"top1": r["top1"], "f1": r["f1"], "size_mb": size, "fp32_blocks": nf}
            json.dump(res, open(f, "w")); log("  saved", f.name)


def stage_diagnose(a):
    """Try several FX quantization set-ups on 500 validation images to find one that preserves accuracy."""
    import torch
    S = load_split(a); name = a.models[0]
    val_l = make_loader(S, "val", items=random.Random(7).sample(S["val"], 500), workers=a.workers)
    cal_l = make_loader(S, "train", items=random.Random(11).sample(S["train"], 200), workers=a.workers)
    m, _ = load_ckpt(a, name, a.seeds[0], "cpu")
    log("FP32 val-500 accuracy:            %.2f" % evaluate(m, val_l, "cpu")["top1"])
    QCFG["fold"] = True
    f = fresh(m); log("FP32 after BN folding (must match): %.2f   (BN layers folded: %d)" % (evaluate(f, val_l, "cpu")["top1"], fold_bn(copy_of(m))))
    variants = [("folded + official default", "hist", True, False), ("folded + histogram observer", "hist", False, False),
                ("folded + min-max observer", "minmax", False, False), ("folded + official + SE in float", "hist", True, True),
                ("folded + histogram + SE in float", "hist", False, True)]
    for tag, obs, official, se in variants:
        QCFG["float_se"] = se
        try:
            q, nf = quantize_fx(m, obs, cal_l, official=official)
            log(f"  {tag:36s} int8 = {evaluate(q, val_l, 'cpu')['top1']:6.2f}")
        except Exception as e:
            log(f"  {tag:36s} FAILED {type(e).__name__}: {str(e)[:160]}")

def copy_of(m):
    import copy; return copy.deepcopy(m).cpu().eval()


# ----------------------------------------------------------------------------- export (ONNX / ORT INT8)
def ort_eval(path, loader, n_max=0):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 0
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"]); ok = tot = 0
    for x, y in loader:
        x = x.numpy()
        for i in range(len(y)):
            ok += int(s.run(None, {"input": x[i:i + 1]})[0].argmax() == int(y[i])); tot += 1
        if n_max and tot >= n_max: break
    return ok / tot * 100

def stage_export(a):
    import torch
    from onnxruntime.quantization import (quantize_static, CalibrationDataReader, QuantType, QuantFormat,
                                          CalibrationMethod)
    S = load_split(a); d = Path(a.out) / "onnx"; d.mkdir(exist_ok=True)
    calib = make_loader(S, "train", n=a.ort_calib, seed=11, batch=a.ort_calib, workers=a.workers)
    cal = next(iter(calib))[0].numpy()
    log("  ONNX Runtime calibration images:", len(cal), "method:", a.ort_method, "reduce_range:", a.ort_reduce_range)
    test_l = make_loader(S, "test", batch=64, workers=a.workers)
    class Reader(CalibrationDataReader):
        def __init__(self): self.it = iter([{"input": cal[i:i + 1]} for i in range(len(cal))])
        def get_next(self): return next(self.it, None)
    for name in a.models:
        fj = d / f"{name}.json"
        if fj.exists(): continue
        m, _ = load_ckpt(a, name, a.seeds[0], "cpu"); x = torch.randn(1, 3, IMG, IMG)
        f32, f32p, i8 = d / f"{name}_fp32.onnx", d / f"{name}_fp32_pre.onnx", d / f"{name}_int8.onnx"
        kw = dict(opset_version=17, input_names=["input"], output_names=["logits"])
        try: torch.onnx.export(m, x, str(f32), dynamo=False, **kw)
        except TypeError: torch.onnx.export(m, x, str(f32), **kw)
        src = f32
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process
            quant_pre_process(str(f32), str(f32p)); src = f32p
        except Exception as e: log("  pre-process skipped:", e)
        quantize_static(str(src), str(i8), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        reduce_range=a.ort_reduce_range,
                        weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                        calibrate_method={"entropy": CalibrationMethod.Entropy, "minmax": CalibrationMethod.MinMax,
                                          "percentile": CalibrationMethod.Percentile}[a.ort_method],
                        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
        r = {"fp32_top1": ort_eval(f32, test_l, a.ort_eval_n), "int8_top1": ort_eval(i8, test_l, a.ort_eval_n),
             "fp32_mb": f32.stat().st_size / 1e6, "int8_mb": i8.stat().st_size / 1e6}
        r["delta"] = r["fp32_top1"] - r["int8_top1"]; r["method"] = a.ort_method; r["reduce_range"] = a.ort_reduce_range; r["calib_n"] = len(cal)
        json.dump(r, open(fj, "w")); log("onnx", name, r)
    log("ONNX files for the devices are in", d, "(copy *_fp32.onnx and *_int8.onnx)")


# ----------------------------------------------------------------------------- Grad-CAM
def stage_gradcam(a):
    import torch, torch.nn.functional as F
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from PIL import Image
    S = load_split(a); dev = "cuda" if torch.cuda.is_available() else "cpu"
    (Path(a.out) / "figs").mkdir(exist_ok=True)
    items = random.Random(3).sample(S["test"], 1500)
    mean = torch.tensor(MEAN).view(3, 1, 1); std = torch.tensor(STD).view(3, 1, 1)
    from torchvision import transforms as T
    tf = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])
    fig, axes = plt.subplots(len(a.models), 6, figsize=(12, 2.3 * len(a.models)), squeeze=False)
    for r, name in enumerate(a.models):
        m, _ = load_ckpt(a, name, a.seeds[0], dev); good, bad = [], []
        for p, y in items:
            img = Image.open(os.path.join(S["root"], p)).convert("RGB"); x = tf(img).unsqueeze(0).to(dev)
            feat = m.forward_features(x); feat.retain_grad()
            logit = m.forward_head(feat); pred = int(logit.argmax(1))
            m.zero_grad(); logit[0, pred].backward()
            w = feat.grad.mean((2, 3), keepdim=True); cam = F.relu((w * feat).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=(IMG, IMG), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            rec = (np.asarray(img.resize((IMG, IMG))), cam, pred, y)
            (good if pred == y else bad).append(rec)
            if len(good) >= 3 and len(bad) >= 3: break
        for c, rec in enumerate(good[:3] + bad[:3]):
            ax = axes[r][c]; ax.imshow(rec[0]); ax.imshow(rec[1], cmap="jet", alpha=0.4); ax.axis("off")
            ok = rec[2] == rec[3]
            nm = lambda i: S["classes"][i].replace("___", " ").replace("_", " ")[:28]
            ax.set_title(("✓ " + nm(rec[2])) if ok else ("✗ " + nm(rec[2]) + "\n(true: " + nm(rec[3]) + ")"),
                         fontsize=6, color="green" if ok else "red")
        for c in range(len(good[:3] + bad[:3]), 6): axes[r][c].axis("off")
        axes[r][0].text(-0.05, 0.5, MODELS[name], transform=axes[r][0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(Path(a.out) / "figs" / "gradcam.png", dpi=200); log("saved gradcam.png")


# ----------------------------------------------------------------------------- aggregate
def stage_aggregate(a):
    import platform
    out = Path(a.out); S = load_split(a); R = {"meta": {}, "split": S["stats"], "fp32": {}, "int8": {}, "ablation": {}, "ort": {}, "bench": []}
    try:
        import torch, timm
        R["meta"] = {"torch": torch.__version__, "timm": timm.__version__, "python": platform.python_version(),
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
                     "seeds": a.seeds, "epochs_max": a.epochs, "tau_h": TAU_H, "default_recipe": DEFAULT_RECIPE,
                     "ablation_val_n": ABLATION_VAL_N, "date": time.strftime("%Y-%m-%d")}
    except Exception: pass
    for name in a.models:
        fr = [json.load(open(f)) for s in a.seeds if (f := out / f"fp32_{name}_s{s}.json").exists()]
        qr = [json.load(open(f)) for s in a.seeds if (f := out / f"q_{name}_s{s}.json").exists()]
        if fr:
            R["fp32"][name] = {"top1": mean_sd([r["top1"] for r in fr]), "f1": mean_sd([r["f1"] for r in fr]),
                               "size_mb": fr[0]["size_mb"], "params_m": fr[0]["params_m"],
                               "best_epoch": [r["best_epoch"] for r in fr], "epochs_run": [r["epochs_run"] for r in fr]}
        if fr and qr and len(qr) == len(fr):
            top = [q["default"]["top1"] for q in qr]; delta = [r["top1"] - t for r, t in zip(fr, top)]
            sz = qr[0]["default"]["size_mb"]
            R["int8"][name] = {"top1": mean_sd(top), "f1": mean_sd([q["default"]["f1"] for q in qr]), "delta": mean_sd(delta),
                               "size_mb": sz, "cr": (fr[0]["size_mb"] / sz) if sz else None,
                               "fp32_blocks": qr[0]["default"]["fp32_blocks"]}
            R["ablation"][name] = {k: float(np.mean([q["fp32_val_subset"] - q["ablation"][k] for q in qr])) for k in qr[0]["ablation"]}
        if (f := out / "onnx" / f"{name}.json").exists(): R["ort"][name] = json.load(open(f))
    for f in sorted(out.glob("bench*.jsonl")):
        R["bench"] += [json.loads(l) for l in open(f) if l.strip()]
    json.dump(R, open(out / "results.json", "w"), indent=1); log("wrote", out / "results.json")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["split", "train", "eval", "quant", "export", "gradcam", "aggregate", "diagnose", "all"])
    ap.add_argument("--data", default="/content/PlantVillage"); ap.add_argument("--out", default="/content/out")
    ap.add_argument("--models", nargs="+", default=list(MODELS)); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--workers", type=int, default=None); ap.add_argument("--amp", action="store_true",
                    help="mixed-precision training (faster; weights and evaluation stay FP32)")
    ap.add_argument("--float-se", action="store_true", help="keep squeeze-excite blocks in float during INT8 PTQ")
    ap.add_argument("--no-fold", action="store_true", help="do not fold BatchNorm into Conv before PTQ")
    ap.add_argument("--ort-eval-n", type=int, default=0, help="limit ONNX test images (0 = all)")
    ap.add_argument("--ort-reduce-range", action="store_true", help="ONNX Runtime INT8: use 7-bit weights/activations range (avoids int16 saturation of u8s8 kernels on some x86 CPUs)")
    ap.add_argument("--ort-method", default="entropy", choices=["entropy", "minmax", "percentile"], help="ONNX Runtime INT8 calibration method")
    ap.add_argument("--ort-calib", type=int, default=100, help="calibration images for the ONNX Runtime INT8 export (Entropy calibration keeps every activation in RAM, so keep it small)")
    a = ap.parse_args()
    QCFG["float_se"] = a.float_se; QCFG["fold"] = not a.no_fold
    order = ["split", "train", "eval", "quant", "export", "gradcam", "aggregate"]
    fn = {"split": stage_split, "train": stage_train, "eval": stage_eval, "quant": stage_quant,
          "export": stage_export, "gradcam": stage_gradcam, "aggregate": stage_aggregate, "diagnose": stage_diagnose}
    for st in (order if a.stage == "all" else [a.stage]):
        log("=== stage:", st); fn[st](a)

if __name__ == "__main__":
    main()
