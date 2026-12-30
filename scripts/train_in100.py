"""Two-phase Swin-T -> SwinOuterMamba2 transfer & joint KL-distillation trainer for ImageNet-100."""
import argparse
import copy
import csv
import gc
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import timm
from datasets import load_dataset

from outer_mamba2 import HAS_TRITON_EMA, SwinOuterMamba2, init_from_swin_tiny


def atomic_torch_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class HFImageDataset(Dataset):
    def __init__(self, hf_split, transform):
        self.ds = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        ex = self.ds[idx]
        img = ex["image"]
        if getattr(img, "mode", "RGB") != "RGB":
            img = img.convert("RGB")
        return self.transform(img), int(ex["label"])


def feat_align_loss(s_f: torch.Tensor, t_f: torch.Tensor) -> torch.Tensor:
    sf = s_f.float()
    tf = t_f.float()
    if tf.shape != sf.shape:
        tf = tf.reshape(sf.shape)
    cos = 1.0 - F.cosine_similarity(sf.reshape(-1, sf.shape[-1]), tf.reshape(-1, tf.shape[-1]), dim=-1).mean()
    l1 = F.smooth_l1_loss(sf, tf, beta=1.0)
    return 0.5 * cos + 0.5 * l1


def get_swin_intermediates(swin: nn.Module, xb: torch.Tensor, amp_dtype: torch.dtype):
    blk_feats = []
    hooks = []
    for st in swin.layers:
        for blk in st.blocks:
            hooks.append(blk.register_forward_hook(lambda _m, _i, o: blk_feats.append(o.detach())))
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            final_t = swin.forward_features(xb)
    finally:
        for h in hooks:
            h.remove()
    return blk_feats, final_t.detach()


def kl_distill_loss(s_logits: torch.Tensor, t_logits: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    log_p_s = F.log_softmax(s_logits.float() / temp, dim=-1)
    p_t = F.softmax(t_logits.float() / temp, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (temp * temp)


def write_export_bundle(model_cpu: SwinOuterMamba2, export_dir: Path, class_names, metrics: dict, plan: dict):
    export_dir.mkdir(parents=True, exist_ok=True)
    model_cpu.eval()
    model_cpu.save_pretrained(export_dir)
    labels_obj = {
        "id2label": {str(i): name for i, name in enumerate(class_names)},
        "label2id": {name: i for i, name in enumerate(class_names)},
    }
    (export_dir / "labels.json").write_text(json.dumps(labels_obj, indent=2), encoding="utf-8")
    (export_dir / "eval_metrics.json").write_text(json.dumps({"best": metrics, "plan": plan}, indent=2), encoding="utf-8")
    card = f"""---
license: mit
datasets:
- clane9/imagenet-100
tags:
- image-classification
- vision-backbone
- mamba
- ssd
- state-space-model
library_name: outer-mamba2
pipeline_tag: image-classification
---

# SwinOuterMamba2 (ImageNet-100)

Swin-T-aligned vision backbone replacing shifted-window self-attention with separable 2D outer-product Mamba-2 (SSD) mixers (`d_state=32`, `3x3` dw-conv, hybrid `dual` / linear-memory BF16 Triton scan).

- **Initialized from:** `timm/swin_tiny_patch4_window7_224.ms_in1k` (MIT upstream license; 92.6% of backbone copied, then Phase-1 mixer alignment + Phase-2 joint CE + 1000-class KL distillation).
- **Dataset:** `clane9/imagenet-100` (126,689 train / 5,000 val, 100 classes). ImageNet images are subject to ImageNet's non-commercial research/educational terms.
- **Validation (best checkpoint, epoch {metrics.get("epoch", "n/a")}):** Top-1 `{metrics.get("val_acc", "n/a")}%`, Top-5 `{metrics.get("val_top5", "n/a")}%`, val loss `{metrics.get("val_loss", "n/a")}`, Stage-4 cos vs Swin-T `{metrics.get("val_feat_cos", "n/a")}`, 1k KL vs Swin-T `{metrics.get("val_kl", "n/a")}`.
"""
    (export_dir / "README.md").write_text(card, encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="clane9/imagenet-100")
    p.add_argument("--run-dir", default="/content/drive/MyDrive/outer_mamba2_2d/runs/in100_swin_outer_ssd_N32")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--align-epochs", type=int, default=2)
    p.add_argument("--droppath-rate", type=float, default=0.1)
    p.add_argument("--droppath-ramp-epochs", type=float, default=2.0)
    p.add_argument("--res", type=int, default=224)
    p.add_argument("--target-eff-bs", type=int, default=128)
    p.add_argument("--align-lr", type=float, default=2e-3)
    p.add_argument("--ft-lr", type=float, default=5e-4)
    p.add_argument("--bb-lr-mult", type=float, default=0.2)
    p.add_argument("--kl-weight", type=float, default=0.5)
    p.add_argument("--kl-temp", type=float, default=2.0)
    p.add_argument("--cos-weight", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    assert torch.cuda.is_available(), "CUDA GPU required."
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    if args.smoke_test:
        args.epochs = 2
        args.align_epochs = 1
        if not args.run_dir.endswith("_smoke"):
            args.run_dir = args.run_dir + "_smoke"

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_last = run_dir / "ckpt_last.pt"
    ckpt_best = run_dir / "ckpt_best.pt"
    log_csv = run_dir / "metrics.csv"

    props = torch.cuda.get_device_properties(0)
    total_bytes = int(props.total_memory)
    total_gib = round(total_bytes / (1024 ** 3), 2)
    free_b, _ = torch.cuda.mem_get_info()
    free_gib = free_b / (1024 ** 3)
    if free_b < 0.85 * total_bytes:
        print(f"[WARN] Only {free_gib:.2f}/{total_gib:.2f} GiB free VRAM. Restart runtime if a prior cell crashed.")

    try:
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        native_bf16 = props.major >= 8
    amp_name = "bfloat16" if native_bf16 else "float16"
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    use_fp16 = (amp_dtype == torch.float16)

    disk_free_gb = shutil.disk_usage("/").free / (1024 ** 3)
    print(f"GPU: {props.name} ({total_gib} GiB, free={free_gib:.2f} GiB) | amp={amp_name} | triton={HAS_TRITON_EMA} | disk_free={disk_free_gb:.1f} GB")
    if disk_free_gb < 15.0:
        print("[WARN] Less than 15 GB free on /; clane9/imagenet-100 parquet files are ~8.4 GB.")

    print(f"Loading dataset: {args.dataset}")
    ds_dict = load_dataset(args.dataset)
    train_split = ds_dict["train"]
    val_split = ds_dict["validation"] if "validation" in ds_dict else ds_dict["val"]
    label_feat = train_split.features["label"]
    class_names = list(label_feat.names)
    num_classes = len(class_names)
    print(f"Loaded {args.dataset}: train={len(train_split):,} | val={len(val_split):,} | classes={num_classes}")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    swin = timm.create_model("swin_tiny_patch4_window7_224.ms_in1k", pretrained=True).cuda().eval()
    for prm in swin.parameters():
        prm.requires_grad_(False)
    aux_head_1k = copy.deepcopy(swin.head.fc).cuda().eval()
    for prm in aux_head_1k.parameters():
        prm.requires_grad_(False)

    model = SwinOuterMamba2(
        num_classes=num_classes,
        d_state=32,
        mlp_ratio=4.0,
        use_dw_conv=True,
        ssd_backend="auto",
        dual_max_tokens=3600,
        drop_path_rate=0.0,
    ).cuda()
    xfer = init_from_swin_tiny(model, swin, copy_head=False)
    print(
        f"[Transfer] backbone={xfer['backbone_params']/1e6:.2f}M | total({num_classes}-cls)={xfer['total_params']/1e6:.2f}M | "
        f"copied={xfer['copied_params']/1e6:.2f}M ({xfer['copied_pct_of_backbone']:.1f}% of backbone) | ds_shifted={xfer['ds_shifted']}"
    )

    ctx_bytes = max(0, total_bytes - torch.cuda.mem_get_info()[0] - torch.cuda.memory_reserved())
    micro_bs = 16
    for cand_bs in (48, 32, 24, 16, 8):
        try:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            model.train()
            model.zero_grad(set_to_none=True)
            xb = torch.randn(cand_bs, 3, args.res, args.res, device="cuda")
            yb = torch.randint(0, num_classes, (cand_bs,), device="cuda")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                tf_fin = swin.forward_features(xb)
                tl = swin.head.fc(tf_fin.mean(dim=(1, 2)))
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, _, _, sf_fin = model(xb, return_intermediates=True)
                sp = sf_fin.mean(dim=(1, 2))
                loss = F.cross_entropy(logits, yb) + args.kl_weight * kl_distill_loss(aux_head_1k(sp), tl, args.kl_temp)
            loss.backward()
            torch.cuda.synchronize()
            used_pct = 100.0 * (ctx_bytes + torch.cuda.max_memory_reserved()) / total_bytes
            del xb, yb, tf_fin, tl, logits, sf_fin, sp, loss
            model.zero_grad(set_to_none=True)
            print(f"  probe bs={cand_bs:2d} -> used={used_pct:.1f}%")
            if used_pct <= 82.0:
                micro_bs = cand_bs
                break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower():
                print(f"  probe bs={cand_bs:2d} -> OOM")
                model.zero_grad(set_to_none=True)
                gc.collect(); torch.cuda.empty_cache()
                continue
            raise

    grad_accum = max(1, round(args.target_eff_bs / micro_bs))
    eff_bs = micro_bs * grad_accum
    align_lr = args.align_lr * (eff_bs / 128.0)
    ft_lr = args.ft_lr * (eff_bs / 128.0)
    print(f"Selected micro_bs={micro_bs}, grad_accum={grad_accum}, eff_bs={eff_bs} | align_lr={align_lr:.2e}, ft_lr={ft_lr:.2e}")

    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.res, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=7),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(args.res * 256 / 224)),
        transforms.CenterCrop(args.res),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    n_workers = min(4, max(2, (os.cpu_count() or 2) - 1))
    train_loader = DataLoader(
        HFImageDataset(train_split, train_tf),
        batch_size=micro_bs, shuffle=True, num_workers=n_workers,
        pin_memory=True, persistent_workers=(n_workers > 0), drop_last=True,
    )
    val_loader = DataLoader(
        HFImageDataset(val_split, val_tf),
        batch_size=micro_bs, shuffle=False, num_workers=n_workers,
        pin_memory=True, persistent_workers=(n_workers > 0),
    )

    non_mixer_names = set(xfer["copied_non_mixer_names"])

    def build_optimizer(phase: int):
        if phase == 1:
            for n, prm in model.named_parameters():
                prm.requires_grad_(n not in non_mixer_names)
            decay, no_decay = [], []
            for n, prm in model.named_parameters():
                if not prm.requires_grad:
                    continue
                if prm.ndim <= 1 or n.endswith(".bias") or "raw_rate" in n or "norm" in n:
                    no_decay.append(prm)
                else:
                    decay.append(prm)
            groups = [
                {"params": decay, "weight_decay": args.weight_decay, "lr": align_lr},
                {"params": no_decay, "weight_decay": 0.0, "lr": align_lr},
            ]
        else:
            for prm in model.parameters():
                prm.requires_grad_(True)
            bb_d, bb_nd, nw_d, nw_nd = [], [], [], []
            for n, prm in model.named_parameters():
                is_bb = n in non_mixer_names
                is_nd = (prm.ndim <= 1 or n.endswith(".bias") or "raw_rate" in n or "norm" in n)
                if is_bb and is_nd:
                    bb_nd.append(prm)
                elif is_bb:
                    bb_d.append(prm)
                elif is_nd:
                    nw_nd.append(prm)
                else:
                    nw_d.append(prm)
            groups = [
                {"params": bb_d, "weight_decay": args.weight_decay, "lr": ft_lr * args.bb_lr_mult, "lr_mult": args.bb_lr_mult},
                {"params": bb_nd, "weight_decay": 0.0, "lr": ft_lr * args.bb_lr_mult, "lr_mult": args.bb_lr_mult},
                {"params": nw_d, "weight_decay": args.weight_decay, "lr": ft_lr, "lr_mult": 1.0},
                {"params": nw_nd, "weight_decay": 0.0, "lr": ft_lr, "lr_mult": 1.0},
            ]
        try:
            return torch.optim.AdamW(groups, fused=True)
        except TypeError:
            return torch.optim.AdamW(groups)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    start_epoch, best_acc, cur_phase = 0, 0.0, None
    best_row = {}
    optimizer = None
    if ckpt_last.exists() and not args.smoke_test:
        st = torch.load(ckpt_last, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        start_epoch = int(st["epoch"]) + 1
        best_acc = float(st.get("best_acc", 0.0))
        best_row = st.get("best_row", {})
        cur_phase = 1 if start_epoch < args.align_epochs else 2
        optimizer = build_optimizer(cur_phase)
        if int(st.get("phase", 0)) == cur_phase:
            optimizer.load_state_dict(st["optimizer"])
            if use_fp16 and st.get("scaler") is not None:
                scaler.load_state_dict(st["scaler"])
        print(f"Resumed at epoch {start_epoch + 1} (phase={cur_phase}, best_top1={best_acc:.2f}%)")

    if not log_csv.exists() or args.smoke_test:
        with open(log_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "epoch", "phase", "lr", "dp", "tr_loss", "tr_ce", "tr_kl", "tr_cos", "tr_acc",
                "val_loss", "val_acc", "val_top5", "val_kl", "val_feat_cos",
                "img_s", "peak_used_pct", "scaler_skips",
            ])

    plan = {
        "gpu_name": props.name, "total_gib": total_gib, "amp_dtype": amp_name,
        "dataset": args.dataset, "num_classes": num_classes, "d_state": 32,
        "img_size": args.res, "micro_bs": micro_bs, "grad_accum": grad_accum,
        "effective_bs": eff_bs, "epochs": args.epochs, "align_epochs": args.align_epochs,
        "align_lr": align_lr, "ft_lr": ft_lr, "bb_lr_mult": args.bb_lr_mult,
        "kl_weight": args.kl_weight, "kl_temp": args.kl_temp, "cos_weight": args.cos_weight,
        "droppath_rate": args.droppath_rate, "droppath_ramp_epochs": args.droppath_ramp_epochs,
        "backbone_params": xfer["backbone_params"], "total_params": xfer["total_params"],
        "copied_params": xfer["copied_params"], "copied_pct": round(xfer["copied_pct_of_backbone"], 2),
        "smoke_test": args.smoke_test,
    }

    max_tr_steps = 4 if args.smoke_test else len(train_loader)
    max_va_steps = 2 if args.smoke_test else len(val_loader)
    topk_n = min(5, num_classes)

    for epoch in range(start_epoch, args.epochs):
        phase = 1 if epoch < args.align_epochs else 2
        if phase != cur_phase:
            cur_phase = phase
            if phase == 1:
                model.set_drop_path_rate(0.0)
            optimizer = build_optimizer(phase)
            scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
            n_tr = sum(prm.numel() for prm in model.parameters() if prm.requires_grad) / 1e6
            desc = "Mixer Alignment (frozen Swin-T)" if phase == 1 else "Joint Fine-Tune (CE + 1k KL + cos anchor)"
            print(f"\n--- Entering Phase {phase}: {desc} | trainable={n_tr:.2f}M ---")

        model.train()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        tr_loss_s = tr_ce_s = tr_kl_s = tr_cos_s = 0.0
        tr_ok = tr_n = skips = 0
        optimizer.zero_grad(set_to_none=True)
        trainable_params = [prm for prm in model.parameters() if prm.requires_grad]
        dp_now = 0.0

        for step, (xb, yb) in enumerate(train_loader):
            if step >= max_tr_steps:
                break
            if phase == 1:
                ep_f = epoch + step / max(1, max_tr_steps)
                lr_now = align_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, ep_f / max(1, args.align_epochs)))))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                dp_now = 0.0
            else:
                ep_p = (epoch - args.align_epochs) + step / max(1, max_tr_steps)
                ft_tot = max(1, args.epochs - args.align_epochs)
                if ep_p < 0.5 and not args.smoke_test:
                    lr_now = ft_lr * max(0.1, ep_p / 0.5)
                else:
                    prog = (ep_p - (0.0 if args.smoke_test else 0.5)) / max(1e-6, ft_tot - (0.0 if args.smoke_test else 0.5))
                    lr_now = ft_lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now * pg.get("lr_mult", 1.0)
                dp_now = args.droppath_rate * min(1.0, ep_p / max(1e-6, args.droppath_ramp_epochs))
                model.set_drop_path_rate(dp_now)

            xb, yb = xb.cuda(non_blocking=True), yb.cuda(non_blocking=True)
            if phase == 1:
                t_blks, t_final = get_swin_intermediates(swin, xb, amp_dtype)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, s_blks, _, s_final = model(xb, return_intermediates=True)
                    l_blk = sum(feat_align_loss(sb, tb) for sb, tb in zip(s_blks, t_blks)) / len(s_blks)
                    l_fin = feat_align_loss(s_final, t_final)
                    s_pool = s_final.mean(dim=(1, 2))
                    t_pool = t_final.mean(dim=(1, 2))
                    logits = model.head(s_pool.detach())
                    l_ce = criterion(logits, yb)
                    l_kl = torch.zeros((), device=xb.device)
                    l_cos = (1.0 - F.cosine_similarity(s_pool.float(), t_pool.float(), dim=-1)).mean()
                    total_loss = l_blk + l_fin + 0.5 * l_ce
                    loss = total_loss / grad_accum
            else:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    t_final = swin.forward_features(xb)
                    t_pool = t_final.mean(dim=(1, 2))
                    t_logits_1k = swin.head.fc(t_pool)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, _, _, s_final = model(xb, return_intermediates=True)
                    s_pool = s_final.mean(dim=(1, 2))
                    s_logits_1k = aux_head_1k(s_pool)
                    l_ce = criterion(logits, yb)
                    l_kl = kl_distill_loss(s_logits_1k, t_logits_1k, args.kl_temp)
                    l_cos = (1.0 - F.cosine_similarity(s_pool.float(), t_pool.float(), dim=-1)).mean()
                    total_loss = l_ce + args.kl_weight * l_kl + args.cos_weight * l_cos
                    loss = total_loss / grad_accum

            if use_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if ((step + 1) % grad_accum == 0) or (step + 1 == max_tr_steps):
                if use_fp16:
                    sb_scale = scaler.get_scale()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < sb_scale:
                        skips += 1
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            bn = yb.size(0)
            tr_loss_s += total_loss.item() * bn
            tr_ce_s += l_ce.item() * bn
            tr_kl_s += l_kl.item() * bn
            tr_cos_s += l_cos.item() * bn
            tr_ok += (logits.detach().argmax(dim=-1) == yb).sum().item()
            tr_n += bn

        torch.cuda.synchronize()
        tr_sec = max(1e-6, time.perf_counter() - t0)
        peak_used_pct = 100.0 * (ctx_bytes + torch.cuda.max_memory_reserved()) / total_bytes

        model.eval()
        va_loss_s = va_kl_s = va_cos_s = 0.0
        va_top1 = va_top5 = va_n = 0
        with torch.no_grad():
            for vstep, (xb, yb) in enumerate(val_loader):
                if vstep >= max_va_steps:
                    break
                xb, yb = xb.cuda(non_blocking=True), yb.cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    tf_fin = swin.forward_features(xb)
                    tp = tf_fin.mean(dim=(1, 2))
                    tl1k = swin.head.fc(tp)
                    sf_fin = model.forward_features(xb)
                    sp = sf_fin.mean(dim=(1, 2))
                    sl1k = aux_head_1k(sp)
                    logits = model.head(sp)
                    vloss = criterion(logits, yb)
                bn = yb.size(0)
                va_loss_s += vloss.item() * bn
                va_kl_s += kl_distill_loss(sl1k, tl1k, args.kl_temp).item() * bn
                va_cos_s += F.cosine_similarity(sp.float(), tp.float(), dim=-1).sum().item()
                va_top1 += (logits.argmax(dim=-1) == yb).sum().item()
                va_top5 += (logits.topk(topk_n, dim=-1).indices == yb[:, None]).any(dim=-1).sum().item()
                va_n += bn

        tr_loss = tr_loss_s / tr_n
        tr_ce = tr_ce_s / tr_n
        tr_kl = tr_kl_s / tr_n
        tr_cos = tr_cos_s / tr_n
        tr_acc = 100.0 * tr_ok / tr_n
        va_loss = va_loss_s / va_n
        va_acc = 100.0 * va_top1 / va_n
        va_t5 = 100.0 * va_top5 / va_n
        va_kl = va_kl_s / va_n
        va_cos = va_cos_s / va_n
        img_s = tr_n / tr_sec
        eta_min = ((args.epochs - epoch - 1) * (time.perf_counter() - t0)) / 60.0

        print(
            f"Ep {epoch+1:02d}/{args.epochs:02d} [P{phase} dp={dp_now:.3f}] | lr={lr_now:.2e} | "
            f"tr ce={tr_ce:.3f} kl={tr_kl:.3f} ({tr_acc:5.1f}%) | "
            f"va {va_loss:.3f} T1={va_acc:5.2f}% T5={va_t5:5.2f}% kl={va_kl:.3f} cos={va_cos:.4f} | "
            f"{img_s:5.1f} img/s | VRAM={peak_used_pct:5.1f}% | skips={skips} | ETA~{eta_min:.0f}m"
        )
        with open(log_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch + 1, phase, f"{lr_now:.6e}", f"{dp_now:.4f}",
                f"{tr_loss:.4f}", f"{tr_ce:.4f}", f"{tr_kl:.4f}", f"{tr_cos:.4f}", f"{tr_acc:.2f}",
                f"{va_loss:.4f}", f"{va_acc:.2f}", f"{va_t5:.2f}", f"{va_kl:.4f}", f"{va_cos:.4f}",
                f"{img_s:.1f}", f"{peak_used_pct:.2f}", skips,
            ])

        is_best = va_acc >= best_acc if (epoch == start_epoch and best_acc == 0.0) else va_acc > best_acc
        if is_best:
            best_acc = va_acc
            best_row = {
                "epoch": epoch + 1, "phase": phase, "val_acc": round(va_acc, 2),
                "val_top5": round(va_t5, 2), "val_loss": round(va_loss, 4),
                "val_kl": round(va_kl, 4), "val_feat_cos": round(va_cos, 4),
            }
        atomic_torch_save({
            "epoch": epoch, "phase": phase, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict() if use_fp16 else None,
            "best_acc": best_acc, "best_row": best_row, "plan": plan,
        }, ckpt_last)
        if is_best:
            atomic_torch_save({
                "epoch": epoch, "phase": phase, "model": model.state_dict(),
                "best_acc": best_acc, "best_row": best_row, "plan": plan,
            }, ckpt_best)

    best_st = torch.load(ckpt_best, map_location="cpu", weights_only=False)
    export_model = SwinOuterMamba2(
        num_classes=num_classes,
        d_state=32,
        mlp_ratio=4.0,
        use_dw_conv=True,
        ssd_backend="auto",
        dual_max_tokens=3600,
        drop_path_rate=args.droppath_rate,
    )
    export_model.load_state_dict(best_st["model"])
    export_dir = run_dir / "export_hf"
    write_export_bundle(export_model, export_dir, class_names, best_st.get("best_row", {}), plan)
    print(f"\nDONE | Best val Top-1: {best_acc:.2f}% | HF bundle exported to: {export_dir}")


if __name__ == "__main__":
    main()
