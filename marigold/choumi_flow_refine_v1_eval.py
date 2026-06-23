#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Eval UNet refine V1 (no-mask) on FlyingChairs first N images (default 1000).

Compares:
  - Prior dense flow (from prior_dir)
  - Refined flow = prior + UNet(img1,img2,prior)

Outputs (RAFT-style dense EPE):
  1) POOL over PIXELS (all pixels across N images)
     - mean / median / p90 / max
  2) AVG over IMAGES (per-image mean EPE then average)
     - mean / std

Fixes your state_dict key mismatch:
- Model module names match training ckpt keys:
  d?.conv / d?.down, u?.up / u?.conv, out.0 / out.2
- Strips "module." prefix if present.

Usage:
  python choumi_flow_refine_v1_eval_fixed.py \
    --chairs_dir /media/disk1/wdh/FlyingChairs/FlyingChairs_release/data \
    --prior_dir /media/disk2/wdh/piorflow/flow_uv \
    --prior_ext npy \
    --prior_naming stem \
    --ckpt /home/wdh/optional/marigold/refine_v1/ckpt_final_step_0060000.pth \
    --n_eval 1000 \
    --batch_size 2 \
    --workers 4 \
    --device cuda \
    --print_every 50
"""

import os
import glob
import argparse
from typing import List, Tuple

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ---------------------------
# IO: flow
# ---------------------------
def read_flo(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, count=1)[0]
        if magic != 202021.25:
            raise ValueError(f"Invalid .flo file (magic={magic}) at {path}")
        w = np.fromfile(f, np.int32, count=1)[0]
        h = np.fromfile(f, np.int32, count=1)[0]
        data = np.fromfile(f, np.float32, count=2 * w * h)
    return data.reshape(h, w, 2).astype(np.float32)


def read_flow_any(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".flo":
        return read_flo(path)
    if ext == ".npy":
        arr = np.load(path)
        if arr.ndim != 3 or arr.shape[2] != 2:
            raise ValueError(f"Bad npy flow shape {arr.shape} at {path}, want (H,W,2)")
        return arr.astype(np.float32)
    raise ValueError(f"Unsupported flow file: {path} (need .flo or .npy)")


# ---------------------------
# Chairs indexing + prior naming
# ---------------------------
def index_chairs(data_dir: str) -> List[Tuple[str, str, str]]:
    img1_list = sorted(glob.glob(os.path.join(data_dir, "*_img1.ppm")))
    items = []
    for p1 in img1_list:
        base = os.path.basename(p1).replace("_img1.ppm", "")
        p2 = os.path.join(data_dir, f"{base}_img2.ppm")
        pf = os.path.join(data_dir, f"{base}_flow.flo")
        if os.path.exists(p2) and os.path.exists(pf):
            items.append((p1, p2, pf))
    return items


def guess_prior(img1_path: str, prior_dir: str, ext: str, naming: str) -> str:
    """
    naming:
      - stem: 00001_img1.ppm -> 00001_img1.{ext}
      - base: 00001_img1.ppm -> 00001.{ext}
    """
    name = os.path.basename(img1_path)
    if naming == "stem":
        stem = name.replace(".ppm", "")
    elif naming == "base":
        stem = name.replace("_img1.ppm", "")
    else:
        raise ValueError("--prior_naming must be 'stem' or 'base'")
    return os.path.join(prior_dir, f"{stem}.{ext}")


# ---------------------------
# UNet V1 (must match ckpt keys: d?.conv/down, u?.up/conv, out.0/out.2)
# ---------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        gn = 8 if out_ch >= 8 else 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(gn, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(gn, out_ch),
            nn.SiLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)  # ✅ conv
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)  # ✅ down
    def forward(self, x):
        s = self.conv(x)
        return s, self.down(s)

class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)  # ✅ up
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)  # ✅ conv
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))

class UNetV1(nn.Module):
    def __init__(self, base=64):
        super().__init__()
        self.d1 = Down(8, base)
        self.d2 = Down(base, base * 2)
        self.d3 = Down(base * 2, base * 4)
        self.d4 = Down(base * 4, base * 8)
        self.mid = ConvBlock(base * 8, base * 8)
        self.u3 = Up(base * 8, base * 4, base * 4)
        self.u2 = Up(base * 4, base * 2, base * 2)
        self.u1 = Up(base * 2, base, base)
        # ✅ must be sequential => out.0 / out.2
        self.out = nn.Sequential(
            nn.Conv2d(base, base, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(base, 2, 1),
        )

    def forward(self, x):
        s1, x = self.d1(x)
        s2, x = self.d2(x)
        s3, x = self.d3(x)
        s4, x = self.d4(x)
        x = self.mid(x)
        x = self.u3(x, s3)
        x = self.u2(x, s2)
        x = self.u1(x, s1)
        return self.out(x)


# ---------------------------
# Dataset
# ---------------------------
class ChairsEvalDataset(Dataset):
    def __init__(self, chairs_dir, prior_dir, prior_ext, prior_naming, n_eval):
        items = index_chairs(chairs_dir)
        if len(items) == 0:
            raise RuntimeError(f"No chairs triplets found under: {chairs_dir}")
        self.items = items[:min(n_eval, len(items))]
        self.prior_dir = prior_dir
        self.prior_ext = prior_ext
        self.prior_naming = prior_naming

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p1, p2, pgt = self.items[idx]
        pprior = guess_prior(p1, self.prior_dir, self.prior_ext, self.prior_naming)
        if not os.path.exists(pprior):
            raise FileNotFoundError(f"Prior not found: {pprior}")

        img1 = cv2.imread(p1, cv2.IMREAD_COLOR)
        img2 = cv2.imread(p2, cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            raise FileNotFoundError(f"Failed to read {p1} or {p2}")

        gt = read_flo(pgt)
        prior = read_flow_any(pprior)

        H, W = img1.shape[:2]
        if gt.shape[:2] != (H, W):
            raise ValueError(f"GT shape mismatch {gt.shape} vs {(H,W)} at {pgt}")
        if prior.shape[:2] != (H, W):
            raise ValueError(f"Prior shape mismatch {prior.shape} vs {(H,W)} at {pprior}")

        img1_t = torch.from_numpy(img1[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0
        img2_t = torch.from_numpy(img2[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0
        gt_t = torch.from_numpy(gt).float().permute(2, 0, 1)
        prior_t = torch.from_numpy(prior).float().permute(2, 0, 1)

        return {"img1": img1_t, "img2": img2_t, "gt": gt_t, "prior": prior_t}


def collate_fn(batch):
    out = {}
    for k in batch[0].keys():
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


# ---------------------------
# Stats helpers
# ---------------------------
def pool_stats(x: np.ndarray):
    return {
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p90": float(np.percentile(x, 90)),
        "max": float(x.max()),
        "n": int(x.size),
    }


@torch.no_grad()
def epe_map(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    # pred/gt: (B,2,H,W) => (B,H,W)
    return torch.norm(pred - gt, dim=1)


# ---------------------------
# Load ckpt safely
# ---------------------------
def load_state_from_ckpt(path: str):
    # weights_only=False keeps compatibility with older ckpt dicts
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if (isinstance(ckpt, dict) and "model" in ckpt) else ckpt
    # strip DDP prefix
    state = { (k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items() }
    return state


# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chairs_dir", required=True)
    ap.add_argument("--prior_dir", required=True)
    ap.add_argument("--prior_ext", default="npy", choices=["npy", "flo"])
    ap.add_argument("--prior_naming", default="stem", choices=["stem", "base"])
    ap.add_argument("--ckpt", required=True)

    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--print_every", type=int, default=50)

    args = ap.parse_args()

    device = torch.device(args.device)

    model = UNetV1(base=64).to(device)
    state = load_state_from_ckpt(args.ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()

    ds = ChairsEvalDataset(args.chairs_dir, args.prior_dir, args.prior_ext, args.prior_naming, args.n_eval)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn,
    )

    pooled_prior = []
    pooled_ref = []
    perimg_prior = []
    perimg_ref = []

    done = 0
    with torch.no_grad():
        for batch in dl:
            img1 = batch["img1"].to(device, non_blocking=True)
            img2 = batch["img2"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            prior = batch["prior"].to(device, non_blocking=True)

            x = torch.cat([img1, img2, prior], dim=1)  # (B,8,H,W)
            delta = model(x)
            refined = prior + delta

            e_prior = epe_map(prior, gt)      # (B,H,W)
            e_ref = epe_map(refined, gt)      # (B,H,W)

            pooled_prior.append(e_prior.detach().float().cpu().reshape(-1).numpy())
            pooled_ref.append(e_ref.detach().float().cpu().reshape(-1).numpy())

            perimg_prior.extend(e_prior.detach().float().cpu().mean(dim=(1, 2)).numpy().tolist())
            perimg_ref.extend(e_ref.detach().float().cpu().mean(dim=(1, 2)).numpy().tolist())

            done = min(done + img1.shape[0], len(ds))
            if (done % args.print_every == 0) or (done == len(ds)):
                print(f"[eval] {done}/{len(ds)} done", flush=True)

    pooled_prior = np.concatenate(pooled_prior, axis=0)
    pooled_ref = np.concatenate(pooled_ref, axis=0)
    perimg_prior = np.array(perimg_prior, dtype=np.float32)
    perimg_ref = np.array(perimg_ref, dtype=np.float32)

    sp = pool_stats(pooled_prior)
    sr = pool_stats(pooled_ref)

    print("\n" + "=" * 100)
    print(f"Chairs first {len(ds)} images | V1(no-mask) refine vs prior | Dense EPE")
    print("=" * 100)

    print("\n[POOL over PIXELS]")
    print(f"  Prior   : mean={sp['mean']:.6f}  median={sp['median']:.6f}  p90={sp['p90']:.6f}  max={sp['max']:.6f}")
    print(f"  Refined : mean={sr['mean']:.6f}  median={sr['median']:.6f}  p90={sr['p90']:.6f}  max={sr['max']:.6f}")
    print(f"  Delta(ref-prior): mean={sr['mean']-sp['mean']:.6f}")

    print("\n[AVG over IMAGES] (per-image mean EPE then mean/std over images)")
    print(f"  Prior   : mean={perimg_prior.mean():.6f}  std={perimg_prior.std():.6f}")
    print(f"  Refined : mean={perimg_ref.mean():.6f}  std={perimg_ref.std():.6f}")
    print(f"  Delta(ref-prior): mean={perimg_ref.mean()-perimg_prior.mean():.6f}")
    print("=" * 100)


if __name__ == "__main__":
    main()
