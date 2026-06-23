#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate UNet flow refinement on FlyingChairs first N images.

Outputs EPE (RAFT-style dense EPE = mean ||pred-gt|| over all pixels):
- prior (before refinement)
- refined (after UNet refinement)
Two aggregations:
- POOL over PIXELS (all pixels across N images)
- AVG over IMAGES (per-image mean EPE then average)

Usage:
  python eval_unet_refine_chairs_firstN.py \
    --chairs_dir /media/disk1/wdh/FlyingChairs/FlyingChairs_release/data \
    --prior_dir /media/disk2/wdh/piorflow/flow_uv \
    --prior_ext npy \
    --ckpt /home/wdh/optional/marigold/ckpt_unet_refine/ckpt_final_step_XXXXXXX.pth \
    --n_eval 100 \
    --batch_size 2 \
    --device cuda \
    --print_every 10
"""

import os
import glob
import argparse
from typing import List, Tuple, Dict

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ---------------------------
# IO: .flo / .npy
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
            raise ValueError(f"Bad npy flow shape: {arr.shape} at {path}, want (H,W,2)")
        return arr.astype(np.float32)
    raise ValueError(f"Unsupported flow file: {path} (need .flo or .npy)")


# ---------------------------
# Chairs index & prior path rule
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

def guess_prior_path_from_img1(img1_path: str, prior_dir: str, prior_ext: str) -> str:
    stem = os.path.basename(img1_path).replace(".ppm", "")  # 00001_img1
    return os.path.join(prior_dir, f"{stem}.{prior_ext}")


# ---------------------------
# Warp with cached base grid
# ---------------------------
_grid_cache = {}

def flow_warp(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    B, C, H, W = img.shape
    key = (H, W, img.device)
    if key not in _grid_cache:
        y, x = torch.meshgrid(
            torch.arange(H, device=img.device),
            torch.arange(W, device=img.device),
            indexing="ij"
        )
        base = torch.stack((x, y), dim=0).float()  # (2,H,W)
        _grid_cache[key] = base[None]  # (1,2,H,W)

    base = _grid_cache[key]  # (1,2,H,W)
    coords = base + flow     # (B,2,H,W) via broadcasting

    coords_x = 2.0 * (coords[:, 0] / (W - 1)) - 1.0
    coords_y = 2.0 * (coords[:, 1] / (H - 1)) - 1.0
    grid = torch.stack((coords_x, coords_y), dim=-1)  # (B,H,W,2)

    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


# ---------------------------
# UNet (same as training)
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
    def forward(self, x): return self.net(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)
    def forward(self, x):
        x = self.conv(x)
        return x, self.down(x)

class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))

class FlowRefineUNet(nn.Module):
    def __init__(self, in_ch=8, base=64):
        super().__init__()
        self.d1 = Down(in_ch, base)
        self.d2 = Down(base, base * 2)
        self.d3 = Down(base * 2, base * 4)
        self.d4 = Down(base * 4, base * 8)
        self.mid = ConvBlock(base * 8, base * 8)
        self.u3 = Up(base * 8, base * 4, base * 4)
        self.u2 = Up(base * 4, base * 2, base * 2)
        self.u1 = Up(base * 2, base, base)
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

def load_ckpt(ckpt_path: str, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    base = int(ckpt.get("base", 64)) if isinstance(ckpt, dict) else 64
    model = FlowRefineUNet(in_ch=8, base=base).to(device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state = { (k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items() }
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# ---------------------------
# Dataset for eval
# ---------------------------
class ChairsEvalDataset(Dataset):
    def __init__(self, chairs_dir: str, prior_dir: str, prior_ext: str, n_eval: int):
        items = index_chairs(chairs_dir)
        if len(items) == 0:
            raise RuntimeError(f"No chairs triplets found under: {chairs_dir}")
        self.items = items[:min(n_eval, len(items))]
        self.prior_dir = prior_dir
        self.prior_ext = prior_ext

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p1, p2, pgt = self.items[idx]
        pprior = guess_prior_path_from_img1(p1, self.prior_dir, self.prior_ext)
        if not os.path.exists(pprior):
            raise FileNotFoundError(f"Prior not found: {pprior}")

        img1 = cv2.imread(p1, cv2.IMREAD_COLOR)
        img2 = cv2.imread(p2, cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            raise FileNotFoundError(f"Failed to read: {p1} or {p2}")

        flow_gt = read_flo(pgt)
        flow_prior = read_flow_any(pprior)

        H, W = img1.shape[:2]
        if flow_gt.shape[:2] != (H, W):
            raise ValueError(f"GT shape mismatch: {flow_gt.shape} vs {(H,W)}")
        if flow_prior.shape[:2] != (H, W):
            raise ValueError(f"Prior shape mismatch: {flow_prior.shape} vs {(H,W)} at {pprior}")

        img1_t = torch.from_numpy(img1[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0
        img2_t = torch.from_numpy(img2[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0

        gt_t = torch.from_numpy(flow_gt).float().permute(2, 0, 1)
        prior_t = torch.from_numpy(flow_prior).float().permute(2, 0, 1)

        return {"img1": img1_t, "img2": img2_t, "gt": gt_t, "prior": prior_t, "path": p1}

def collate_fn(batch):
    out = {}
    for k in batch[0].keys():
        if k == "path":
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


# ---------------------------
# EPE helpers
# ---------------------------
@torch.no_grad()
def batch_epe_map(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    # (B,2,H,W) -> (B,H,W)
    return torch.norm(pred - gt, dim=1)

def pool_stats(vals_1d: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(vals_1d.mean()) if vals_1d.size else float("nan"),
        "median": float(np.median(vals_1d)) if vals_1d.size else float("nan"),
        "p90": float(np.percentile(vals_1d, 90)) if vals_1d.size else float("nan"),
        "max": float(vals_1d.max()) if vals_1d.size else float("nan"),
        "n": int(vals_1d.size),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chairs_dir", required=True)
    ap.add_argument("--prior_dir", required=True)
    ap.add_argument("--prior_ext", default="npy", choices=["npy", "flo"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--print_every", type=int, default=10)
    args = ap.parse_args()

    device = torch.device(args.device)
    model = load_ckpt(args.ckpt, device)

    ds = ChairsEvalDataset(args.chairs_dir, args.prior_dir, args.prior_ext, args.n_eval)
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, drop_last=False,
        collate_fn=collate_fn
    )

    pooled_prior = []
    pooled_ref = []
    perimg_prior = []
    perimg_ref = []

    for it, batch in enumerate(dl):
        img1 = batch["img1"].to(device, non_blocking=True)
        img2 = batch["img2"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        prior = batch["prior"].to(device, non_blocking=True)

        # refine
        img2_warp = flow_warp(img2, prior)
        i_diff = img1 - img2_warp
        x = torch.cat([img1, i_diff, prior], dim=1)
        delta = model(x)
        refined = prior + delta

        e_prior = batch_epe_map(prior, gt)      # (B,H,W)
        e_ref = batch_epe_map(refined, gt)

        # pool over pixels
        pooled_prior.append(e_prior.detach().float().cpu().reshape(-1).numpy())
        pooled_ref.append(e_ref.detach().float().cpu().reshape(-1).numpy())

        # avg over images (per-image mean EPE)
        perimg_prior.extend(e_prior.detach().float().cpu().mean(dim=(1, 2)).numpy().tolist())
        perimg_ref.extend(e_ref.detach().float().cpu().mean(dim=(1, 2)).numpy().tolist())

        done = min((it + 1) * args.batch_size, len(ds))
        if done % args.print_every == 0 or done == len(ds):
            print(f"[eval] {done}/{len(ds)} done")

    pooled_prior = np.concatenate(pooled_prior, axis=0)
    pooled_ref = np.concatenate(pooled_ref, axis=0)
    perimg_prior = np.array(perimg_prior, np.float32)
    perimg_ref = np.array(perimg_ref, np.float32)

    # ---------- Results ----------
    print("\n" + "=" * 100)
    print(f"Chairs first {len(ds)} images - Dense EPE (mean per pixel)")
    print("=" * 100)

    print("\n[POOL over PIXELS]")
    sp = pool_stats(pooled_prior)
    sr = pool_stats(pooled_ref)
    print(f"  Prior   : mean={sp['mean']:.6f}  median={sp['median']:.6f}  p90={sp['p90']:.6f}  max={sp['max']:.6f}")
    print(f"  Refined : mean={sr['mean']:.6f}  median={sr['median']:.6f}  p90={sr['p90']:.6f}  max={sr['max']:.6f}")
    print(f"  Delta(ref-prior) mean={sr['mean']-sp['mean']:.6f}")

    print("\n[AVG over IMAGES] (per-image mean EPE then average)")
    print(f"  Prior   : mean={perimg_prior.mean():.6f}  std={perimg_prior.std():.6f}")
    print(f"  Refined : mean={perimg_ref.mean():.6f}  std={perimg_ref.std():.6f}")
    print(f"  Delta(ref-prior) mean={perimg_ref.mean()-perimg_prior.mean():.6f}")
    print("=" * 100)


if __name__ == "__main__":
    main()
