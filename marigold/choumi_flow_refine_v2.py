#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
UNet dense flow refinement on FlyingChairs.

Your setup:
- Chairs images/GT:    --chairs_dir .../FlyingChairs_release/data
- Marigold prior flow: /media/disk2/wdh/piorflow/flow_uv
  Example prior file:  00001_img1.npy   (NOTE: includes "_img1" in filename)

This script will look for:
  img1: 00001_img1.ppm  -> prior: {prior_dir}/00001_img1.npy  (or .flo)

UNet input: [I1, I1 - warp(I2, prior), prior] => 3 + 3 + 2 = 8 ch
Output: refined = prior + delta
Loss: RAFT-style dense EPE (mean ||pred-gt|| over all pixels)

Train example:
  python train_unet_refine_chairs.py \
    --chairs_dir /media/disk1/wdh/FlyingChairs/FlyingChairs_release/data \
    --prior_dir /media/disk2/wdh/piorflow/flow_uv \
    --prior_ext npy \
    --out_dir /home/wdh/optional/marigold/ckpt_unet_refine \
    --batch_size 4 --workers 4 --lr 2e-4 --epochs 5 \
    --print_every 100 --save_every 5000 --amp

Inference example (single pair):
  python train_unet_refine_chairs.py --infer \
    --chairs_dir /media/disk1/wdh/FlyingChairs/FlyingChairs_release/data \
    --prior_dir /media/disk2/wdh/piorflow/flow_uv --prior_ext npy \
    --ckpt /home/wdh/optional/marigold/ckpt_unet_refine/ckpt_final_step_XXXXXXX.pth \
    --img1 /media/disk1/wdh/FlyingChairs/FlyingChairs_release/data/00001_img1.ppm \
    --img2 /media/disk1/wdh/FlyingChairs/FlyingChairs_release/data/00001_img2.ppm \
    --prior /media/disk2/wdh/piorflow/flow_uv/00001_img1.npy \
    --out_flow /home/wdh/optional/marigold/eval/00001_refined.npy \
    --device cuda --iters 1

Notes:
- --iters is kept for compatibility (UNet runs once; set --iters 1).
"""

import os
import glob
import time
import argparse
from typing import List, Tuple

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


def write_flow_any(path: str, flow_hw2: np.ndarray):
    ext = os.path.splitext(path)[1].lower()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if ext == ".npy":
        np.save(path, flow_hw2.astype(np.float32))
        return
    if ext == ".flo":
        # write Middlebury .flo
        flow = flow_hw2.astype(np.float32)
        H, W = flow.shape[:2]
        with open(path, "wb") as f:
            np.array([202021.25], np.float32).tofile(f)
            np.array([W], np.int32).tofile(f)
            np.array([H], np.int32).tofile(f)
            flow.tofile(f)
        return
    raise ValueError(f"Unsupported output flow ext: {ext} (use .npy or .flo)")


# ---------------------------
# Chairs triplets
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
    # Your naming: 00001_img1.npy (same stem as img1, just ext changes)
    stem = os.path.basename(img1_path).replace(".ppm", "")  # 00001_img1
    return os.path.join(prior_dir, f"{stem}.{prior_ext}")


# ---------------------------
# Warp: I2(x+flow)
# ---------------------------
def flow_warp(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """
    img:  (B,C,H,W) float
    flow: (B,2,H,W) pixels, (u,v)
    returns: warped img
    """
    B, C, H, W = img.shape
    device = img.device

    y, x = torch.meshgrid(
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing="ij"
    )
    grid = torch.stack((x, y), dim=0).float()  # (2,H,W)
    grid = grid.unsqueeze(0).expand(B, -1, -1, -1)  # (B,2,H,W)

    coords = grid + flow
    coords_x = 2.0 * (coords[:, 0] / (W - 1)) - 1.0
    coords_y = 2.0 * (coords[:, 1] / (H - 1)) - 1.0
    grid_norm = torch.stack((coords_x, coords_y), dim=-1)  # (B,H,W,2)

    return F.grid_sample(
        img, grid_norm,
        mode="bilinear",
        padding_mode="border",
        align_corners=True
    )


# ---------------------------
# Loss: RAFT-style dense EPE
# ---------------------------
def dense_epe(pred_flow: torch.Tensor, gt_flow: torch.Tensor) -> torch.Tensor:
    e = torch.norm(pred_flow - gt_flow, dim=1)  # (B,H,W)
    return e.mean()


# ---------------------------
# UNet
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
        self.conv = ConvBlock(in_ch, out_ch)
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x):
        x = self.conv(x)
        x_down = self.down(x)
        return x, x_down


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class FlowRefineUNet(nn.Module):
    """
    Input: concat([I1(3), I_diff(3), flow_prior(2)]) -> 8ch
    Output: delta_flow (2ch)
    """
    def __init__(self, in_ch=8, base=64):
        super().__init__()
        self.d1 = Down(in_ch, base)         # /2
        self.d2 = Down(base, base * 2)      # /4
        self.d3 = Down(base * 2, base * 4)  # /8
        self.d4 = Down(base * 4, base * 8)  # /16

        self.mid = ConvBlock(base * 8, base * 8)

        self.u3 = Up(base * 8, base * 4, base * 4)
        self.u2 = Up(base * 4, base * 2, base * 2)
        self.u1 = Up(base * 2, base, base)

        self.out = nn.Sequential(
            nn.Conv2d(base, base, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(base, 2, 1),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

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
class ChairsRefineDataset(Dataset):
    def __init__(self, chairs_dir: str, prior_dir: str, prior_ext: str):
        self.items = index_chairs(chairs_dir)
        if len(self.items) == 0:
            raise RuntimeError(f"No chairs triplets found under: {chairs_dir}")
        self.prior_dir = prior_dir
        self.prior_ext = prior_ext

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        p1, p2, pgt = self.items[idx]
        pprior = guess_prior_path_from_img1(p1, self.prior_dir, self.prior_ext)

        img1 = cv2.imread(p1, cv2.IMREAD_COLOR)
        img2 = cv2.imread(p2, cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            raise FileNotFoundError(f"Failed to read image: {p1} or {p2}")

        flow_gt = read_flo(pgt)  # (H,W,2)

        if not os.path.exists(pprior):
            raise FileNotFoundError(
                f"Prior flow not found: {pprior}\n"
                f"Expected naming: {os.path.basename(p1).replace('.ppm','')}.{self.prior_ext}"
            )
        flow_prior = read_flow_any(pprior)

        H, W = img1.shape[:2]
        if flow_gt.shape[:2] != (H, W):
            raise ValueError(f"GT flow shape mismatch: {flow_gt.shape} vs img {(H,W)} at {pgt}")
        if flow_prior.shape[:2] != (H, W):
            raise ValueError(f"Prior flow shape mismatch: {flow_prior.shape} vs img {(H,W)} at {pprior}")

        img1_t = torch.from_numpy(img1[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0
        img2_t = torch.from_numpy(img2[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0

        flow_gt_t = torch.from_numpy(flow_gt).float().permute(2, 0, 1)          # (2,H,W)
        flow_prior_t = torch.from_numpy(flow_prior).float().permute(2, 0, 1)    # (2,H,W)

        return {"img1": img1_t, "img2": img2_t, "flow_gt": flow_gt_t, "flow_prior": flow_prior_t, "path": p1}


def collate_fn(batch):
    out = {}
    for k in batch[0].keys():
        if k == "path":
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


# ---------------------------
# CKPT
# ---------------------------
def save_ckpt(out_dir: str, tag: str, model: nn.Module, opt: torch.optim.Optimizer, step: int, base: int):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tag}.pth")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "base": base}, path)
    return path


def load_ckpt(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    base = int(ckpt.get("base", 64))
    model = FlowRefineUNet(in_ch=8, base=base).to(device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    new_state = { (k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items() }
    model.load_state_dict(new_state, strict=True)
    model.eval()
    return model


# ---------------------------
# Inference helper
# ---------------------------
@torch.no_grad()
def run_infer(model: nn.Module, img1_path: str, img2_path: str, prior_path: str, device: torch.device):
    img1_bgr = cv2.imread(img1_path, cv2.IMREAD_COLOR)
    img2_bgr = cv2.imread(img2_path, cv2.IMREAD_COLOR)
    if img1_bgr is None or img2_bgr is None:
        raise FileNotFoundError(f"Failed to read: {img1_path} or {img2_path}")

    img1 = torch.from_numpy(img1_bgr[:, :, ::-1].copy()).float().permute(2, 0, 1)[None] / 255.0
    img2 = torch.from_numpy(img2_bgr[:, :, ::-1].copy()).float().permute(2, 0, 1)[None] / 255.0

    prior = read_flow_any(prior_path)  # (H,W,2)
    prior_t = torch.from_numpy(prior).float().permute(2, 0, 1)[None]  # (1,2,H,W)

    img1 = img1.to(device)
    img2 = img2.to(device)
    prior_t = prior_t.to(device)

    img2_warp = flow_warp(img2, prior_t)
    i_diff = img1 - img2_warp
    x = torch.cat([img1, i_diff, prior_t], dim=1)  # (1,8,H,W)

    delta = model(x)
    refined = prior_t + delta  # (1,2,H,W)
    refined_np = refined[0].permute(1, 2, 0).detach().float().cpu().numpy().astype(np.float32)  # (H,W,2)
    return refined_np


# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chairs_dir", required=True, help="FlyingChairs .../data")
    ap.add_argument("--prior_dir", required=True, help="Marigold dense prior dir, e.g. /media/disk2/wdh/piorflow/flow_uv")
    ap.add_argument("--prior_ext", default="npy", choices=["npy", "flo"])
    ap.add_argument("--out_dir", required=True)

    # train
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--steps_per_epoch", type=int, default=0, help="0 means full epoch")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--print_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--base", type=int, default=64, help="UNet base channels")

    # infer
    ap.add_argument("--infer", action="store_true", help="run inference (no training)")
    ap.add_argument("--ckpt", default="", help="checkpoint path for inference")
    ap.add_argument("--img1", default="", help="img1 path for inference")
    ap.add_argument("--img2", default="", help="img2 path for inference")
    ap.add_argument("--prior", default="", help="prior flow path for inference (.npy/.flo)")
    ap.add_argument("--out_flow", default="", help="output refined flow (.npy or .flo)")
    ap.add_argument("--iters", type=int, default=1, help="kept for compatibility; UNet runs once, use 1")
    ap.add_argument("--max_steps", type=int, default=120000, help="total training steps (step-based training)")
    ap.add_argument("--log_every", type=int, default=20, help="print every N steps")

    args = ap.parse_args()

    device = torch.device(args.device)

    # ---- inference mode ----
    if args.infer:
        if not args.ckpt or not args.img1 or not args.img2 or not args.prior or not args.out_flow:
            raise SystemExit("Infer needs: --ckpt --img1 --img2 --prior --out_flow")

        model = load_ckpt(args.ckpt, device)
        refined = run_infer(model, args.img1, args.img2, args.prior, device)
        write_flow_any(args.out_flow, refined)
        print(f"[INFER] wrote refined flow: {args.out_flow}  shape={refined.shape}")
        return

    # ---- training mode ----
    os.makedirs(args.out_dir, exist_ok=True)
    ds = ChairsRefineDataset(args.chairs_dir, args.prior_dir, args.prior_ext)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )

    model = FlowRefineUNet(in_ch=8, base=args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    global_step = 0
    t0 = time.time()

    # ---- step-based training ----
    model.train()
    it = iter(dl)
    global_step = 0
    t0 = time.time()

    while global_step < args.max_steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)

        global_step += 1

        img1 = batch["img1"].to(device, non_blocking=True)
        img2 = batch["img2"].to(device, non_blocking=True)
        flow_gt = batch["flow_gt"].to(device, non_blocking=True)
        flow_prior = batch["flow_prior"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(args.amp and device.type == "cuda")):
            img2_warp = flow_warp(img2, flow_prior)
            i_diff = img1 - img2_warp
            x = torch.cat([img1, i_diff, flow_prior], dim=1)  # (B,8,H,W)
            delta = model(x)
            flow_refined = flow_prior + delta
            loss = dense_epe(flow_refined, flow_gt)

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        if global_step % args.log_every == 0 or global_step == 1:
            dt = time.time() - t0
            ips = global_step / max(dt, 1e-6)
            print(
                f"[step {global_step:07d}/{args.max_steps}] "
                f"loss(EPE)={loss.item():.6f}  {ips:.2f} it/s",
                flush=True
            )

        if args.save_every > 0 and (global_step % args.save_every == 0):
            save_ckpt(args.out_dir, f"ckpt_step_{global_step:07d}", model, opt, global_step, base=args.base)

    # final
    save_ckpt(args.out_dir, f"ckpt_final_step_{global_step:07d}", model, opt, global_step, base=args.base)
    print(f"Done. out_dir={args.out_dir} total_steps={global_step}")


if __name__ == "__main__":
    main()
