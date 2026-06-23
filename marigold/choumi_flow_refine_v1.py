#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
UNet flow refinement - V1 (NO MASK version)

Inputs:
  - image1 (I1)         : (3,H,W)
  - image2 (I2)         : (3,H,W)
  - dense prior flow    : (2,H,W)  (.npy or .flo)
UNet input: concat([I1, I2, flow_prior]) => 3+3+2 = 8 channels
Output: delta_flow (2)
Refined: flow_refined = flow_prior + delta_flow
Loss: RAFT-style dense EPE vs GT dense flow (.flo in Chairs)

Chairs naming:
- img1: 00001_img1.ppm
- img2: 00001_img2.ppm
- gt  : 00001_flow.flo
Prior naming options:
- stem (default): 00001_img1.ppm -> 00001_img1.{npy|flo}
- base         : 00001_img1.ppm -> 00001.{npy|flo}

Train (step-based):
  python train_unet_refine_chairs_v1_nomask.py \
    --chairs_dir /media/disk1/wdh/FlyingChairs/FlyingChairs_release/data \
    --prior_dir /media/disk2/wdh/piorflow/flow_uv \
    --prior_ext npy \
    --prior_naming stem \
    --out_dir /home/wdh/optional/marigold/ckpt_unet_refine_v1_nomask \
    --batch_size 4 --workers 8 --lr 2e-4 --weight_decay 1e-4 \
    --base 64 --max_steps 120000 --log_every 20 --save_every 5000 --amp --device cuda

Infer (single pair):
  python train_unet_refine_chairs_v1_nomask.py --infer \
    --ckpt /home/wdh/optional/marigold/ckpt_unet_refine_v1_nomask/ckpt_final_step_120000.pth \
    --img1 /media/disk1/wdh/FlyingChairs/FlyingChairs_release/data/00001_img1.ppm \
    --img2 /media/disk1/wdh/FlyingChairs/FlyingChairs_release/data/00001_img2.ppm \
    --prior /media/disk2/wdh/piorflow/flow_uv/00001_img1.npy \
    --out_flow /home/wdh/optional/marigold/eval_v1_nomask/00001_refined.npy \
    --device cuda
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
# Chairs index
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


def guess_prior_path(img1_path: str, prior_dir: str, prior_ext: str, prior_naming: str) -> str:
    """
    prior_naming:
      - stem: 00001_img1.ppm -> 00001_img1.{ext}
      - base: 00001_img1.ppm -> 00001.{ext}
    """
    fname = os.path.basename(img1_path)
    if prior_naming == "stem":
        stem = fname.replace(".ppm", "")  # 00001_img1
    elif prior_naming == "base":
        stem = fname.replace("_img1.ppm", "")  # 00001
    else:
        raise ValueError("--prior_naming must be 'stem' or 'base'")
    return os.path.join(prior_dir, f"{stem}.{prior_ext}")


# ---------------------------
# Loss: dense EPE (RAFT-style)
# ---------------------------
def dense_epe(pred_flow: torch.Tensor, gt_flow: torch.Tensor) -> torch.Tensor:
    return torch.norm(pred_flow - gt_flow, dim=1).mean()


# ---------------------------
# UNet (8ch input)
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

class FlowRefineUNetV1NoMask(nn.Module):
    """
    Input: [I1(3), I2(3), prior(2)] => 8 channels
    Output: delta_flow (2)
    """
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
class ChairsV1NoMaskDataset(Dataset):
    def __init__(self, chairs_dir: str, prior_dir: str, prior_ext: str, prior_naming: str):
        self.items = index_chairs(chairs_dir)
        if len(self.items) == 0:
            raise RuntimeError(f"No chairs triplets found under: {chairs_dir}")
        self.prior_dir = prior_dir
        self.prior_ext = prior_ext
        self.prior_naming = prior_naming

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        p1, p2, pgt = self.items[idx]
        pprior = guess_prior_path(p1, self.prior_dir, self.prior_ext, self.prior_naming)

        img1 = cv2.imread(p1, cv2.IMREAD_COLOR)
        img2 = cv2.imread(p2, cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            raise FileNotFoundError(f"Failed to read image: {p1} or {p2}")

        flow_gt = read_flo(pgt)
        if not os.path.exists(pprior):
            raise FileNotFoundError(f"Prior flow not found: {pprior}")

        flow_prior = read_flow_any(pprior)

        H, W = img1.shape[:2]
        if flow_gt.shape[:2] != (H, W):
            raise ValueError(f"GT flow shape mismatch: {flow_gt.shape} vs img {(H,W)} at {pgt}")
        if flow_prior.shape[:2] != (H, W):
            raise ValueError(f"Prior flow shape mismatch: {flow_prior.shape} vs img {(H,W)} at {pprior}")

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
# CKPT
# ---------------------------
def save_ckpt(out_dir: str, tag: str, model: nn.Module, opt: torch.optim.Optimizer, step: int, base: int):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tag}.pth")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "base": base}, path)
    return path


def load_model(ckpt_path: str, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    base = int(ckpt.get("base", 64)) if isinstance(ckpt, dict) else 64
    model = FlowRefineUNetV1NoMask(in_ch=8, base=base).to(device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state = { (k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items() }
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# ---------------------------
# Inference
# ---------------------------
@torch.no_grad()
def infer_one(model: nn.Module, img1_path: str, img2_path: str, prior_path: str, device: torch.device) -> np.ndarray:
    img1_bgr = cv2.imread(img1_path, cv2.IMREAD_COLOR)
    img2_bgr = cv2.imread(img2_path, cv2.IMREAD_COLOR)
    if img1_bgr is None or img2_bgr is None:
        raise FileNotFoundError(f"Failed to read: {img1_path} or {img2_path}")

    prior = read_flow_any(prior_path)

    H, W = img1_bgr.shape[:2]
    if prior.shape[:2] != (H, W):
        raise ValueError(f"Prior shape mismatch: {prior.shape} vs {(H,W)}")

    img1 = torch.from_numpy(img1_bgr[:, :, ::-1].copy()).float().permute(2, 0, 1)[None] / 255.0
    img2 = torch.from_numpy(img2_bgr[:, :, ::-1].copy()).float().permute(2, 0, 1)[None] / 255.0
    prior_t = torch.from_numpy(prior).float().permute(2, 0, 1)[None]

    img1 = img1.to(device); img2 = img2.to(device); prior_t = prior_t.to(device)
    x = torch.cat([img1, img2, prior_t], dim=1)  # (1,8,H,W)
    delta = model(x)
    refined = prior_t + delta
    return refined[0].permute(1, 2, 0).detach().float().cpu().numpy().astype(np.float32)


# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--chairs_dir", required=True)
    ap.add_argument("--prior_dir", required=True)
    ap.add_argument("--prior_ext", default="npy", choices=["npy", "flo"])
    ap.add_argument("--prior_naming", default="stem", choices=["stem", "base"])
    ap.add_argument("--out_dir", required=True)

    # step-based training
    ap.add_argument("--max_steps", type=int, default=120000)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")

    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--base", type=int, default=64)

    # inference
    ap.add_argument("--infer", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--img1", default="")
    ap.add_argument("--img2", default="")
    ap.add_argument("--prior", default="")
    ap.add_argument("--out_flow", default="")

    args = ap.parse_args()
    device = torch.device(args.device)

    if args.infer:
        if not (args.ckpt and args.img1 and args.img2 and args.prior and args.out_flow):
            raise SystemExit("Infer needs: --ckpt --img1 --img2 --prior --out_flow")
        model = load_model(args.ckpt, device)
        refined = infer_one(model, args.img1, args.img2, args.prior, device)
        write_flow_any(args.out_flow, refined)
        print(f"[INFER] wrote {args.out_flow} shape={refined.shape}")
        return

    os.makedirs(args.out_dir, exist_ok=True)

    ds = ChairsV1NoMaskDataset(
        chairs_dir=args.chairs_dir,
        prior_dir=args.prior_dir,
        prior_ext=args.prior_ext,
        prior_naming=args.prior_naming,
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=(args.workers > 0),
        prefetch_factor=4,
    )

    torch.backends.cudnn.benchmark = True

    model = FlowRefineUNetV1NoMask(in_ch=8, base=args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    it = iter(dl)
    global_step = 0
    t0 = time.time()

    model.train()
    while global_step < args.max_steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)

        global_step += 1

        img1 = batch["img1"].to(device, non_blocking=True)
        img2 = batch["img2"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        prior = batch["prior"].to(device, non_blocking=True)

        x = torch.cat([img1, img2, prior], dim=1)  # (B,8,H,W)

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(args.amp and device.type == "cuda")):
            delta = model(x)
            refined = prior + delta
            loss = dense_epe(refined, gt)

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        if global_step % args.log_every == 0 or global_step == 1:
            dt = time.time() - t0
            ips = global_step / max(dt, 1e-6)
            print(f"[step {global_step:07d}/{args.max_steps}] loss(EPE)={loss.item():.6f}  {ips:.2f} it/s", flush=True)

        if args.save_every > 0 and global_step % args.save_every == 0:
            save_ckpt(args.out_dir, f"ckpt_step_{global_step:07d}", model, opt, global_step, base=args.base)

    save_ckpt(args.out_dir, f"ckpt_final_step_{global_step:07d}", model, opt, global_step, base=args.base)
    print(f"Done. out_dir={args.out_dir} total_steps={global_step}")


if __name__ == "__main__":
    main()
