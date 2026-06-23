#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import json
import numpy as np
from PIL import Image

import torch
from diffusers import DDIMScheduler

import matplotlib.pyplot as plt

from marigold_dc import MarigoldDepthCompletionPipeline


def read_flo(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, count=1)[0]
        if magic != 202021.25:
            raise ValueError(f"Invalid .flo file: {path}")
        w = np.fromfile(f, np.int32, count=1)[0]
        h = np.fromfile(f, np.int32, count=1)[0]
        data = np.fromfile(f, np.float32, count=2 * w * h)
    return data.reshape(h, w, 2).astype(np.float32)


def read_mask(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        m = np.load(path)
        if m.dtype != np.bool_:
            m = (m != 0)
        return m.astype(bool)
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    return (m != 0)


def save_mask_png(path: str, mask: np.ndarray):
    img = (mask.astype(np.uint8) * 255)
    Image.fromarray(img).save(path)


def make_colorwheel():
    RY, YG, GC, CB, BM, MR = 15, 6, 4, 11, 13, 6
    ncols = RY + YG + GC + CB + BM + MR
    cw = np.zeros((ncols, 3), dtype=np.uint8)
    col = 0
    cw[0:RY, 0] = 255
    cw[0:RY, 1] = np.floor(255 * np.arange(RY) / RY)
    col += RY
    cw[col:col+YG, 0] = 255 - np.floor(255 * np.arange(YG) / YG)
    cw[col:col+YG, 1] = 255
    col += YG
    cw[col:col+GC, 1] = 255
    cw[col:col+GC, 2] = np.floor(255 * np.arange(GC) / GC)
    col += GC
    cw[col:col+CB, 1] = 255 - np.floor(255 * np.arange(CB) / CB)
    cw[col:col+CB, 2] = 255
    col += CB
    cw[col:col+BM, 2] = 255
    cw[col:col+BM, 0] = np.floor(255 * np.arange(BM) / BM)
    col += BM
    cw[col:col+MR, 2] = 255 - np.floor(255 * np.arange(MR) / MR)
    cw[col:col+MR, 0] = 255
    return cw


def flow_to_rgb(flow_uv: np.ndarray) -> np.ndarray:
    u = flow_uv[..., 0].astype(np.float32)
    v = flow_uv[..., 1].astype(np.float32)
    nan_mask = ~np.isfinite(u) | ~np.isfinite(v)
    u[nan_mask] = 0
    v[nan_mask] = 0

    rad = np.sqrt(u*u + v*v)
    maxrad = float(np.percentile(rad, 99.0))
    maxrad = max(maxrad, 1e-6)
    u /= maxrad
    v /= maxrad
    rad = np.sqrt(u*u + v*v)

    a = np.arctan2(-v, -u) / np.pi
    cw = make_colorwheel().astype(np.float32)
    ncols = cw.shape[0]

    fk = (a + 1) / 2 * (ncols - 1)
    k0 = np.floor(fk).astype(np.int32)
    k1 = (k0 + 1) % ncols
    f = fk - k0

    img = np.zeros((u.shape[0], u.shape[1], 3), dtype=np.float32)
    for i in range(3):
        col0 = cw[k0, i] / 255.0
        col1 = cw[k1, i] / 255.0
        col = (1 - f) * col0 + f * col1
        col = np.where(rad <= 1, 1 - rad * (1 - col), col * 0.75)
        img[..., i] = col

    img[nan_mask] = 0
    return (img * 255.0).clip(0, 255).astype(np.uint8)

def save_gray_png(path: str, x: np.ndarray, clip_percentile: float = 99.0):
    """
    把单通道 float 图保存成 8-bit 灰度 png（用于 u/v/mag 可视化）
    使用分位数裁剪，避免极值把图压黑。
    """
    x = x.astype(np.float32)
    finite = np.isfinite(x)
    if finite.any():
        hi = float(np.percentile(np.abs(x[finite]), clip_percentile))
    else:
        hi = 1.0
    hi = max(hi, 1e-6)
    y = np.clip(x / hi, -1, 1)

    # 这里用“带符号”显示：负->黑，0->灰，正->白
    y = (y * 0.5 + 0.5) * 255.0
    Image.fromarray(y.astype(np.uint8)).save(path)


def save_mag_gray_png(path: str, mag: np.ndarray, clip_percentile: float = 99.0):
    """
    幅值图保存为灰度：0->黑，较大->白
    """
    mag = mag.astype(np.float32)
    finite = np.isfinite(mag)
    if finite.any():
        hi = float(np.percentile(mag[finite], clip_percentile))
    else:
        hi = 1.0
    hi = max(hi, 1e-6)
    y = np.clip(mag / hi, 0, 1) * 255.0
    Image.fromarray(y.astype(np.uint8)).save(path)


def save_mag_color_png(path: str, mag: np.ndarray, clip_percentile: float = 99.0):
    """
    幅值图彩色可视化（matplotlib 默认 colormap）
    """
    mag = mag.astype(np.float32)
    finite = np.isfinite(mag)
    if finite.any():
        hi = float(np.percentile(mag[finite], clip_percentile))
    else:
        hi = 1.0
    hi = max(hi, 1e-6)
    vis = np.clip(mag / hi, 0, 1)

    plt.figure()
    plt.imshow(vis)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close()


def compute_epe(flow_pred: np.ndarray, flow_gt: np.ndarray) -> float:
    du = (flow_pred[..., 0] - flow_gt[..., 0]).astype(np.float32)
    dv = (flow_pred[..., 1] - flow_gt[..., 1]).astype(np.float32)
    return float(np.mean(np.sqrt(du*du + dv*dv)))


def sample_points_from_gt(flow_gt: np.ndarray, k: int, seed: int) -> np.ndarray:
    """
    returns mask bool [H,W] with exactly k True points (or fewer if H*W < k)
    """
    H, W, _ = flow_gt.shape
    total = H * W
    k = min(k, total)
    rng = np.random.default_rng(seed)
    idx = rng.choice(total, size=k, replace=False)
    mask = np.zeros((H, W), dtype=bool)
    ys = idx // W
    xs = idx % W
    mask[ys, xs] = True
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["sparse", "gtsample"])

    ap.add_argument("--rgb", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--checkpoint", required=True)

    ap.add_argument("--unet_u", required=True)
    ap.add_argument("--unet_v", required=True)

    # sparse mode
    ap.add_argument("--sparse_flow", default=None)
    ap.add_argument("--mask", default=None)

    # gtsample mode
    ap.add_argument("--gt_flow", default=None)
    ap.add_argument("--sample_k", type=int, default=500)
    ap.add_argument("--sample_seed", type=int, default=0)

    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num_inference_steps", type=int, default=50)
    ap.add_argument("--processing_resolution", type=int, default=768)
    ap.add_argument("--ensemble_size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2024)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(args.device)
    dtype = torch.float32  # 推理也先用 float32 稳定

    # Load pipeline (Marigold-DC)
    pipe = MarigoldDepthCompletionPipeline.from_pretrained(
        args.checkpoint, prediction_type="depth"
    ).to(device, dtype=dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")

    image = Image.open(args.rgb).convert("RGB")

    # Prepare sparse observation (flow + mask)
    if args.mode == "sparse":
        if not args.sparse_flow or not args.mask:
            raise ValueError("--mode sparse requires --sparse_flow and --mask")
        flow_sparse = read_flo(args.sparse_flow)
        mask = read_mask(args.mask).astype(bool)

        # optional gt for EPE
        flow_gt = read_flo(args.gt_flow) if (args.gt_flow and os.path.isfile(args.gt_flow)) else None

    else:
        if not args.gt_flow or not os.path.isfile(args.gt_flow):
            raise ValueError("--mode gtsample requires --gt_flow")
        flow_gt = read_flo(args.gt_flow)
        mask = sample_points_from_gt(flow_gt, args.sample_k, args.sample_seed)
        flow_sparse = flow_gt.copy()

        # save sampled mask visualization
        save_mask_png(os.path.join(args.out_dir, f"sample_mask_k{args.sample_k}.png"), mask)

    H, W, _ = flow_sparse.shape
    if mask.shape != (H, W):
        raise ValueError("mask shape mismatch")

    u = flow_sparse[..., 0].astype(np.float32)
    v = flow_sparse[..., 1].astype(np.float32)

    if mask.sum() == 0:
        raise ValueError("mask has no valid points")

    # ------------------------------------------------------------
    # 壳子：M = -min(sparse)+0.1（按你“min+0.1”版本）
    # ------------------------------------------------------------
    u_min = float(np.min(u[mask]))
    v_min = float(np.min(v[mask]))
    M_u = -u_min + 0.1
    M_v = -v_min + 0.1

    u_b = np.full((H, W), np.nan, dtype=np.float32)
    v_b = np.full((H, W), np.nan, dtype=np.float32)
    u_b[mask] = u[mask] + M_u
    v_b[mask] = v[mask] + M_v

    # Save sparse visualization
    sparse_vis = flow_to_rgb(np.stack([np.where(mask, u, 0.0), np.where(mask, v, 0.0)], axis=-1).astype(np.float32))
    Image.fromarray(sparse_vis).save(os.path.join(args.out_dir, "sparse_flow_raft.png"))

    # ------------------------------------------------------------
    # 推理：分别加载 u/v 的 UNet 权重（你训练出来的）
    # ------------------------------------------------------------
    # U
    state_u = torch.load(args.unet_u, map_location="cpu")
    pipe.unet.load_state_dict(state_u, strict=True)
    u_hat_b = pipe(
        image=image,
        sparse_depth=u_b,
        num_inference_steps=args.num_inference_steps,
        processing_resolution=args.processing_resolution,
        ensemble_size=args.ensemble_size,
        seed=args.seed,
    )

    # V
    state_v = torch.load(args.unet_v, map_location="cpu")
    pipe.unet.load_state_dict(state_v, strict=True)
    v_hat_b = pipe(
        image=image,
        sparse_depth=v_b,
        num_inference_steps=args.num_inference_steps,
        processing_resolution=args.processing_resolution,
        ensemble_size=args.ensemble_size,
        seed=args.seed + 1,
    )

    # 去壳子回 flow 域
    u_hat = u_hat_b.astype(np.float32) - M_u
    v_hat = v_hat_b.astype(np.float32) - M_v
    flow_hat = np.stack([u_hat, v_hat], axis=-1).astype(np.float32)

    # Save outputs
    np.save(os.path.join(args.out_dir, "u_pred.npy"), u_hat)
    np.save(os.path.join(args.out_dir, "v_pred.npy"), v_hat)
    np.save(os.path.join(args.out_dir, "flow_pred.npy"), flow_hat)

    mag = np.sqrt(u_hat*u_hat + v_hat*v_hat).astype(np.float32)
    np.save(os.path.join(args.out_dir, "mag.npy"), mag)

    Image.fromarray(flow_to_rgb(flow_hat)).save(os.path.join(args.out_dir, "pred_flow_raft.png"))

    # 额外输出：u/v/mag 的可视化 png
    save_gray_png(os.path.join(args.out_dir, "u.png"), u_hat)  # 带符号灰度：负黑 正白
    save_gray_png(os.path.join(args.out_dir, "v.png"), v_hat)
    save_mag_gray_png(os.path.join(args.out_dir, "mag.png"), mag)  # 幅值灰度
    save_mag_color_png(os.path.join(args.out_dir, "mag_color.png"), mag)  # 幅值彩色

    # EPE (if gt available)
    epe = None
    if flow_gt is not None:
        epe = compute_epe(flow_hat, flow_gt)
        with open(os.path.join(args.out_dir, "epe.txt"), "w", encoding="utf-8") as f:
            f.write(f"EPE_all: {epe:.6f}\n")

        # also save gt visualization
        Image.fromarray(flow_to_rgb(flow_gt)).save(os.path.join(args.out_dir, "gt_flow_raft.png"))

    # Save report
    report = {
        "mode": args.mode,
        "rgb": args.rgb,
        "checkpoint": args.checkpoint,
        "unet_u": args.unet_u,
        "unet_v": args.unet_v,
        "num_inference_steps": args.num_inference_steps,
        "processing_resolution": args.processing_resolution,
        "ensemble_size": args.ensemble_size,
        "seed": args.seed,
        "bias": {"u_min": u_min, "v_min": v_min, "M_u": M_u, "M_v": M_v},
        "gt_flow": args.gt_flow,
        "sample_k": args.sample_k if args.mode == "gtsample" else None,
        "sample_seed": args.sample_seed if args.mode == "gtsample" else None,
        "EPE_all": epe,
        "outputs": [
            "sparse_flow_raft.png",
            "pred_flow_raft.png",
            "gt_flow_raft.png" if flow_gt is not None else None,
            "sample_mask_k*.png" if args.mode == "gtsample" else None,
            "u_pred.npy", "v_pred.npy", "flow_pred.npy", "mag.npy",
        ],
    }
    with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("[OK] saved to:", args.out_dir)


if __name__ == "__main__":
    main()
