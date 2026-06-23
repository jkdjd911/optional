#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import json
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, MarigoldDepthPipeline


# ----------------------------
# I/O: .flo + mask
# ----------------------------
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
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


# ----------------------------
# RAFT/Middlebury flow viz
# ----------------------------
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


# ----------------------------
# Extra outputs: u/v/mag png
# ----------------------------
def save_signed_gray(path: str, x: np.ndarray, clip_percentile: float = 99.0):
    x = x.astype(np.float32)
    finite = np.isfinite(x)
    if finite.any():
        m = float(np.percentile(np.abs(x[finite]), clip_percentile))
    else:
        m = 1.0
    m = max(m, 1e-6)
    y = np.clip(x / m, -1, 1)
    y = (y * 0.5 + 0.5) * 255.0
    Image.fromarray(y.astype(np.uint8)).save(path)


def save_mag_gray(path: str, mag: np.ndarray, clip_percentile: float = 99.0):
    mag = mag.astype(np.float32)
    finite = np.isfinite(mag)
    if finite.any():
        hi = float(np.percentile(mag[finite], clip_percentile))
    else:
        hi = 1.0
    hi = max(hi, 1e-6)
    y = np.clip(mag / hi, 0, 1) * 255.0
    Image.fromarray(y.astype(np.uint8)).save(path)


def save_mag_color(path: str, mag: np.ndarray, clip_percentile: float = 99.0):
    # 轻量彩色：用 PIL 的伪彩（不引 matplotlib 依赖）
    mag = mag.astype(np.float32)
    finite = np.isfinite(mag)
    if finite.any():
        hi = float(np.percentile(mag[finite], clip_percentile))
    else:
        hi = 1.0
    hi = max(hi, 1e-6)
    v = np.clip(mag / hi, 0, 1)
    # 简单 colormap：紫->绿->黄（近似）
    r = np.clip(2.0*v - 0.2, 0, 1)
    g = np.clip(2.0*v, 0, 1)
    b = np.clip(1.2 - 2.0*v, 0, 1)
    img = np.stack([r, g, b], axis=-1)
    Image.fromarray((img * 255).astype(np.uint8)).save(path)


# ----------------------------
# Metrics
# ----------------------------
def compute_epe(flow_pred: np.ndarray, flow_gt: np.ndarray) -> float:
    du = (flow_pred[..., 0] - flow_gt[..., 0]).astype(np.float32)
    dv = (flow_pred[..., 1] - flow_gt[..., 1]).astype(np.float32)
    return float(np.mean(np.sqrt(du * du + dv * dv)))


def sample_points_from_gt(flow_gt: np.ndarray, k: int, seed: int) -> np.ndarray:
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


# ----------------------------
# Core: Marigold-DC style guidance (fixed sparse handling)
# ----------------------------
@torch.no_grad()
def get_empty_text_embedding(pipe: MarigoldDepthPipeline, device):
    if getattr(pipe, "empty_text_embedding", None) is None:
        text_inputs = pipe.tokenizer(
            "",
            padding="do_not_pad",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids.to(device)
        pipe.empty_text_embedding = pipe.text_encoder(text_input_ids)[0]  # [1,2,1024]
    return pipe.empty_text_embedding


def loss_l1l2(input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(input, target) + F.mse_loss(input, target)


def run_dc_guidance(
    pipe: MarigoldDepthPipeline,
    image_pil: Image.Image,
    sparse_metric: np.ndarray,
    num_inference_steps: int,
    ensemble_size: int,
    processing_resolution: int,
    seed: int,
) -> np.ndarray:
    """
    sparse_metric: np [H,W] with missing=0, valid points > 0
    returns: np [H,W] prediction (metric)
    """
    device = pipe._execution_device
    generator = torch.Generator(device=device).manual_seed(seed)

    if sparse_metric.ndim != 2:
        raise ValueError("sparse_metric must be [H,W]")
    if not np.isfinite(sparse_metric).all():
        raise ValueError("sparse_metric must not contain NaN/Inf (missing must be 0)")

    # preprocess image
    out = pipe.image_processor.preprocess(
        image_pil,
        processing_resolution=processing_resolution,
        device=device,
        dtype=pipe.dtype,
    )
    if isinstance(out, (tuple, list)):
        image_t, padding, original_resolution = out[0], out[1], out[2]
    else:
        raise RuntimeError("Unexpected preprocess return; expected (image, padding, original_resolution)")

    H0, W0 = original_resolution
    if sparse_metric.shape != (H0, W0):
        raise ValueError(f"sparse_metric shape {sparse_metric.shape} must match image original {(H0, W0)}")

    # sparse tensor + mask (IMPORTANT: missing=0, mask= >0)
    sparse_depth = torch.from_numpy(sparse_metric).to(device=device, dtype=torch.float32)[None, None]  # [1,1,H,W]
    sparse_mask = sparse_depth > 0

    if int(sparse_mask.sum().item()) == 0:
        raise ValueError("No valid sparse points (mask sum = 0). Make sure valid points > 0 and missing = 0.")

    # empty text
    empty_text = get_empty_text_embedding(pipe, device)

    # encode image + init depth latents
    with torch.no_grad():
        image_latent, pred_latent = pipe.prepare_latents(image_t, None, generator, ensemble_size, 1)

    # helpers
    def affine_to_metric(depth_affine: torch.Tensor, scale, shift, sparse_range, sparse_lower) -> torch.Tensor:
        # Eq(2): (scale^2)*range*d + (shift^2)*lower
        return (scale ** 2) * sparse_range * depth_affine + (shift ** 2) * sparse_lower

    def latent_to_metric(latent: torch.Tensor, scale, shift, sparse_range, sparse_lower) -> torch.Tensor:
        depth_affine = pipe.decode_prediction(latent)  # [E,1,PPH,PPW]
        pred = affine_to_metric(depth_affine, scale, shift, sparse_range, sparse_lower)
        pred = pipe.image_processor.unpad_image(pred, padding)  # [E,1,PH,PW]
        pred = pipe.image_processor.resize_antialias(pred, original_resolution, "bilinear", is_aa=False)  # [E,1,H,W]
        return pred

    pipe.scheduler.set_timesteps(num_inference_steps, device=device)

    ensemble_predictions = []
    for eidx in range(ensemble_size):
        current_image_latent = image_latent[eidx:eidx+1].detach()
        current_pred_latent = torch.nn.Parameter(pred_latent[eidx:eidx+1].detach())

        # reset learnable scale/shift PER RUN (IMPORTANT)
        scale = torch.nn.Parameter(torch.ones(1, device=device))
        shift = torch.nn.Parameter(torch.ones(1, device=device))

        # compute range/lower from sparse points (metric)
        sparse_vals = sparse_depth[sparse_mask]
        sparse_range = (sparse_vals.max() - sparse_vals.min()).item()
        sparse_lower = sparse_vals.min().item()

        optimizer = torch.optim.Adam(
            [{"params": [scale, shift], "lr": 0.005},
             {"params": [current_pred_latent], "lr": 0.05}]
        )

        # denoise + guidance
        for t in pipe.scheduler.timesteps:
            optimizer.zero_grad(set_to_none=True)

            batch_latent = torch.cat([current_image_latent, current_pred_latent], dim=1)  # [1,8,h,w]
            noise = pipe.unet(batch_latent, t, encoder_hidden_states=empty_text, return_dict=False)[0]  # [1,4,h,w]

            # pred_epsilon for grad scaling
            with torch.no_grad():
                alpha_prod_t = pipe.scheduler.alphas_cumprod[t]
                beta_prod_t = 1 - alpha_prod_t
                pred_epsilon = (alpha_prod_t**0.5) * noise + (beta_prod_t**0.5) * current_pred_latent

            step_out = pipe.scheduler.step(noise, t, current_pred_latent, generator=generator)
            pred_original = step_out.pred_original_sample

            current_metric = latent_to_metric(pred_original, scale, shift, sparse_range, sparse_lower)  # [1,1,H,W]
            loss = loss_l1l2(current_metric[sparse_mask], sparse_depth[sparse_mask])
            loss.backward()

            # gradient scaling (Marigold-DC trick)
            with torch.no_grad():
                pred_eps_norm = torch.linalg.norm(pred_epsilon).item()
                grad_norm = torch.linalg.norm(current_pred_latent.grad).item()
                sf = pred_eps_norm / max(grad_norm, 1e-8)
                current_pred_latent.grad *= sf

            optimizer.step()

            # normal diffusion update
            with torch.no_grad():
                current_pred_latent.data = pipe.scheduler.step(noise, t, current_pred_latent, generator=generator).prev_sample

        with torch.no_grad():
            final_pred = latent_to_metric(current_pred_latent.detach(), scale, shift, sparse_range, sparse_lower)  # [1,1,H,W]
            ensemble_predictions.append(final_pred)

    if ensemble_size > 1:
        ens = torch.cat(ensemble_predictions, dim=0)  # [E,1,H,W]
        pred = ens.median(dim=0, keepdim=True).values  # [1,1,H,W]
    else:
        pred = ensemble_predictions[0]  # [1,1,H,W]

    pred_np = pipe.image_processor.pt_to_numpy(pred)  # [1,H,W,1]
    return pred_np.squeeze()


# ----------------------------
# Main script: infer u/v + outputs
# ----------------------------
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
    ap.add_argument("--sample_k", type=int, default=200)
    ap.add_argument("--sample_seed", type=int, default=0)

    # "壳子"：默认 min+0.1；也可指定固定 offset
    ap.add_argument("--offset", type=float, default=None, help="If set, use fixed bias M=offset (valid-> x+M). Else use M=-min(valid)+0.1")

    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num_inference_steps", type=int, default=50)
    ap.add_argument("--processing_resolution", type=int, default=768)
    ap.add_argument("--ensemble_size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2024)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(args.device)
    dtype = torch.float32  # 稳定优先

    pipe = MarigoldDepthPipeline.from_pretrained(args.checkpoint, prediction_type="depth").to(device, dtype=dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")

    image = Image.open(args.rgb).convert("RGB")

    # prepare sparse flow + mask
    if args.mode == "sparse":
        if not args.sparse_flow or not args.mask:
            raise ValueError("--mode sparse requires --sparse_flow and --mask")
        flow_sparse = read_flo(args.sparse_flow)
        mask = read_mask(args.mask).astype(bool)
        flow_gt = read_flo(args.gt_flow) if (args.gt_flow and os.path.isfile(args.gt_flow)) else None
    else:
        if not args.gt_flow or not os.path.isfile(args.gt_flow):
            raise ValueError("--mode gtsample requires --gt_flow")
        flow_gt = read_flo(args.gt_flow)
        mask = sample_points_from_gt(flow_gt, args.sample_k, args.sample_seed)
        flow_sparse = flow_gt.copy()
        save_mask_png(os.path.join(args.out_dir, f"sample_mask_k{args.sample_k}.png"), mask)

    H, W, _ = flow_sparse.shape
    if mask.shape != (H, W):
        raise ValueError("mask shape mismatch")
    if mask.sum() == 0:
        raise ValueError("mask has no valid points")

    u = flow_sparse[..., 0].astype(np.float32)
    v = flow_sparse[..., 1].astype(np.float32)

    # sparse viz (original sparse)
    sparse_vis = flow_to_rgb(np.stack([np.where(mask, u, 0.0), np.where(mask, v, 0.0)], axis=-1).astype(np.float32))
    Image.fromarray(sparse_vis).save(os.path.join(args.out_dir, "sparse_flow_raft.png"))

    # ----------------------------
    # build pseudo-depth (missing=0, valid>0)
    # ----------------------------
    u_valid = u[mask]
    v_valid = v[mask]

    if args.offset is None:
        M_u = -float(u_valid.min()) + 0.1
        M_v = -float(v_valid.min()) + 0.1
    else:
        M_u = float(args.offset)
        M_v = float(args.offset)

    # metric guidance maps (missing=0 !!!)
    u_metric = np.zeros((H, W), dtype=np.float32)
    v_metric = np.zeros((H, W), dtype=np.float32)
    u_metric[mask] = u_valid + M_u
    v_metric[mask] = v_valid + M_v

    # ----------------------------
    # infer U
    # ----------------------------
    state_u = torch.load(args.unet_u, map_location="cpu")
    pipe.unet.load_state_dict(state_u, strict=True)

    u_hat_metric = run_dc_guidance(
        pipe=pipe,
        image_pil=image,
        sparse_metric=u_metric,
        num_inference_steps=args.num_inference_steps,
        ensemble_size=args.ensemble_size,
        processing_resolution=args.processing_resolution,
        seed=args.seed,
    )

    # infer V
    state_v = torch.load(args.unet_v, map_location="cpu")
    pipe.unet.load_state_dict(state_v, strict=True)

    v_hat_metric = run_dc_guidance(
        pipe=pipe,
        image_pil=image,
        sparse_metric=v_metric,
        num_inference_steps=args.num_inference_steps,
        ensemble_size=args.ensemble_size,
        processing_resolution=args.processing_resolution,
        seed=args.seed + 1,
    )

    # remove shell
    u_hat = u_hat_metric.astype(np.float32) - M_u
    v_hat = v_hat_metric.astype(np.float32) - M_v
    flow_hat = np.stack([u_hat, v_hat], axis=-1).astype(np.float32)

    # outputs
    np.save(os.path.join(args.out_dir, "u_pred.npy"), u_hat)
    np.save(os.path.join(args.out_dir, "v_pred.npy"), v_hat)
    np.save(os.path.join(args.out_dir, "flow_pred.npy"), flow_hat)

    mag = np.sqrt(u_hat * u_hat + v_hat * v_hat).astype(np.float32)
    np.save(os.path.join(args.out_dir, "mag.npy"), mag)

    Image.fromarray(flow_to_rgb(flow_hat)).save(os.path.join(args.out_dir, "pred_flow_raft.png"))
    save_signed_gray(os.path.join(args.out_dir, "u.png"), u_hat)
    save_signed_gray(os.path.join(args.out_dir, "v.png"), v_hat)
    save_mag_gray(os.path.join(args.out_dir, "mag.png"), mag)
    save_mag_color(os.path.join(args.out_dir, "mag_color.png"), mag)

    epe = None
    if flow_gt is not None:
        epe = compute_epe(flow_hat, flow_gt)
        with open(os.path.join(args.out_dir, "epe.txt"), "w", encoding="utf-8") as f:
            f.write(f"EPE_all: {epe:.6f}\n")
        Image.fromarray(flow_to_rgb(flow_gt)).save(os.path.join(args.out_dir, "gt_flow_raft.png"))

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
        "bias": {
            "offset_arg": args.offset,
            "M_u": float(M_u),
            "M_v": float(M_v),
            "u_valid_min": float(u_valid.min()),
            "v_valid_min": float(v_valid.min()),
        },
        "gt_flow": args.gt_flow,
        "sample_k": args.sample_k if args.mode == "gtsample" else None,
        "sample_seed": args.sample_seed if args.mode == "gtsample" else None,
        "EPE_all": epe,
        "outputs": [
            "sparse_flow_raft.png",
            "pred_flow_raft.png",
            "u.png", "v.png", "mag.png", "mag_color.png",
            "u_pred.npy", "v_pred.npy", "flow_pred.npy", "mag.npy",
            "gt_flow_raft.png" if flow_gt is not None else None,
            f"sample_mask_k{args.sample_k}.png" if args.mode == "gtsample" else None,
        ],
    }
    with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("[OK] saved to:", args.out_dir)


if __name__ == "__main__":
    main()
