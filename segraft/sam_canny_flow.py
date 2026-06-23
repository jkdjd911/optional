#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sparse optical flow with SAM attention + Canny edge gating + forward-backward consistency.
加速版：先 Canny，再 SAM；在特征分辨率做门控与 argmax；批量查询；CUDA 下自动 AMP。

Outputs:
  <out_dir>/{id}_sparse_flow.flo
  <out_dir>/{id}_mask.png
  (optional) <out_dir>/debug/*
"""

import os, sys, re, glob, math, argparse
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from PIL import Image
from tqdm import tqdm

# ================== SAM2 imports（按你的机器路径） ==================
try:
    from segment_anything.sam2.build_sam import build_sam2
    from segment_anything.sam2.sam2_image_predictor import SAM2ImagePredictor
except ModuleNotFoundError:
    # 若你的 sam2 与 segment_anything 并列，请把仓库根加到 PYTHONPATH
    sys.path.insert(0, "/home/wdh/optional/segraft")
    from segment_anything.sam2.build_sam import build_sam2
    from segment_anything.sam2.sam2_image_predictor import SAM2ImagePredictor

DEFAULT_SAM_CFG_PATH = "configs/sam2.1/sam2.1_hiera_l.yaml"
DEFAULT_SAM_CKPT     = "/home/wdh/optional/segraft/segment_anything/checkpoints/sam2.1_hiera_large.pt"


# ================== IO utils ==================
def set_seed(seed=3):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def read_image_rgb(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)

def write_flo(filename: str, flow: np.ndarray):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    magic = 202021.25
    h, w = flow.shape[:2]
    with open(filename, 'wb') as f:
        np.array([magic], dtype=np.float32).tofile(f)
        np.array([w], dtype=np.int32).tofile(f)
        np.array([h], dtype=np.int32).tofile(f)
        flow.astype(np.float32).tofile(f)

def flow_to_color(flow: np.ndarray, clip_flow: Optional[float] = None) -> np.ndarray:
    u = flow[..., 0].astype(np.float32).copy()
    v = flow[..., 1].astype(np.float32).copy()
    if clip_flow is not None and clip_flow > 0:
        mag = np.sqrt(u*u + v*v) + 1e-6
        scale = np.minimum(1.0, clip_flow / mag)
        u *= scale; v *= scale
    mag = np.sqrt(u*u + v*v)
    ang = np.arctan2(v, u)
    hsv = np.zeros((*flow.shape[:2], 3), dtype=np.float32)
    hsv[..., 0] = (ang + np.pi) / (2*np.pi) * 180.0
    hsv[..., 1] = 1.0
    denom = np.percentile(mag, 99.0) + 1e-6
    hsv[..., 2] = np.clip(mag / denom, 0, 1)
    bgr = cv2.cvtColor((hsv*255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    return bgr


# ================== Canny module ==================
def auto_canny_thresholds(gray: np.ndarray, sigma_low=0.66, sigma_high=1.33) -> Tuple[int, int]:
    med = float(np.median(gray))
    low = int(max(0, (1.0 - sigma_low) * med))
    high = int(min(255, (1.0 + sigma_high) * med))
    if low >= high:
        low = max(0, high - 1)
    return low, high

def build_edge_mask(
    img_rgb: np.ndarray,
    use_auto: bool = True,
    canny_low: int = 50,
    canny_high: int = 150,
    gaussian_ksize: int = 5,
    min_component: int = 16,
    dilate_radius: int = 1,
) -> np.ndarray:
    """返回 uint8 二值掩码（0/255），仅保留足够大的 Canny 边缘并可选膨胀。"""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    if gaussian_ksize > 0 and gaussian_ksize % 2 == 1:
        gray = cv2.GaussianBlur(gray, (gaussian_ksize, gaussian_ksize), 0)
    if use_auto:
        low, high = auto_canny_thresholds(gray)
    else:
        low, high = canny_low, canny_high
    edges = cv2.Canny(gray, low, high)
    bw = (edges > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = np.zeros_like(bw, dtype=np.uint8)
    for lab in range(1, num):
        if stats[lab, cv2.CC_STAT_AREA] >= min_component:
            keep[labels == lab] = 1
    mask = (keep * 255).astype(np.uint8)
    if dilate_radius > 0:
        k = 2 * dilate_radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


# ================== utils: coord map ==================
def img2feat_xy(x_img: np.ndarray, y_img: np.ndarray, w: int, h: int, Wf: int, Hf: int) -> Tuple[np.ndarray, np.ndarray]:
    """像素坐标 -> 特征网格坐标（整数格）"""
    xf = np.clip((x_img / w * Wf).astype(np.int64), 0, Wf - 1)
    yf = np.clip((y_img / h * Hf).astype(np.int64), 0, Hf - 1)
    return xf, yf

def feat2img_xy(xf: np.ndarray, yf: np.ndarray, w: int, h: int, Wf: int, Hf: int) -> Tuple[np.ndarray, np.ndarray]:
    """特征网格 -> 像素坐标（近似中心对齐回投影）"""
    x = np.rint((xf + 0.5) / Wf * w - 0.5).astype(np.int64)
    y = np.rint((yf + 0.5) / Hf * h - 0.5).astype(np.int64)
    x = np.clip(x, 0, w - 1); y = np.clip(y, 0, h - 1)
    return x, y


# ================== dataset helpers ==================
def list_pairs_flyingchairs(root: str) -> List[Tuple[str, str]]:
    data_dir = Path(root) / "data"
    img1_files = sorted(glob.glob(str(data_dir / "*_img1.*")))
    pairs = []
    for p1 in img1_files:
        p2 = p1.replace("_img1.", "_img2.")
        if os.path.exists(p2):
            pairs.append((p1, p2))
    return pairs

def list_pairs_sintel(root: str, pass_name="clean", split="Training") -> List[Tuple[str, str]]:
    base = Path(root) / split / pass_name
    seqs = sorted([d for d in base.iterdir() if d.is_dir()])
    pairs = []
    for seq in seqs:
        frames = sorted(glob.glob(str(seq / "*.png")))
        for i in range(len(frames) - 1):
            pairs.append((frames[i], frames[i + 1]))
    return pairs


# ================== core ==================
@torch.no_grad()
def process_pair(
    img0_path: str, img1_path: str,
    predictor: SAM2ImagePredictor,
    device: torch.device,
    feat_level: int,
    attn_thresh: float,
    fb_tol: float,
    sample_stride: int,
    canny_cfg: dict,
    out_dir: str,
    save_debug: bool = False,
    batch_q: int = 2048,      # 每批查询点个数（根据显存可调）
):
    os.makedirs(out_dir, exist_ok=True)

    # ---- 读图 ----
    img0 = read_image_rgb(img0_path)   # RGB
    img1 = read_image_rgb(img1_path)
    h, w = img0.shape[:2]
    flow = np.zeros((h, w, 2), dtype=np.float32)
    valid_mask = np.zeros((h, w), dtype=np.uint8)

    # ---- 先做 Canny（两个帧）----
    mask0 = build_edge_mask(img0, **canny_cfg)   # 0/255
    mask1 = build_edge_mask(img1, **canny_cfg)

    # 仅在 img0 的边缘像素上发起匹配（尊重 sample_stride）
    ys, xs = np.where(mask0 > 0)
    if sample_stride > 1:
        keep = (ys % sample_stride == 0) & (xs % sample_stride == 0)
        ys, xs = ys[keep], xs[keep]
    num_q = ys.size
    if num_q == 0:
        # 保存空结果
        base = re.sub(r'_img1$', '', Path(img0_path).stem)
        write_flo(os.path.join(out_dir, f"{base}_sparse_flow.flo"), flow)
        cv2.imwrite(os.path.join(out_dir, f"{base}_mask.png"), valid_mask)
        print(f"[SKIP] {base} no src edge pixels")
        return

    # ---- SAM 特征（仅各 set 一次）----
    with autocast(enabled=(device.type == 'cuda')):
        predictor.set_image(img0)
        feats0 = [predictor.get_image_embedding()] + predictor._features["high_res_feats"]
        predictor.set_image(img1)
        feats1 = [predictor.get_image_embedding()] + predictor._features["high_res_feats"]

    feats0 = [f.to(device) for f in feats0]
    feats1 = [f.to(device) for f in feats1]
    qfeat = feats0[feat_level]  # [1,C,Hf,Wf]
    kfeat = feats1[feat_level]  # [1,C,Hf,Wf]
    _, C, Hf, Wf = qfeat.shape

    # ---- 将 mask 下采样到特征分辨率（一次性），放到 device ----
    mask0_f = cv2.resize(mask0, (Wf, Hf), interpolation=cv2.INTER_NEAREST) > 0
    mask1_f = cv2.resize(mask1, (Wf, Hf), interpolation=cv2.INTER_NEAREST) > 0
    mask0_f_t = torch.from_numpy(mask0_f).to(device)
    mask1_f_t = torch.from_numpy(mask1_f).to(device)

    # ---- 预展开特征，方便批量矩阵乘 ----
    # q_flat: [HfWf, C], k_flat_T: [C, HfWf]
    q_flat = qfeat[0].reshape(C, Hf * Wf).permute(1, 0).contiguous().to(device)
    k_flat_T = kfeat[0].reshape(C, Hf * Wf).contiguous().to(device)

    # ---- 源点像素 -> 特征网格坐标 ----
    xf, yf = img2feat_xy(xs, ys, w, h, Wf, Hf)  # np.int64
    src_idx_flat = (yf * Wf + xf).astype(np.int64)  # [N]

    # ---- 进度条（像素级）----
    pbar = tqdm(total=num_q, desc=f"Pts({Path(img0_path).name})", unit="px", leave=False, dynamic_ncols=True)

    # ---- 批量前向 & 反向 ----
    pos = 0
    while pos < num_q:
        Q = min(batch_q, num_q - pos)
        idx = src_idx_flat[pos:pos+Q]                              # [Q]
        x_src = xs[pos:pos+Q]; y_src = ys[pos:pos+Q]               # 像素坐标备份

        with autocast(enabled=(device.type == 'cuda')):
            # -------- Forward: img0 -> img1 （在特征网格上）--------
            q_vecs = q_flat[idx]                                   # [Q, C]
            score = (q_vecs @ k_flat_T).view(Q, Hf, Wf)            # [Q,Hf,Wf]
            # softmax + min-max 归一化（逐 query）
            score = torch.softmax(score.view(Q, -1), dim=1).view(Q, Hf, Wf)
            s_min = score.amin(dim=(1,2), keepdim=True)
            s_max = score.amax(dim=(1,2), keepdim=True)
            score = (score - s_min) / (s_max - s_min + 1e-8)

            # 目标门控（mask1_f）+ 阈值
            cand = (score >= attn_thresh) & mask1_f_t.bool().expand(Q, -1, -1)
            has_cand = cand.view(Q, -1).any(dim=1)                 # [Q]
            # 用乘法做 masked-argmax
            prod = score * mask1_f_t.float().expand(Q, -1, -1)
            flat_f = torch.argmax(prod.view(Q, -1), dim=1)         # [Q]
            tgt_yf = (flat_f // Wf)
            tgt_xf = (flat_f %  Wf)

            # -------- Backward: img1 -> img0 （仅对 has_cand 的做）--------
            valid_ids = torch.nonzero(has_cand, as_tuple=False).squeeze(1)
            num_v = valid_ids.numel()
            if num_v > 0:
                # 取反向 query 向量
                idx_t = (tgt_yf[valid_ids] * Wf + tgt_xf[valid_ids]).long()  # [Qv]
                k_vecs = k_flat_T.permute(1,0)[idx_t]                        # [Qv, C]
                bscore = (k_vecs @ q_flat.T).view(num_v, Hf, Wf)             # [Qv,Hf,Wf]
                bscore = torch.softmax(bscore.view(num_v, -1), dim=1).view(num_v, Hf, Wf)
                b_min = bscore.amin(dim=(1,2), keepdim=True)
                b_max = bscore.amax(dim=(1,2), keepdim=True)
                bscore = (bscore - b_min) / (b_max - b_min + 1e-8)

                rcand = (bscore >= attn_thresh) & mask0_f_t.bool().expand(num_v, -1, -1)
                rprod = bscore * mask0_f_t.float().expand(num_v, -1, -1)
                rflat = torch.argmax(rprod.view(num_v, -1), dim=1)
                rev_yf = (rflat // Wf).detach().cpu().numpy()
                rev_xf = (rflat %  Wf).detach().cpu().numpy()

                # 映射回像素坐标
                tgt_x = feat2img_xy(tgt_xf[valid_ids].detach().cpu().numpy(), tgt_yf[valid_ids].detach().cpu().numpy(),
                                    w, h, Wf, Hf)[0]
                tgt_y = feat2img_xy(tgt_xf[valid_ids].detach().cpu().numpy(), tgt_yf[valid_ids].detach().cpu().numpy(),
                                    w, h, Wf, Hf)[1]
                rev_x = feat2img_xy(rev_xf, rev_yf, w, h, Wf, Hf)[0]
                rev_y = feat2img_xy(rev_xf, rev_yf, w, h, Wf, Hf)[1]

                # 源像素
                x0 = x_src[valid_ids.detach().cpu().numpy()]
                y0 = y_src[valid_ids.detach().cpu().numpy()]

                # FB 一致性
                dx = (rev_x - x0).astype(np.float32)
                dy = (rev_y - y0).astype(np.float32)
                ok = (dx*dx + dy*dy) <= (fb_tol * fb_tol)

                # 写入通过的
                if np.any(ok):
                    y_ok = y0[ok]; x_ok = x0[ok]
                    tx_ok = tgt_x[ok]; ty_ok = tgt_y[ok]
                    flow[y_ok, x_ok, 0] = (tx_ok - x_ok).astype(np.float32)
                    flow[y_ok, x_ok, 1] = (ty_ok - y_ok).astype(np.float32)
                    valid_mask[y_ok, x_ok] = 255

        pos += Q
        pbar.update(Q)

    pbar.close()

    # ---- 保存 & 调试图 ----
    base = re.sub(r'_img1$', '', Path(img0_path).stem)  # chairs: 00001_img1 -> 00001
    out_flo  = os.path.join(out_dir, f"{base}_sparse_flow.flo")
    out_mask = os.path.join(out_dir, f"{base}_mask.png")
    write_flo(out_flo, flow)
    cv2.imwrite(out_mask, valid_mask)

    if save_debug:
        dbg_dir = os.path.join(out_dir, "debug")
        os.makedirs(dbg_dir, exist_ok=True)
        vis = flow_to_color(flow)
        vis[valid_mask == 0] = (vis[valid_mask == 0] * 0.3).astype(np.uint8)
        cv2.imwrite(os.path.join(dbg_dir, f"{base}_flow_masked.png"), vis)
        # 边缘叠加
        def overlay_edges(img_rgb, mask):
            overlay = img_rgb.copy()
            red = np.zeros_like(overlay); red[...,2] = 255
            a = ((mask>0).astype(np.float32)*0.6)[...,None]
            return (overlay*(1-a) + red*a).astype(np.uint8)
        cv2.imwrite(os.path.join(dbg_dir, f"{base}_edge0.png"),
                    cv2.cvtColor(overlay_edges(img0, mask0), cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(dbg_dir, f"{base}_edge1.png"),
                    cv2.cvtColor(overlay_edges(img1, mask1), cv2.COLOR_RGB2BGR))

    valid = int((valid_mask > 0).sum())
    print(f"[OK] {base}  valid sparse pixels: {valid}/{h*w}")


def list_pairs(dataset: str, root: str, sintel_pass: str, sintel_split: str) -> List[Tuple[str, str]]:
    if dataset == "chairs":
        return list_pairs_flyingchairs(root)
    else:
        return list_pairs_sintel(root, pass_name=sintel_pass, split=sintel_split)


def main():
    ap = argparse.ArgumentParser(description="SAM + Canny sparse optical flow with FB consistency (fast)")
    ap.add_argument("--dataset", choices=["chairs","sintel"], required=True)
    ap.add_argument("--root", required=True, help="Dataset root (FlyingChairs release root or Sintel root)")
    ap.add_argument("--sintel-pass", default="clean", choices=["clean","final"])
    ap.add_argument("--sintel-split", default="Training", choices=["Training","Test"])
    ap.add_argument("--out", required=True, help="Output directory")
    # Compute settings
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--feat-level", type=int, default=0)
    ap.add_argument("--attn-thresh", type=float, default=0.10)
    ap.add_argument("--fb-tol", type=float, default=2.0)
    ap.add_argument("--sample-stride", type=int, default=1)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--max-pairs", type=int, default=100000)
    ap.add_argument("--save-debug", action="store_true")
    ap.add_argument("--batch-q", type=int, default=2048, help="batch size of query points")
    # Canny cfg
    ap.add_argument("--auto-canny", action="store_true")
    ap.add_argument("--canny-low", type=int, default=50)
    ap.add_argument("--canny-high", type=int, default=150)
    ap.add_argument("--gaussian-ksize", type=int, default=5)
    ap.add_argument("--min-comp", type=int, default=16)
    ap.add_argument("--dilate", type=int, default=1)
    args = ap.parse_args()

    set_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] cuda not available, fallback to cpu")
        args.device = "cpu"
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')

    print("[Info] building SAM2 ...")
    print(f"[Info] Using SAM cfg='{DEFAULT_SAM_CFG_PATH}', ckpt='{DEFAULT_SAM_CKPT}'")
    sam_model = build_sam2(DEFAULT_SAM_CFG_PATH, DEFAULT_SAM_CKPT, device)
    predictor = SAM2ImagePredictor(sam_model)

    pairs = list_pairs(args.dataset, args.root, args.sintel_pass, args.sintel_split)
    if len(pairs) == 0:
        print("[Error] No pairs found. Check your dataset root and layout.")
        sys.exit(1)

    out_root = Path(args.out); out_root.mkdir(parents=True, exist_ok=True)
    canny_cfg = dict(
        use_auto=args.auto_canny,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        gaussian_ksize=args.gaussian_ksize,
        min_component=args.min_comp,
        dilate_radius=args.dilate,
    )

    N = min(args.max_pairs, len(pairs))
    for i, (p0, p1) in enumerate(tqdm(pairs[:N], desc="Pairs", unit="pair"), start=1):
        process_pair(
            img0_path=p0, img1_path=p1,
            predictor=predictor,
            device=device,
            feat_level=args.feat_level,
            attn_thresh=args.attn_thresh,
            fb_tol=args.fb_tol,
            sample_stride=args.sample_stride,
            canny_cfg=canny_cfg,
            out_dir=str(out_root),
            save_debug=args.save_debug,
            batch_q=args.batch_q
        )

    print(f"\n[Done] All pairs processed. Results saved to: {out_root}\n")


if __name__ == "__main__":
    main()
