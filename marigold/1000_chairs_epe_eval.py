#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import time
import math
import argparse
from typing import List, Tuple

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------------------------
# Middlebury .flo IO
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

import re

def read_pfm(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        if header not in ("PF", "Pf"):
            raise ValueError(f"Not a PFM file: {path}, header={header}")

        dims = f.readline().decode("ascii").strip()
        while dims.startswith("#") or len(dims) == 0:
            dims = f.readline().decode("ascii").strip()
        w, h = map(int, dims.split())

        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        scale = abs(scale)

        data = np.fromfile(f, endian + "f")
        channels = 3 if header == "PF" else 1
        data = np.reshape(data, (h, w, channels))
        data = np.flipud(data).astype(np.float32)
        return data

def read_flow_any(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".flo":
        return read_flo(path)
    if ext == ".pfm":
        pfm = read_pfm(path)
        if pfm.ndim == 3 and pfm.shape[2] >= 2:
            return pfm[:, :, :2].copy()
        raise ValueError(f"PFM flow seems not 2/3-channel: {path}, shape={pfm.shape}")
    raise ValueError(f"Unknown flow format: {path}")

# ---------------------------
# Utilities
# ---------------------------
def gftt_points(gray, n, quality=0.01, min_dist=3.0):
    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=int(n),
        qualityLevel=float(quality),
        minDistance=float(min_dist),
        blockSize=7,
        useHarrisDetector=False,
    )
    if pts is None:
        return np.zeros((0, 2), np.float32)
    return pts[:, 0, :].astype(np.float32)

def lk_forward(gray1, gray2, p0, win=21, max_level=4, use_init=False, p1_init=None, min_eig=1e-4):
    p0 = p0.astype(np.float32).reshape(-1, 1, 2)
    flags = 0
    p1 = None
    if use_init:
        assert p1_init is not None
        p1 = p1_init.astype(np.float32).reshape(-1, 1, 2)
        flags = cv2.OPTFLOW_USE_INITIAL_FLOW

    p1, st, err = cv2.calcOpticalFlowPyrLK(
        gray1, gray2, p0, p1,
        winSize=(win, win),
        maxLevel=max_level,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        flags=flags,
        minEigThreshold=float(min_eig),
    )
    flow = (p1 - p0).reshape(-1, 2)
    ok = st.reshape(-1).astype(bool)
    return flow.astype(np.float32), ok, err.reshape(-1).astype(np.float32)

def fb_check(gray1, gray2, pts, flow, win=21, max_level=4, min_eig=1e-4):
    p0 = pts.astype(np.float32)
    p1 = p0 + flow
    bflow, bok, _ = lk_forward(gray2, gray1, p1, win=win, max_level=max_level, use_init=False, min_eig=min_eig)
    p0_hat = p1 + bflow
    fb = np.linalg.norm(p0_hat - p0, axis=1).astype(np.float32)
    return fb, bok

def points_in_bounds(p, h, w):
    return (p[:, 0] >= 0) & (p[:, 0] <= (w - 1)) & (p[:, 1] >= 0) & (p[:, 1] <= (h - 1))

def stratified_points(h: int, w: int, n: int, margin: int = 2, rng=None) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    if rng is None:
        rng = np.random.default_rng()
    gx = int(round(math.sqrt(n * (w / max(h, 1e-6)))))
    gy = int(math.ceil(n / max(gx, 1)))
    gx = max(gx, 1)
    gy = max(gy, 1)
    cell_w = w / gx
    cell_h = h / gy
    pts = []
    for iy in range(gy):
        for ix in range(gx):
            if len(pts) >= n:
                break
            x0 = ix * cell_w
            y0 = iy * cell_h
            x1 = (ix + 1) * cell_w
            y1 = (iy + 1) * cell_h
            x = rng.uniform(x0 + margin, x1 - margin)
            y = rng.uniform(y0 + margin, y1 - margin)
            x = float(np.clip(x, 0, w - 1))
            y = float(np.clip(y, 0, h - 1))
            pts.append([x, y])
        if len(pts) >= n:
            break
    return np.array(pts, dtype=np.float32)

# ---------------------------
# Weak-A: Patch NCC @ 1/4 + LK refine
# ---------------------------
def weak_patch_points_and_flow(
    gray1_full, gray2_full,
    grid=32, scale=0.25,
    patch=31, search=10,
    ncc_thr=0.45, peak_ratio_thr=1.05,
    max_points=700,
    lk_win=21, lk_level=4, min_eig=1e-4,
):
    h, w = gray1_full.shape[:2]
    g1s = cv2.resize(gray1_full, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    g2s = cv2.resize(gray2_full, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    hs, ws = g1s.shape[:2]
    half = patch // 2
    sr = int(search)

    cands = []
    for yy in range(grid // 2, h, grid):
        for xx in range(grid // 2, w, grid):
            xs = int(round(xx * scale))
            ys = int(round(yy * scale))
            if xs < half or ys < half or xs >= ws - half or ys >= hs - half:
                continue

            tpl = g1s[ys - half: ys + half + 1, xs - half: xs + half + 1]

            x0 = max(xs - sr - half, 0)
            y0 = max(ys - sr - half, 0)
            x1 = min(xs + sr + half + 1, ws)
            y1 = min(ys + sr + half + 1, hs)
            roi = g2s[y0:y1, x0:x1]
            if roi.shape[0] < patch or roi.shape[1] < patch:
                continue

            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, best, _, maxloc = cv2.minMaxLoc(res)

            rr = res.copy()
            bx, by = maxloc
            sup = 3
            rr[max(0, by - sup): by + sup + 1, max(0, bx - sup): bx + sup + 1] = -1.0
            _, second, _, _ = cv2.minMaxLoc(rr)

            ratio = (best + 1.0) / (second + 1.0 + 1e-6)
            if best < ncc_thr or ratio < peak_ratio_thr:
                continue

            mx = x0 + bx + half
            my = y0 + by + half
            du_s = (mx - xs)
            dv_s = (my - ys)
            du = du_s / scale
            dv = dv_s / scale
            cands.append((float(best), float(ratio), float(xx), float(yy), float(du), float(dv)))

    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
    cands = cands[:max_points]

    if len(cands) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), np.zeros((0,), np.float32)

    pts = np.array([[c[2], c[3]] for c in cands], np.float32)
    flow0 = np.array([[c[4], c[5]] for c in cands], np.float32)
    conf = np.array([c[0] for c in cands], np.float32)

    p1_init = pts + flow0
    flow_ref, ok, _ = lk_forward(
        gray1_full, gray2_full, pts,
        win=lk_win, max_level=lk_level,
        use_init=True, p1_init=p1_init,
        min_eig=min_eig,
    )
    inside = points_in_bounds(pts + flow_ref, h, w)
    ok = ok & inside
    pts = pts[ok]
    flow_ref = flow_ref[ok]
    conf = conf[ok]
    return pts, flow_ref, conf

# ---------------------------
# Weak-B: Background affine model + low-texture grid points
# ---------------------------
def estimate_affine_ransac(pts, flow, ransac_thresh=2.0, max_iters=2000, conf=0.99):
    if len(pts) < 6:
        return None
    src = pts.astype(np.float32)
    dst = (pts + flow).astype(np.float32)
    M, _ = cv2.estimateAffine2D(
        src, dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh,
        maxIters=max_iters,
        confidence=conf,
        refineIters=10
    )
    return M

def apply_affine_flow(M, pts):
    if M is None or len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    A = M[:, :2].astype(np.float32)
    t = M[:, 2].astype(np.float32)
    x = pts.astype(np.float32)
    xp = x @ A.T + t[None, :]
    return (xp - x).astype(np.float32)

def low_texture_points(gray, grid=80, grad_thr=6.0, max_points=250, avoid_pts=None, avoid_r=8.0):
    h, w = gray.shape[:2]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    pts = []
    for yy in range(grid // 2, h, grid):
        for xx in range(grid // 2, w, grid):
            if len(pts) >= max_points:
                break
            if mag[yy, xx] > grad_thr:
                continue
            p = np.array([float(xx), float(yy)], np.float32)
            if avoid_pts is not None and len(avoid_pts) > 0:
                d2 = np.sum((avoid_pts - p[None, :]) ** 2, axis=1)
                if np.min(d2) < (avoid_r ** 2):
                    continue
            pts.append([float(xx), float(yy)])
    return np.array(pts, np.float32)

# ---------------------------
# Chairs indexer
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

# ---------------------------
# Dataset (same as your training)
# ---------------------------
class StrongWeakUniformDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[str, str, str]],
        n_points=1000,
        seed=123,
        # strong
        n_strong=1200, gftt_quality=0.01, gftt_min_dist=3.0,
        lk_win1=21, lk_win2=31, lk_level=4, fb_thr_strong=0.6, cons_thr=0.8, min_eig=1e-4,
        # weakA
        n_weak_patch=700, weak_grid=32, weak_scale=0.25, weak_patch=31, weak_search=10, ncc_thr=0.45, peak_ratio=1.05,
        # weakB
        bg_grid=80, bg_max=250, bg_grad_thr=6.0, bg_ransac_thr=2.0, avoid_r=8.0,
        # uniform GT anchor
        n_uniform=200,
    ):
        self.items = items
        if len(self.items) == 0:
            raise RuntimeError("Empty dataset items.")

        self.n_points = int(n_points)
        self.rng = np.random.default_rng(seed)

        self.n_uniform = int(n_uniform)

        self.n_strong = int(n_strong)
        self.gftt_quality = float(gftt_quality)
        self.gftt_min_dist = float(gftt_min_dist)

        self.lk_win1 = int(lk_win1)
        self.lk_win2 = int(lk_win2)
        self.lk_level = int(lk_level)
        self.fb_thr_strong = float(fb_thr_strong)
        self.cons_thr = float(cons_thr)
        self.min_eig = float(min_eig)

        self.n_weak_patch = int(n_weak_patch)
        self.weak_grid = int(weak_grid)
        self.weak_scale = float(weak_scale)
        self.weak_patch = int(weak_patch)
        self.weak_search = int(weak_search)
        self.ncc_thr = float(ncc_thr)
        self.peak_ratio = float(peak_ratio)

        self.bg_grid = int(bg_grid)
        self.bg_max = int(bg_max)
        self.bg_grad_thr = float(bg_grad_thr)
        self.bg_ransac_thr = float(bg_ransac_thr)
        self.avoid_r = float(avoid_r)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p1, p2, pf = self.items[idx]

        img1 = cv2.imread(p1, cv2.IMREAD_COLOR)
        img2 = cv2.imread(p2, cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            raise FileNotFoundError(f"Failed to read {p1} or {p2}")
        flow_gt_dense = read_flow_any(pf)

        h, w = img1.shape[:2]
        g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        # -------- Strong --------
        pts0 = gftt_points(g1, self.n_strong, quality=self.gftt_quality, min_dist=self.gftt_min_dist)
        flow1, ok1, _ = lk_forward(g1, g2, pts0, win=self.lk_win1, max_level=self.lk_level, min_eig=self.min_eig)
        fb1, bok1 = fb_check(g1, g2, pts0, flow1, win=self.lk_win1, max_level=self.lk_level, min_eig=self.min_eig)
        keep1 = ok1 & bok1 & (fb1 < self.fb_thr_strong) & points_in_bounds(pts0 + flow1, h, w)

        pts_tmp = pts0[keep1]
        flow_tmp = flow1[keep1]
        fb_tmp = fb1[keep1]

        flow2, ok2, _ = lk_forward(g1, g2, pts_tmp, win=self.lk_win2, max_level=self.lk_level, min_eig=self.min_eig)
        fb2, bok2 = fb_check(g1, g2, pts_tmp, flow2, win=self.lk_win2, max_level=self.lk_level, min_eig=self.min_eig)
        diff = np.linalg.norm(flow2 - flow_tmp, axis=1)
        keep2 = ok2 & bok2 & (fb2 < self.fb_thr_strong) & (diff < self.cons_thr) & points_in_bounds(pts_tmp + flow_tmp, h, w)

        pts_str = pts_tmp[keep2]
        flow_str = flow_tmp[keep2]
        fb_str = fb_tmp[keep2]

        # -------- Weak-A --------
        pts_wp, flow_wp, conf_wp = weak_patch_points_and_flow(
            g1, g2,
            grid=self.weak_grid, scale=self.weak_scale,
            patch=self.weak_patch, search=self.weak_search,
            ncc_thr=self.ncc_thr, peak_ratio_thr=self.peak_ratio,
            max_points=self.n_weak_patch,
            lk_win=self.lk_win1, lk_level=self.lk_level,
            min_eig=self.min_eig,
        )
        fb_wp = (1.0 - np.clip(conf_wp, 0.0, 1.0)).astype(np.float32)

        # -------- Weak-B --------
        M = estimate_affine_ransac(pts_str, flow_str, ransac_thresh=self.bg_ransac_thr)
        pts_bg = low_texture_points(
            g1, grid=self.bg_grid, grad_thr=self.bg_grad_thr,
            max_points=self.bg_max, avoid_pts=pts_str, avoid_r=self.avoid_r
        )
        if M is None:
            pts_bg = np.zeros((0, 2), np.float32)
            flow_bg = np.zeros((0, 2), np.float32)
        else:
            flow_bg = apply_affine_flow(M, pts_bg)
        fb_bg = np.full((len(pts_bg),), 2.0, np.float32)

        # -------- Merge --------
        pts_list, flow_list, fb_list, src_list = [], [], [], []
        if len(pts_str):
            pts_list.append(pts_str); flow_list.append(flow_str); fb_list.append(fb_str); src_list.append(np.full((len(pts_str),), 1, np.int32))
        if len(pts_wp):
            pts_list.append(pts_wp); flow_list.append(flow_wp); fb_list.append(fb_wp); src_list.append(np.full((len(pts_wp),), 2, np.int32))
        if len(pts_bg):
            pts_list.append(pts_bg); flow_list.append(flow_bg); fb_list.append(fb_bg); src_list.append(np.full((len(pts_bg),), 3, np.int32))

        if len(pts_list) == 0:
            pts = np.array([[w/2, h/2]], np.float32)
            flow = np.zeros((1, 2), np.float32)
            fb = np.array([5.0], np.float32)
            src = np.array([3], np.int32)
        else:
            pts = np.concatenate(pts_list, axis=0)
            flow = np.concatenate(flow_list, axis=0)
            fb = np.concatenate(fb_list, axis=0)
            src = np.concatenate(src_list, axis=0)

        # -------- Uniform GT anchors (src=4) --------
        if self.n_uniform > 0:
            pts_u = stratified_points(h, w, self.n_uniform, margin=2, rng=self.rng)
            xu = np.clip(np.round(pts_u[:, 0]).astype(np.int32), 0, w - 1)
            yu = np.clip(np.round(pts_u[:, 1]).astype(np.int32), 0, h - 1)
            flow_u = flow_gt_dense[yu, xu].astype(np.float32)
            src_u = np.full((len(pts_u),), 4, np.int32)
            fb_u = np.zeros((len(pts_u),), np.float32)

            pts = np.concatenate([pts, pts_u], axis=0)
            flow = np.concatenate([flow, flow_u], axis=0)
            fb = np.concatenate([fb, fb_u], axis=0)
            src = np.concatenate([src, src_u], axis=0)

        # -------- Pad / truncate --------
        N = self.n_points
        cur = len(pts)
        valid = np.zeros((N,), np.float32)

        if cur >= N:
            pts = pts[:N]
            flow = flow[:N]
            src = src[:N]
            valid[:] = 1.0
        else:
            pad = N - cur
            valid[:cur] = 1.0
            pts = np.pad(pts, ((0, pad), (0, 0)), constant_values=0)
            flow = np.pad(flow, ((0, pad), (0, 0)), constant_values=0)
            src = np.pad(src, (0, pad), constant_values=0)

        # GT at points
        x = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, w - 1)
        y = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, h - 1)
        gt_pts = flow_gt_dense[y, x, :].astype(np.float32)
        gt_pts[valid == 0] = 0.0

        # Images -> torch
        img1_t = torch.from_numpy(img1[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0
        img2_t = torch.from_numpy(img2[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0

        # conf channels
        ok_like = np.zeros((len(pts),), np.float32)
        ok_like[src == 1] = 1.0
        ok_like[src == 2] = 0.7
        ok_like[src == 3] = 0.4
        ok_like[src == 4] = 1.0

        fb_like = np.ones_like(ok_like, dtype=np.float32)  # 这里 eval 不需要 fb，随便占位也行
        onehot = np.zeros((len(pts), 4), np.float32)
        idx_oh = np.clip(src - 1, 0, 3)
        onehot[np.arange(len(pts)), idx_oh] = 1.0
        conf = np.concatenate([ok_like[:, None], fb_like[:, None], onehot], axis=1).astype(np.float32)
        conf[valid == 0] = 0.0

        return {
            "img1": img1_t,
            "img2": img2_t,
            "pts_xy": torch.from_numpy(pts),
            "init_flow": torch.from_numpy(flow),
            "conf": torch.from_numpy(conf),
            "src": torch.from_numpy(src.astype(np.int64)),
            "gt_flow": torch.from_numpy(gt_pts),
            "valid": torch.from_numpy(valid),
            "path": p1,
        }

def collate_fn(batch):
    out = {}
    for k in batch[0].keys():
        if k == "path":
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out

# ---------------------------
# Model (same as yours)
# ---------------------------
class TinyEncoder(nn.Module):
    def __init__(self, out_ch=96, ctx_ch=64):
        super().__init__()
        self.fnet = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3),
            nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
            nn.Conv2d(64, out_ch, 3, stride=1, padding=1),
            nn.GroupNorm(8, out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1),
            nn.GroupNorm(8, out_ch), nn.ReLU(inplace=True),
        )
        self.cnet = nn.Sequential(
            nn.Conv2d(out_ch, ctx_ch, 3, stride=1, padding=1),
            nn.GroupNorm(8, ctx_ch), nn.ReLU(inplace=True),
        )

    def forward(self, img1, img2):
        f1 = self.fnet(img1)
        f2 = self.fnet(img2)
        c1 = self.cnet(f1)
        return f1, f2, c1

def norm_grid(xy, H, W):
    x = xy[..., 0]
    y = xy[..., 1]
    gx = 2.0 * (x / (W - 1)) - 1.0
    gy = 2.0 * (y / (H - 1)) - 1.0
    return torch.stack([gx, gy], dim=-1)

def sample_feat(feat, pts_xy):
    B, C, H, W = feat.shape
    grid = norm_grid(pts_xy, H, W).view(B, -1, 1, 2)
    val = F.grid_sample(feat, grid, mode="bilinear", align_corners=True)
    return val.squeeze(-1).permute(0, 2, 1).contiguous()

def sparse_corr(f1, f2, p1, flow, radius=4):
    B, C, H, W = f1.shape
    N = p1.shape[1]
    k = 2 * radius + 1

    p2 = p1 + flow
    f1v = sample_feat(f1, p1)

    device = f1.device
    yy, xx = torch.meshgrid(
        torch.arange(-radius, radius + 1, device=device),
        torch.arange(-radius, radius + 1, device=device),
        indexing="ij"
    )
    offsets = torch.stack([xx, yy], dim=-1).view(1, 1, k * k, 2).float()

    p2e = p2.unsqueeze(2) + offsets
    grid = norm_grid(p2e, H, W).view(B, N * k * k, 1, 2)
    f2s = F.grid_sample(f2, grid, mode="bilinear", align_corners=True)
    f2s = f2s.squeeze(-1).permute(0, 2, 1).contiguous().view(B, N, k * k, C)

    corr = (f2s * f1v.unsqueeze(2)).sum(dim=-1) / math.sqrt(C)
    return corr

class SparseUpdateNet(nn.Module):
    def __init__(self, corr_dim, ctx_dim=64, hidden_dim=128, conf_dim=6):
        super().__init__()
        self.hidden_dim = hidden_dim
        in_dim = 2 + corr_dim + ctx_dim + conf_dim
        self.gru = nn.GRUCell(in_dim, hidden_dim)
        self.delta = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, x, h):
        h = self.gru(x, h)
        d = self.delta(h)
        return d, h

class SparseLKGRU(nn.Module):
    def __init__(self, radius=4, iters=8, feat_ch=96, ctx_ch=64, hidden=128, conf_dim=6):
        super().__init__()
        self.radius = radius
        self.iters = iters
        self.enc = TinyEncoder(out_ch=feat_ch, ctx_ch=ctx_ch)
        self.update = SparseUpdateNet(
            corr_dim=(2 * radius + 1) ** 2,
            ctx_dim=ctx_ch,
            hidden_dim=hidden,
            conf_dim=conf_dim
        )

    def forward(self, img1, img2, pts_xy_full, init_flow_full, conf):
        B, N, _ = pts_xy_full.shape
        device = img1.device
        f1, f2, c1 = self.enc(img1, img2)

        pts_4 = pts_xy_full / 4.0
        flow_4 = init_flow_full / 4.0
        ctx = sample_feat(c1, pts_4)

        h = torch.zeros((B * N, self.update.hidden_dim), device=device)
        for _ in range(self.iters):
            corr = sparse_corr(f1, f2, pts_4, flow_4, radius=self.radius)
            x = torch.cat([flow_4, corr, ctx, conf], dim=-1).view(B * N, -1)
            d, h = self.update(x, h)
            flow_4 = flow_4 + d.view(B, N, 2)

        return flow_4 * 4.0

# ---------------------------
# Stats helpers
# ---------------------------
def epe(pred, gt):
    return torch.norm(pred - gt, dim=-1)  # (B,N)

def stats_from_1d(x: np.ndarray):
    # x: (M,)
    if x.size == 0:
        return None
    return {
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p90": float(np.percentile(x, 90)),
        "max": float(np.max(x)),
        "n": int(x.size),
    }

def pretty_stats(name, s):
    if s is None:
        return f"{name}: n=0"
    return (f"{name}: n={s['n']}  "
            f"mean={s['mean']:.4f}  median={s['median']:.4f}  p90={s['p90']:.4f}  max={s['max']:.4f}")

def load_checkpoint(model: nn.Module, ckpt_path: str, map_location="cpu"):
    ckpt = torch.load(ckpt_path, map_location=map_location)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        step = ckpt.get("step", None)
        extra = ckpt.get("extra", {})
        return step, extra
    # 兼容你如果直接存 state_dict
    model.load_state_dict(ckpt, strict=True)
    return None, {}

# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chairs_dir", required=True, help=".../FlyingChairs_release/data")
    ap.add_argument("--checkpoint", required=True, help="your .pth (contains {'model': state_dict,...})")
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--out_npz", required=True, help="save pts/src/valid/path here")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=1)

    # must match training
    ap.add_argument("--n_points", type=int, default=1000)
    ap.add_argument("--n_uniform", type=int, default=200)
    ap.add_argument("--radius", type=int, default=4)
    ap.add_argument("--iters", type=int, default=8)

    ap.add_argument("--n_strong", type=int, default=1200)
    ap.add_argument("--fb_thr_strong", type=float, default=0.6)
    ap.add_argument("--cons_thr", type=float, default=0.8)

    ap.add_argument("--n_weak_patch", type=int, default=700)
    ap.add_argument("--weak_grid", type=int, default=32)
    ap.add_argument("--weak_scale", type=float, default=0.25)
    ap.add_argument("--weak_patch", type=int, default=31)
    ap.add_argument("--weak_search", type=int, default=10)
    ap.add_argument("--ncc_thr", type=float, default=0.45)
    ap.add_argument("--peak_ratio", type=float, default=1.05)

    ap.add_argument("--bg_max", type=int, default=250)
    ap.add_argument("--bg_grid", type=int, default=80)
    ap.add_argument("--bg_grad_thr", type=float, default=6.0)
    ap.add_argument("--bg_ransac_thr", type=float, default=2.0)

    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    # items
    items = index_chairs(args.chairs_dir)
    if len(items) == 0:
        raise RuntimeError(f"No chairs triplets found under: {args.chairs_dir}")

    items = items[:min(args.n_eval, len(items))]
    n_eval = len(items)
    print(f"[INFO] chairs items: {len(items)} (eval first {n_eval})")

    # dataset/loader
    ds = StrongWeakUniformDataset(
        items=items,
        n_points=args.n_points,
        seed=args.seed,
        n_uniform=args.n_uniform,

        n_strong=args.n_strong,
        fb_thr_strong=args.fb_thr_strong,
        cons_thr=args.cons_thr,

        n_weak_patch=args.n_weak_patch,
        weak_grid=args.weak_grid,
        weak_scale=args.weak_scale,
        weak_patch=args.weak_patch,
        weak_search=args.weak_search,
        ncc_thr=args.ncc_thr,
        peak_ratio=args.peak_ratio,

        bg_max=args.bg_max,
        bg_grid=args.bg_grid,
        bg_grad_thr=args.bg_grad_thr,
        bg_ransac_thr=args.bg_ransac_thr,
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_fn)

    # model
    device = torch.device(args.device)
    model = SparseLKGRU(radius=args.radius, iters=args.iters, conf_dim=6).to(device)
    step, extra = load_checkpoint(model, args.checkpoint, map_location="cpu")
    model.eval()
    print(f"[INFO] loaded ckpt: {args.checkpoint}")
    if step is not None:
        print(f"[INFO] ckpt step={step}, extra={extra}")

    # storage for points for RAFT comparison
    all_paths = []
    all_pts = np.zeros((n_eval, args.n_points, 2), np.float32)
    all_src = np.zeros((n_eval, args.n_points), np.int16)
    all_valid = np.zeros((n_eval, args.n_points), np.float32)

    # stats accumulators
    src_names = {0: "pad", 1: "strong", 2: "weakA", 3: "weakB", 4: "uniformGT"}
    src_keys = [0, 1, 2, 3, 4]

    # pooled per-point
    pooled_init = {k: [] for k in src_keys}
    pooled_pred = {k: [] for k in src_keys}
    pooled_init_all = []
    pooled_pred_all = []

    # per-image then average
    perimg_init = {k: [] for k in src_keys}
    perimg_pred = {k: [] for k in src_keys}
    perimg_init_all = []
    perimg_pred_all = []

    t0 = time.time()
    with torch.no_grad():
        img_i = 0
        for batch in dl:
            # batch_size could be >1, but default 1 for easiest per-image stats
            B = batch["img1"].shape[0]
            for b in range(B):
                img1 = batch["img1"][b:b+1].to(device, non_blocking=True)
                img2 = batch["img2"][b:b+1].to(device, non_blocking=True)
                pts = batch["pts_xy"][b:b+1].to(device, non_blocking=True)
                init_flow = batch["init_flow"][b:b+1].to(device, non_blocking=True)
                conf = batch["conf"][b:b+1].to(device, non_blocking=True)
                src = batch["src"][b:b+1].to(device, non_blocking=True)
                gt = batch["gt_flow"][b:b+1].to(device, non_blocking=True)
                valid = batch["valid"][b:b+1].to(device, non_blocking=True)

                pred = model(img1, img2, pts, init_flow, conf)

                e_init = epe(init_flow, gt)[0].detach().float().cpu().numpy()   # (N,)
                e_pred = epe(pred, gt)[0].detach().float().cpu().numpy()        # (N,)
                src_np = src[0].detach().cpu().numpy().astype(np.int32)         # (N,)
                valid_np = valid[0].detach().cpu().numpy().astype(np.float32)   # (N,)
                pts_np = pts[0].detach().cpu().numpy().astype(np.float32)       # (N,2)
                path = batch["path"][b]

                all_paths.append(path)
                all_pts[img_i] = pts_np
                all_src[img_i] = src_np.astype(np.int16)
                all_valid[img_i] = valid_np

                m_pred = (valid_np > 0.5)  # 训练后：包含 src=4
                m_init = m_pred & (src_np != 4)  # 训练前：排除 src=4 这 200 个点

                # overall pooled
                pooled_init_all.append(e_init[m_init])
                pooled_pred_all.append(e_pred[m_pred])

                # per-image overall
                if np.any(m_init):
                    perimg_init_all.append(stats_from_1d(e_init[m_init]))
                if np.any(m_pred):
                    perimg_pred_all.append(stats_from_1d(e_pred[m_pred]))

                # per-src
                for k in src_keys:
                    mk_pred = m_pred & (src_np == k)
                    if np.any(mk_pred):
                        pooled_pred[k].append(e_pred[mk_pred])
                        perimg_pred[k].append(stats_from_1d(e_pred[mk_pred]))

                    # init：如果你只想统计 strong/weakA/weakB（不统计 uniformGT init），就这么写：
                    if k != 4:
                        mk_init = m_init & (src_np == k)
                        if np.any(mk_init):
                            pooled_init[k].append(e_init[mk_init])
                            perimg_init[k].append(stats_from_1d(e_init[mk_init]))

                img_i += 1

                if img_i % 10 == 0 or img_i == 1:
                    elapsed = time.time() - t0
                    print(f"[PROG] {img_i}/{n_eval}  elapsed={elapsed:.1f}s  last={os.path.basename(path)}")

                if img_i >= n_eval:
                    break
            if img_i >= n_eval:
                break

    # save sparse positions for RAFT
    os.makedirs(os.path.dirname(args.out_npz) or ".", exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        paths=np.array(all_paths, dtype=object),
        pts_xy=all_pts,   # (1000, N, 2)
        src=all_src,      # (1000, N)
        valid=all_valid,  # (1000, N)
        n_points=np.int32(args.n_points),
        n_uniform=np.int32(args.n_uniform),
    )
    print(f"[INFO] saved sparse points to: {args.out_npz}")

    # -------- print stats --------
    def cat_pooled(lst):
        if len(lst) == 0:
            return np.zeros((0,), np.float32)
        return np.concatenate(lst, axis=0).astype(np.float32)

    def avg_over_images(stats_list):
        # stats_list: list of dicts with keys mean/median/p90/max
        if len(stats_list) == 0:
            return None
        out = {}
        for key in ["mean", "median", "p90", "max"]:
            out[key] = float(np.mean([d[key] for d in stats_list]))
        out["n_images"] = int(len(stats_list))
        return out

    def pretty_imgavg(name, s):
        if s is None:
            return f"{name}: n_images=0"
        return (f"{name}: n_images={s['n_images']}  "
                f"mean={s['mean']:.4f}  median={s['median']:.4f}  p90={s['p90']:.4f}  max={s['max']:.4f}")

    # overall pooled
    init_all = cat_pooled(pooled_init_all)
    pred_all = cat_pooled(pooled_pred_all)

    print("\n==================== POOL over POINTS (all points across 1000 images) ====================")
    print(pretty_stats("INIT overall", stats_from_1d(init_all)))
    print(pretty_stats("PRED overall", stats_from_1d(pred_all)))

    for k in [1, 2, 3, 4]:
        print(pretty_stats(f"INIT {src_names[k]}", stats_from_1d(cat_pooled(pooled_init[k]))))
        print(pretty_stats(f"PRED {src_names[k]}", stats_from_1d(cat_pooled(pooled_pred[k]))))

    # image-avg
    print("\n==================== AVG over IMAGES (per-image stat then mean over 1000 images) ====================")
    print(pretty_imgavg("INIT overall", avg_over_images(perimg_init_all)))
    print(pretty_imgavg("PRED overall", avg_over_images(perimg_pred_all)))

    for k in [1, 2, 3, 4]:
        print(pretty_imgavg(f"INIT {src_names[k]}", avg_over_images(perimg_init[k])))
        print(pretty_imgavg(f"PRED {src_names[k]}", avg_over_images(perimg_pred[k])))

    dt = time.time() - t0
    print(f"\n[INFO] done. eval_images={n_eval}  time={dt:.1f}s")

if __name__ == "__main__":
    main()
