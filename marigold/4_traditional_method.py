#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import cv2

# ----------------------------
# Middlebury .flo IO
# ----------------------------
def read_flo(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, count=1)[0]
        if magic != 202021.25:
            raise ValueError(f"Invalid .flo file (magic={magic}) at {path}")
        w = np.fromfile(f, np.int32, count=1)[0]
        h = np.fromfile(f, np.int32, count=1)[0]
        data = np.fromfile(f, np.float32, count=2 * w * h)
    return data.reshape(h, w, 2).astype(np.float32)

# ----------------------------
# Stats / EPE
# ----------------------------
def sparse_epe(flow_pred, pts, flow_gt):
    h, w = flow_gt.shape[:2]
    x = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, w - 1)
    y = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, h - 1)
    gt = flow_gt[y, x]
    epe = np.linalg.norm(flow_pred - gt, axis=1)
    return epe.astype(np.float32)

def stats(name, epe):
    if len(epe) == 0:
        print(f"{name}: n=0")
        return
    print(f"{name}:")
    print(f"  n      : {len(epe)}")
    print(f"  mean   : {float(epe.mean()):.4f}")
    print(f"  median : {float(np.median(epe)):.4f}")
    print(f"  p90    : {float(np.percentile(epe, 90)):.4f}")
    print(f"  p95    : {float(np.percentile(epe, 95)):.4f}")
    print(f"  max    : {float(epe.max()):.4f}")

# ----------------------------
# Visualization (points only)
# ----------------------------
def draw_points(img_bgr, pts, color, r=2):
    out = img_bgr.copy()
    for i in range(len(pts)):
        x, y = int(pts[i, 0]), int(pts[i, 1])
        cv2.circle(out, (x, y), r, color, -1)
    return out

def draw_points_by_label(img_bgr, pts, labels, r=2):
    """
    labels: strong=1, weakA=2, weakB=3
    colors(BGR): 1->green, 2->orange, 3->cyan  (与你论文一致)
    """
    out = img_bgr.copy()
    if len(pts) == 0:
        return out
    pts = pts.astype(np.float32)
    labels = labels.astype(np.int32)
    color_map = {
        1: (0, 255, 0),     # strong: green
        2: (0, 165, 255),   # weakA : orange
        3: (255, 255, 0),   # weakB : cyan
    }
    for lab, col in color_map.items():
        m = (labels == lab)
        if not np.any(m):
            continue
        for i in np.where(m)[0]:
            x, y = int(pts[i, 0]), int(pts[i, 1])
            cv2.circle(out, (x, y), r, col, -1)
    return out

# ----------------------------
# Point sampling / GFTT
# ----------------------------
def gftt_points(gray, n, quality=0.01, min_dist=4.0):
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

# ----------------------------
# LK + FB
# ----------------------------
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

# ----------------------------
# Weak-A: Patch NCC @ 1/4 + LK refine  (你的实现)
# ----------------------------
def weak_patch_points_and_flow(
    gray1_full, gray2_full,
    grid=32, scale=0.25,
    patch=31, search=10,
    ncc_thr=0.45, peak_ratio_thr=1.05,
    max_points=600,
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
        min_eig=min_eig
    )

    inside = points_in_bounds(pts + flow_ref, h, w)
    ok = ok & inside

    pts = pts[ok]
    flow_ref = flow_ref[ok]
    conf = conf[ok]
    return pts, flow_ref, conf

# ----------------------------
# Weak-B: Background affine model + low-texture points (你的实现)
# ----------------------------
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

# ----------------------------
# Method A: GFTT + LK
# ----------------------------
def method_gftt_lk(g1, g2, n=1000, quality=0.01, min_dist=3.0, win=21, level=4, min_eig=1e-4):
    pts = gftt_points(g1, n, quality=quality, min_dist=min_dist)
    flow, ok, _ = lk_forward(g1, g2, pts, win=win, max_level=level, min_eig=min_eig)
    pts = pts[ok]
    flow = flow[ok]
    return pts, flow

# ----------------------------
# Method B: Pyramidal LK + FB
# ----------------------------
def method_pyr_lk_fb(g1, g2, n=1200, quality=0.01, min_dist=3.0,
                     win=21, level=4, fb_thr=0.6, min_eig=1e-4):
    pts0 = gftt_points(g1, n, quality=quality, min_dist=min_dist)
    flow, ok, _ = lk_forward(g1, g2, pts0, win=win, max_level=level, min_eig=min_eig)
    fb, bok = fb_check(g1, g2, pts0, flow, win=win, max_level=level, min_eig=min_eig)
    keep = ok & bok & (fb < fb_thr) & points_in_bounds(pts0 + flow, g1.shape[0], g1.shape[1])
    return pts0[keep], flow[keep]

# ----------------------------
# Method C: SIFT + RANSAC  (稀疏 flow = p2 - p1)
# ----------------------------
def method_sift_ransac(img1_bgr, img2_bgr,
                       max_kp=4000,
                       ratio=0.75,
                       ransac_thr=3.0,
                       model="affine",
                       refine_lk=False,
                       lk_win=21, lk_level=4, min_eig=1e-4):
    if hasattr(cv2, "SIFT_create"):
        sift = cv2.SIFT_create(nfeatures=int(max_kp))
    else:
        raise RuntimeError("OpenCV has no SIFT_create(). Please install opencv-contrib-python.")

    g1 = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2GRAY)

    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(d1, d2, k=2)

    good = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good.append(m)

    if len(good) < 8:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)

    pts1 = np.float32([k1[m.queryIdx].pt for m in good])
    pts2 = np.float32([k2[m.trainIdx].pt for m in good])

    if model == "homography":
        H, inl = cv2.findHomography(pts1, pts2, cv2.RANSAC, ransac_thr)
        if H is None or inl is None:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        inl = inl.reshape(-1).astype(bool)
        p1 = pts1[inl]
        p2 = pts2[inl]
    else:
        M, inl = cv2.estimateAffine2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=ransac_thr)
        if M is None or inl is None:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        inl = inl.reshape(-1).astype(bool)
        p1 = pts1[inl]
        p2 = pts2[inl]

    flow = (p2 - p1).astype(np.float32)

    if refine_lk and len(p1) > 0:
        flow_ref, ok, _ = lk_forward(
            g1, g2, p1, win=lk_win, max_level=lk_level,
            use_init=True, p1_init=(p1 + flow),
            min_eig=min_eig
        )
        ok = ok & points_in_bounds(p1 + flow_ref, g1.shape[0], g1.shape[1])
        p1 = p1[ok]
        flow = flow_ref[ok]

    return p1.astype(np.float32), flow.astype(np.float32)

# ----------------------------
# Method D: Proposed (Strong + WeakA + WeakB)
# ----------------------------
def method_proposed(g1, g2, args):
    h, w = g1.shape[:2]

    # strong
    pts_str0 = gftt_points(g1, args.n_strong, quality=args.gftt_quality, min_dist=args.gftt_min_dist)

    flow1, ok1, _ = lk_forward(g1, g2, pts_str0, win=args.lk_win1, max_level=args.lk_level, min_eig=args.min_eig)
    fb1, bok1 = fb_check(g1, g2, pts_str0, flow1, win=args.lk_win1, max_level=args.lk_level, min_eig=args.min_eig)
    keep1 = ok1 & bok1 & (fb1 < args.fb_thr_strong) & points_in_bounds(pts_str0 + flow1, h, w)

    pts_tmp = pts_str0[keep1]
    flow_tmp = flow1[keep1]

    flow2, ok2, _ = lk_forward(g1, g2, pts_tmp, win=args.lk_win2, max_level=args.lk_level, min_eig=args.min_eig)
    fb2, bok2 = fb_check(g1, g2, pts_tmp, flow2, win=args.lk_win2, max_level=args.lk_level, min_eig=args.min_eig)
    diff = np.linalg.norm(flow2 - flow_tmp, axis=1)
    keep2 = ok2 & bok2 & (fb2 < args.fb_thr_strong) & (diff < args.cons_thr) & points_in_bounds(pts_tmp + flow_tmp, h, w)

    pts_str = pts_tmp[keep2]
    flow_str = flow_tmp[keep2]

    # weakA
    pts_wp, flow_wp, _ = weak_patch_points_and_flow(
        g1, g2,
        grid=args.weak_grid,
        scale=args.weak_scale,
        patch=args.weak_patch,
        search=args.weak_search,
        ncc_thr=args.ncc_thr,
        peak_ratio_thr=args.peak_ratio,
        max_points=args.n_weak_patch,
        lk_win=args.lk_win1,
        lk_level=args.lk_level,
        min_eig=args.min_eig,
    )

    # weakB
    M = estimate_affine_ransac(pts_str, flow_str, ransac_thresh=args.bg_ransac_thr)
    pts_bg = low_texture_points(
        g1,
        grid=args.bg_grid,
        grad_thr=args.bg_grad_thr,
        max_points=args.bg_max,
        avoid_pts=pts_str,
        avoid_r=args.avoid_r
    )
    if M is None:
        pts_bg = np.zeros((0, 2), np.float32)
        flow_bg = np.zeros((0, 2), np.float32)
    else:
        flow_bg = apply_affine_flow(M, pts_bg)

    # merge
    pts_all, flow_all, lab_all = [], [], []
    if len(pts_str):
        pts_all.append(pts_str); flow_all.append(flow_str); lab_all.append(np.full((len(pts_str),), 1, np.int32))
    if len(pts_wp):
        pts_all.append(pts_wp); flow_all.append(flow_wp); lab_all.append(np.full((len(pts_wp),), 2, np.int32))
    if len(pts_bg) and M is not None:
        pts_all.append(pts_bg); flow_all.append(flow_bg); lab_all.append(np.full((len(pts_bg),), 3, np.int32))

    if len(pts_all) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), np.zeros((0,), np.int32)

    pts_all = np.concatenate(pts_all, axis=0)
    flow_all = np.concatenate(flow_all, axis=0)
    lab_all = np.concatenate(lab_all, axis=0)
    return pts_all, flow_all, lab_all

# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img1", required=True)
    ap.add_argument("--img2", required=True)
    ap.add_argument("--gt_flow", required=True, help="GT .flo (for EPE stats)")
    ap.add_argument("--out_dir", required=True)

    # shared
    ap.add_argument("--min_eig", type=float, default=1e-4)

    # LK params
    ap.add_argument("--lk_win1", type=int, default=21)
    ap.add_argument("--lk_win2", type=int, default=31)
    ap.add_argument("--lk_level", type=int, default=4)
    ap.add_argument("--fb_thr_strong", type=float, default=0.6)

    # A: GFTT+LK
    ap.add_argument("--n_gftt", type=int, default=1000)

    # B: PyrLK+FB
    ap.add_argument("--n_pyr", type=int, default=1200)

    # C: SIFT+RANSAC
    ap.add_argument("--sift_max_kp", type=int, default=4000)
    ap.add_argument("--sift_ratio", type=float, default=0.75)
    ap.add_argument("--ransac_thr", type=float, default=3.0)
    ap.add_argument("--ransac_model", default="affine", choices=["affine", "homography"])
    ap.add_argument("--sift_refine_lk", action="store_true")

    # Proposed: strong
    ap.add_argument("--n_strong", type=int, default=1200)
    ap.add_argument("--gftt_quality", type=float, default=0.01)
    ap.add_argument("--gftt_min_dist", type=float, default=3.0)
    ap.add_argument("--cons_thr", type=float, default=0.8)

    # Proposed: weakA
    ap.add_argument("--n_weak_patch", type=int, default=700)
    ap.add_argument("--weak_grid", type=int, default=32)
    ap.add_argument("--weak_scale", type=float, default=0.25)
    ap.add_argument("--weak_patch", type=int, default=31)
    ap.add_argument("--weak_search", type=int, default=10)
    ap.add_argument("--ncc_thr", type=float, default=0.45)
    ap.add_argument("--peak_ratio", type=float, default=1.05)

    # Proposed: weakB
    ap.add_argument("--bg_grid", type=int, default=80)
    ap.add_argument("--bg_max", type=int, default=250)
    ap.add_argument("--bg_grad_thr", type=float, default=6.0)
    ap.add_argument("--bg_ransac_thr", type=float, default=2.0)
    ap.add_argument("--avoid_r", type=float, default=8.0)

    # vis
    ap.add_argument("--pt_radius", type=int, default=2)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    img1 = cv2.imread(args.img1, cv2.IMREAD_COLOR)
    img2 = cv2.imread(args.img2, cv2.IMREAD_COLOR)
    if img1 is None or img2 is None:
        raise FileNotFoundError("Failed to read img1/img2")

    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    gt = read_flo(args.gt_flow)

    # 颜色约定（BGR），保证与 proposed 的三色不一样
    # Proposed 内部：strong绿、weakA橙、weakB青
    COLOR_A = (255, 0, 255)   # A: magenta
    COLOR_B = (0, 0, 255)     # B: red
    COLOR_C = (255, 0, 0)     # C: blue

    # ----------------------------
    # A) GFTT + LK (magenta)
    # ----------------------------
    pts_a, flow_a = method_gftt_lk(
        g1, g2,
        n=args.n_gftt,
        quality=args.gftt_quality,
        min_dist=args.gftt_min_dist,
        win=args.lk_win1,
        level=args.lk_level,
        min_eig=args.min_eig
    )
    epe_a = sparse_epe(flow_a, pts_a, gt) if len(pts_a) else np.zeros((0,), np.float32)
    stats("[A: GFTT+LK] EPE", epe_a)
    cv2.imwrite(
        os.path.join(args.out_dir, "A_gftt_lk_points.png"),
        draw_points(img1, pts_a, COLOR_A, r=args.pt_radius)
    )

    # ----------------------------
    # B) Pyramidal LK + FB (red)
    # ----------------------------
    pts_b, flow_b = method_pyr_lk_fb(
        g1, g2,
        n=args.n_pyr,
        quality=args.gftt_quality,
        min_dist=args.gftt_min_dist,
        win=args.lk_win1,
        level=args.lk_level,
        fb_thr=args.fb_thr_strong,
        min_eig=args.min_eig
    )
    epe_b = sparse_epe(flow_b, pts_b, gt) if len(pts_b) else np.zeros((0,), np.float32)
    stats("[B: PyrLK+FB] EPE", epe_b)
    cv2.imwrite(
        os.path.join(args.out_dir, "B_pyr_lk_fb_points.png"),
        draw_points(img1, pts_b, COLOR_B, r=args.pt_radius)
    )

    # ----------------------------
    # C) SIFT + RANSAC (blue)
    # ----------------------------
    pts_c, flow_c = method_sift_ransac(
        img1, img2,
        max_kp=args.sift_max_kp,
        ratio=args.sift_ratio,
        ransac_thr=args.ransac_thr,
        model=args.ransac_model,
        refine_lk=args.sift_refine_lk,
        lk_win=args.lk_win1,
        lk_level=args.lk_level,
        min_eig=args.min_eig
    )
    epe_c = sparse_epe(flow_c, pts_c, gt) if len(pts_c) else np.zeros((0,), np.float32)
    stats("[C: SIFT+RANSAC] EPE", epe_c)
    cv2.imwrite(
        os.path.join(args.out_dir, "C_sift_ransac_points.png"),
        draw_points(img1, pts_c, COLOR_C, r=args.pt_radius)
    )

    # ----------------------------
    # D) Proposed (by label: green/orange/cyan)
    # ----------------------------
    pts_d, flow_d, lab_d = method_proposed(g1, g2, args)
    epe_d = sparse_epe(flow_d, pts_d, gt) if len(pts_d) else np.zeros((0,), np.float32)
    stats("[D: Proposed] EPE", epe_d)

    if len(pts_d):
        cv2.imwrite(
            os.path.join(args.out_dir, "D_proposed_points_by_label.png"),
            draw_points_by_label(img1, pts_d, lab_d, r=args.pt_radius)
        )
        # 保存点位用于后续 RAFT 对齐采样
        np.save(os.path.join(args.out_dir, "D_proposed_points_xy.npy"), pts_d.astype(np.float32))
        np.save(os.path.join(args.out_dir, "D_proposed_flow_uv.npy"), flow_d.astype(np.float32))
        np.save(os.path.join(args.out_dir, "D_proposed_labels.npy"), lab_d.astype(np.int32))

    print("\nSaved to:", args.out_dir)
    print("  A_gftt_lk_points.png (magenta)")
    print("  B_pyr_lk_fb_points.png (red)")
    print("  C_sift_ransac_points.png (blue)")
    print("  D_proposed_points_by_label.png (strong/weakA/weakB colors)")
    print("  D_proposed_points_xy.npy / D_proposed_flow_uv.npy / D_proposed_labels.npy")

if __name__ == "__main__":
    main()
