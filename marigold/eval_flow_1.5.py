import os
import json
import argparse
import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None


# ----------------------------
# 1) .flo 读取（Middlebury 格式）
# ----------------------------
def read_flo(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, count=1)[0]
        if magic != 202021.25:
            raise ValueError(f"Invalid .flo file (magic={magic}) at {path}")
        w = np.fromfile(f, np.int32, count=1)[0]
        h = np.fromfile(f, np.int32, count=1)[0]
        data = np.fromfile(f, np.float32, count=2 * w * h)
        flow = data.reshape(h, w, 2)
    return flow.astype(np.float32)


# ----------------------------
# 2) mask 读取：支持 .npy 或图像
# ----------------------------
def read_mask(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        m = np.load(path)
        if m.dtype != np.bool_:
            m = m != 0
        return m.astype(bool)
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    return (m != 0)


def save_mask_png(path: str, mask: np.ndarray):
    img = (mask.astype(np.uint8) * 255)
    Image.fromarray(img).save(path)


# ----------------------------
# 3) 采样 mask：从 GT 上随机采样 K 点
# ----------------------------
def sample_mask_from_gt(h: int, w: int, k: int, seed: int) -> np.ndarray:
    total = h * w
    k = min(k, total)
    rng = np.random.default_rng(seed)
    idx = rng.choice(total, size=k, replace=False)
    mask = np.zeros((h, w), dtype=bool)
    ys = idx // w
    xs = idx % w
    mask[ys, xs] = True
    return mask


# ----------------------------
# 4) 原仿射映射函数：保留（本脚本 fixed-scale 不调用）
# ----------------------------
def compute_affine_from_sparse(vals: np.ndarray, t_min: float, t_max: float, eps: float = 1e-6):
    if vals.size == 0:
        return 1.0, 0.0
    x_min = float(np.min(vals))
    x_max = float(np.max(vals))
    rng = x_max - x_min
    if rng < eps:
        a = 1.0
        b = float(t_min - x_min)
        return float(a), float(b)
    a = (t_max - t_min) / rng
    b = t_min - a * x_min
    return float(a), float(b)


def apply_affine_to_sparse_map(x_full: np.ndarray, mask: np.ndarray, a: float, b: float) -> np.ndarray:
    out = np.full_like(x_full, np.nan, dtype=np.float32)
    out[mask] = (a * x_full[mask] + b).astype(np.float32)
    return out


def invert_affine(x_hat: np.ndarray, a: float, b: float, eps: float = 1e-6) -> np.ndarray:
    if abs(a) < eps:
        return x_hat.astype(np.float32)
    return ((x_hat.astype(np.float32) - b) / a).astype(np.float32)


# ----------------------------
# 5) 可视化：magnitude
# ----------------------------
def flow_mag(flow_uv: np.ndarray) -> np.ndarray:
    u = flow_uv[..., 0].astype(np.float32)
    v = flow_uv[..., 1].astype(np.float32)
    return np.sqrt(u * u + v * v).astype(np.float32)


def save_gray(path: str, x: np.ndarray, clip_percentile: float = 99.0):
    x = x.astype(np.float32)
    finite = np.isfinite(x)
    if finite.any():
        hi = float(np.percentile(x[finite], clip_percentile))
    else:
        hi = 1.0
    hi = max(hi, 1e-6)
    y = np.clip(x / hi, 0, 1) * 255.0
    Image.fromarray(y.astype(np.uint8)).save(path)


# ----------------------------
# 6) RAFT/Middlebury 风格彩色光流可视化
# ----------------------------
def make_colorwheel():
    RY, YG, GC, CB, BM, MR = 15, 6, 4, 11, 13, 6
    ncols = RY + YG + GC + CB + BM + MR
    colorwheel = np.zeros((ncols, 3), dtype=np.uint8)
    col = 0
    colorwheel[0:RY, 0] = 255
    colorwheel[0:RY, 1] = np.floor(255 * np.arange(0, RY) / RY).astype(np.uint8)
    col += RY
    colorwheel[col:col+YG, 0] = np.floor(255 - 255 * np.arange(0, YG) / YG).astype(np.uint8)
    colorwheel[col:col+YG, 1] = 255
    col += YG
    colorwheel[col:col+GC, 1] = 255
    colorwheel[col:col+GC, 2] = np.floor(255 * np.arange(0, GC) / GC).astype(np.uint8)
    col += GC
    colorwheel[col:col+CB, 1] = np.floor(255 - 255 * np.arange(0, CB) / CB).astype(np.uint8)
    colorwheel[col:col+CB, 2] = 255
    col += CB
    colorwheel[col:col+BM, 2] = 255
    colorwheel[col:col+BM, 0] = np.floor(255 * np.arange(0, BM) / BM).astype(np.uint8)
    col += BM
    colorwheel[col:col+MR, 2] = np.floor(255 - 255 * np.arange(0, MR) / MR).astype(np.uint8)
    colorwheel[col:col+MR, 0] = 255
    return colorwheel


def flow_to_image_raft(flow_uv: np.ndarray, clip_flow: float = None):
    u = flow_uv[..., 0].astype(np.float32)
    v = flow_uv[..., 1].astype(np.float32)
    nan_mask = ~np.isfinite(u) | ~np.isfinite(v)
    u[nan_mask] = 0
    v[nan_mask] = 0

    rad = np.sqrt(u*u + v*v)
    if clip_flow is None:
        clip_flow = float(np.percentile(rad, 99.0))
    clip_flow = max(clip_flow, 1e-6)

    u = u / clip_flow
    v = v / clip_flow
    rad = np.sqrt(u*u + v*v)

    a = np.arctan2(-v, -u) / np.pi
    colorwheel = make_colorwheel()
    ncols = colorwheel.shape[0]

    fk = (a + 1) / 2 * (ncols - 1)
    k0 = np.floor(fk).astype(np.int32)
    k1 = (k0 + 1) % ncols
    f = fk - k0

    img = np.zeros((u.shape[0], u.shape[1], 3), dtype=np.float32)
    for i in range(3):
        col0 = colorwheel[k0, i].astype(np.float32) / 255.0
        col1 = colorwheel[k1, i].astype(np.float32) / 255.0
        col = (1 - f) * col0 + f * col1
        col = np.where(rad <= 1, 1 - rad * (1 - col), col * 0.75)
        img[..., i] = col

    img[nan_mask, :] = 0
    return (img * 255.0).clip(0, 255).astype(np.uint8)


# ----------------------------
# 7) 输入支持：文件 or 目录
# ----------------------------
IMG_EXTS = (".png", ".jpg", ".jpeg", ".ppm", ".bmp")


def resolve_single_or_dir(path: str, kind: str):
    if os.path.isdir(path):
        return "dir", path, None, None
    if os.path.isfile(path):
        root = os.path.dirname(path)
        base = os.path.basename(path)
        return "file", root, [base], path
    raise FileNotFoundError(f"{kind} path not found: {path}")


def stats_flow(flow: np.ndarray):
    u = flow[..., 0].astype(np.float32)
    v = flow[..., 1].astype(np.float32)
    m = flow_mag(flow)
    return {
        "u_min": float(np.min(u)),
        "u_max": float(np.max(u)),
        "v_min": float(np.min(v)),
        "v_max": float(np.max(v)),
        "mag_min": float(np.min(m)),
        "mag_max": float(np.max(m)),
    }


def stats_sparse(flow: np.ndarray, mask: np.ndarray):
    u = flow[..., 0].astype(np.float32)
    v = flow[..., 1].astype(np.float32)
    if mask.sum() == 0:
        return {
            "count": 0,
            "u_min": None, "u_max": None,
            "v_min": None, "v_max": None,
            "mag_min": None, "mag_max": None,
        }
    uu = u[mask]
    vv = v[mask]
    mm = np.sqrt(uu*uu + vv*vv).astype(np.float32)
    return {
        "count": int(mask.sum()),
        "u_min": float(np.min(uu)),
        "u_max": float(np.max(uu)),
        "v_min": float(np.min(vv)),
        "v_max": float(np.max(vv)),
        "mag_min": float(np.min(mm)),
        "mag_max": float(np.max(mm)),
    }


def save_points_overlay(rgb_pil: Image.Image, mask: np.ndarray, out_path: str, stride: int = 1, radius: int = 1):
    """在 RGB 上画 mask 点位（不依赖 cv2）。"""
    from PIL import ImageDraw
    img = rgb_pil.copy()
    draw = ImageDraw.Draw(img)
    ys, xs = np.where(mask)
    if stride > 1:
        ys = ys[::stride]
        xs = xs[::stride]
    # 红点
    for y, x in zip(ys.tolist(), xs.tolist()):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(255, 0, 0))
    img.save(out_path)


def main():
    p = argparse.ArgumentParser()

    # 新增 lk_test
    p.add_argument("--mode", required=True, choices=["gtsample", "sparse", "lk_test"])

    p.add_argument("--rgb_dir", type=str, required=True, help="RGB dir OR single RGB file path")
    p.add_argument("--out_dir", type=str, required=True)

    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu", "mps"])
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--processing_resolution", type=int, default=768)
    p.add_argument("--ensemble_size", type=int, default=1)
    p.add_argument("--seed", type=int, default=2024)

    # 保留原参数（不改结构）
    p.add_argument("--t_min", type=float, default=0.1)
    p.add_argument("--t_max", type=float, default=1.0)

    # fixed-scale + clip
    p.add_argument("--shift_M", type=float, default=100.0, help="x_norm = clip(x+M,0.1,S)/S")
    p.add_argument("--scale_S", type=float, default=200.1, help="Fixed scale S (also used as clip max)")

    # gtsample
    p.add_argument("--gt_flow_dir", type=str, default=None, help="GT flow dir OR single .flo path")
    p.add_argument("--sample_k", type=int, default=2000)
    p.add_argument("--sample_seed", type=int, default=0)

    # sparse / lk_test
    p.add_argument("--sparse_flow", type=str, default=None, help="sparse flow .flo (LK sparse in lk_test)")
    p.add_argument("--mask", type=str, default=None, help="mask (.png/.npy)")

    # vis points
    p.add_argument("--points_vis_stride", type=int, default=1, help="Draw every Nth point for visualization")
    p.add_argument("--points_radius", type=int, default=1, help="Point radius in pixels")

    p.add_argument("--flow_color_clip", type=float, default=0.0,
                   help="If >0, use as max magnitude for flow color normalization; else use 99th percentile")

    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_u = os.path.join(args.out_dir, "pred_u")
    out_v = os.path.join(args.out_dir, "pred_v")
    out_flow = os.path.join(args.out_dir, "flow_uv")
    out_vis = os.path.join(args.out_dir, "vis")
    for d in [out_u, out_v, out_flow, out_vis]:
        os.makedirs(d, exist_ok=True)

    # pipeline
    from marigold_dc import MarigoldDepthCompletionPipeline
    import torch
    from diffusers import DDIMScheduler

    torch_dtype = torch.float32
    pipe = MarigoldDepthCompletionPipeline.from_pretrained(
        args.checkpoint, prediction_type="depth"
    ).to(args.device, dtype=torch_dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")

    rgb_mode, rgb_root, rgb_items, _ = resolve_single_or_dir(args.rgb_dir, "rgb")
    if rgb_mode == "file":
        rgb_list = rgb_items
    else:
        rgb_list = [f for f in os.listdir(rgb_root) if f.lower().endswith(IMG_EXTS)]
        rgb_list.sort()

    clip_val = None if args.flow_color_clip <= 0 else float(args.flow_color_clip)

    for fname in rgb_list:
        base = os.path.splitext(fname)[0]
        rgb_path = os.path.join(rgb_root, fname)
        if not os.path.exists(rgb_path):
            print(f"[Skip] missing rgb: {rgb_path}")
            continue

        image = Image.open(rgb_path).convert("RGB")

        # -----------------------------------------
        # 获取 flow + mask（多种模式）
        # -----------------------------------------
        gt_flow = None
        flow_lk = None  # 仅 lk_test 用于保存原 LK 稀疏

        if args.mode == "gtsample":
            if not args.gt_flow_dir:
                raise ValueError("--mode gtsample requires --gt_flow_dir")
            gt_mode, gt_root, _, gt_file = resolve_single_or_dir(args.gt_flow_dir, "gt_flow")
            if gt_mode == "file":
                gt_path = gt_file
            else:
                cand1 = os.path.join(gt_root, base + ".flo")
                cand2 = os.path.join(gt_root, base.replace("_img1", "") + "_flow.flo")
                gt_path = cand1 if os.path.exists(cand1) else cand2
            if not os.path.exists(gt_path):
                print(f"[Skip] missing gt flow: {gt_path}")
                continue

            gt_flow = read_flo(gt_path)
            H, W, _ = gt_flow.shape
            mask = sample_mask_from_gt(H, W, args.sample_k, seed=args.sample_seed + args.seed)
            flow_sparse = gt_flow.copy()  # 稀疏观测来自 GT
            save_mask_png(os.path.join(out_vis, base + f"_sample_mask_k{args.sample_k}.png"), mask)

        elif args.mode == "sparse":
            if not args.sparse_flow or not args.mask:
                raise ValueError("--mode sparse requires --sparse_flow and --mask")
            flow_sparse = read_flo(args.sparse_flow)
            mask = read_mask(args.mask).astype(bool)
            H, W, _ = flow_sparse.shape
            if mask.shape != (H, W):
                raise ValueError("mask shape mismatch")

        else:  # lk_test
            if not args.sparse_flow or not args.mask:
                raise ValueError("--mode lk_test requires --sparse_flow and --mask (LK sparse + mask)")
            if not args.gt_flow_dir:
                raise ValueError("--mode lk_test requires --gt_flow_dir (GT flow)")
            flow_lk = read_flo(args.sparse_flow)
            mask = read_mask(args.mask).astype(bool)
            H, W, _ = flow_lk.shape
            if mask.shape != (H, W):
                raise ValueError("mask shape mismatch")

            # load GT flow (single file or dir)
            gt_mode, gt_root, _, gt_file = resolve_single_or_dir(args.gt_flow_dir, "gt_flow")
            if gt_mode == "file":
                gt_path = gt_file
            else:
                cand1 = os.path.join(gt_root, base + ".flo")
                cand2 = os.path.join(gt_root, base.replace("_img1", "") + "_flow.flo")
                gt_path = cand1 if os.path.exists(cand1) else cand2
            if not os.path.exists(gt_path):
                print(f"[Skip] missing gt flow: {gt_path}")
                continue
            gt_flow = read_flo(gt_path)

            if gt_flow.shape != flow_lk.shape:
                raise ValueError("gt flow shape mismatch with lk flow")

            # 关键：用 GT 替换 LK 点位的数值（位置不变）
            flow_sparse = flow_lk.copy()
            flow_sparse[mask] = gt_flow[mask]

        # -----------------------------------------
        # 统计信息：GT min/max & Sparse min/max
        # -----------------------------------------
        stats = {
            "mode": args.mode,
            "rgb": rgb_path,
            "processing_resolution": args.processing_resolution,
            "num_inference_steps": args.num_inference_steps,
            "t_min": args.t_min,
            "t_max": args.t_max,
            "shift_M": float(args.shift_M),
            "scale_S": float(args.scale_S),
            "sample_k": args.sample_k if args.mode == "gtsample" else None,
            "sample_seed": args.sample_seed if args.mode == "gtsample" else None,
            "sparse_stats": stats_sparse(flow_sparse, mask),
            "gt_stats": None,
            "lk_epe": None,
        }
        if gt_flow is not None:
            stats["gt_stats"] = stats_flow(gt_flow)

        # 打印你要看的 min/max（方便你立即验证）
        if stats["gt_stats"] is not None:
            gs = stats["gt_stats"]
            print(f"[GT] u[{gs['u_min']:.3f},{gs['u_max']:.3f}]  v[{gs['v_min']:.3f},{gs['v_max']:.3f}]  |f|[{gs['mag_min']:.3f},{gs['mag_max']:.3f}]")
        ss = stats["sparse_stats"]
        print(f"[Sparse@mask={ss['count']}] u[{ss['u_min']:.3f},{ss['u_max']:.3f}]  v[{ss['v_min']:.3f},{ss['v_max']:.3f}]  |f|[{ss['mag_min']:.3f},{ss['mag_max']:.3f}]")

        # lk_test：计算 LK 点的 EPE（LK vs GT at mask）
        if args.mode == "lk_test":
            lk_uv = flow_lk[mask].astype(np.float32)
            gt_uv = gt_flow[mask].astype(np.float32)
            epe = np.sqrt(np.sum((lk_uv - gt_uv) ** 2, axis=1)).astype(np.float32)
            lk_epe = {
                "count": int(mask.sum()),
                "mean": float(np.mean(epe)) if epe.size > 0 else None,
                "median": float(np.median(epe)) if epe.size > 0 else None,
                "p90": float(np.percentile(epe, 90)) if epe.size > 0 else None,
                "max": float(np.max(epe)) if epe.size > 0 else None,
            }
            stats["lk_epe"] = lk_epe
            print(f"[LK EPE @mask={lk_epe['count']}] mean={lk_epe['mean']:.4f}  median={lk_epe['median']:.4f}  p90={lk_epe['p90']:.4f}  max={lk_epe['max']:.4f}")

            # 画 LK 点位
            save_points_overlay(
                rgb_pil=image,
                mask=mask,
                out_path=os.path.join(out_vis, base + "_lk_points.png"),
                stride=max(1, int(args.points_vis_stride)),
                radius=max(1, int(args.points_radius)),
            )

        # -----------------------------------------
        # 推理（固定比例归一化 + clip：0.1 ~ 200.1(=S)）
        # -----------------------------------------
        u = flow_sparse[..., 0].astype(np.float32)
        v = flow_sparse[..., 1].astype(np.float32)

        M = float(args.shift_M)
        S = float(args.scale_S)
        if S <= 1e-12:
            raise ValueError("--scale_S must be > 0")

        sparse_u_in = np.full_like(u, np.nan, dtype=np.float32)
        sparse_v_in = np.full_like(v, np.nan, dtype=np.float32)
        if mask.any():
            u_clip = np.clip(u[mask] + M, 0.1, S)
            v_clip = np.clip(v[mask] + M, 0.1, S)
            sparse_u_in[mask] = (u_clip / S).astype(np.float32)
            sparse_v_in[mask] = (v_clip / S).astype(np.float32)

        u_hat_pos = pipe(
            image=image,
            sparse_depth=sparse_u_in,
            num_inference_steps=args.num_inference_steps,
            processing_resolution=args.processing_resolution,
            ensemble_size=args.ensemble_size,
            seed=args.seed,
        )
        v_hat_pos = pipe(
            image=image,
            sparse_depth=sparse_v_in,
            num_inference_steps=args.num_inference_steps,
            processing_resolution=args.processing_resolution,
            ensemble_size=args.ensemble_size,
            seed=args.seed,
        )

        # 固定比例逆归一化
        u_hat = (u_hat_pos.astype(np.float32) * S - M).astype(np.float32)
        v_hat = (v_hat_pos.astype(np.float32) * S - M).astype(np.float32)

        flow_hat = np.stack([u_hat, v_hat], axis=-1).astype(np.float32)

        # -----------------------------------------
        # 输出：npy + 三张关键可视化（保持原输出）
        # -----------------------------------------
        np.save(os.path.join(out_u, base + ".npy"), u_hat.astype(np.float32))
        np.save(os.path.join(out_v, base + ".npy"), v_hat.astype(np.float32))
        np.save(os.path.join(out_flow, base + ".npy"), flow_hat)

        # mag 图
        mag = flow_mag(flow_hat)
        save_gray(os.path.join(out_vis, base + "_mag.png"), mag)

        # pred flow 可视化（模型输出）
        pred_rgb = flow_to_image_raft(flow_hat, clip_flow=clip_val)
        Image.fromarray(pred_rgb).save(os.path.join(out_vis, base + "_pred_flow_raft.png"))

        # sparse flow 可视化（当前输入稀疏：lk_test 下是 GT@LK点）
        sparse_vis = np.zeros_like(flow_sparse, dtype=np.float32)
        sparse_vis[mask] = flow_sparse[mask]
        sparse_rgb = flow_to_image_raft(sparse_vis, clip_flow=clip_val)
        Image.fromarray(sparse_rgb).save(os.path.join(out_vis, base + "_sparse_flow_raft.png"))

        # lk_test：额外输出原始 LK sparse 可视化 & GT@LK sparse 可视化
        if args.mode == "lk_test":
            lk_vis = np.zeros_like(flow_lk, dtype=np.float32)
            lk_vis[mask] = flow_lk[mask]
            lk_rgb = flow_to_image_raft(lk_vis, clip_flow=clip_val)
            Image.fromarray(lk_rgb).save(os.path.join(out_vis, base + "_lk_sparse_flow_raft.png"))

            gt_at_lk_vis = np.zeros_like(gt_flow, dtype=np.float32)
            gt_at_lk_vis[mask] = gt_flow[mask]
            gt_at_lk_rgb = flow_to_image_raft(gt_at_lk_vis, clip_flow=clip_val)
            Image.fromarray(gt_at_lk_rgb).save(os.path.join(out_vis, base + "_gt_at_lk_sparse_flow_raft.png"))

        # gt flow 可视化（如果有）
        if gt_flow is not None:
            gt_rgb = flow_to_image_raft(gt_flow.astype(np.float32), clip_flow=clip_val)
            Image.fromarray(gt_rgb).save(os.path.join(out_vis, base + "_gt_flow_raft.png"))

        # 保存统计信息
        with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print(f"[OK] saved vis to: {out_vis}")

        if rgb_mode == "file":
            break


if __name__ == "__main__":
    main()
