
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
批量对数据集的首帧（*_img1.*）运行 SAM（SAM2优先，SAM1回退），导出实例ID/边界/置信度等，保存路径镜像输入层级。

适配 FlyingChairs / Sintel / 自定义层级（只要文件名包含 *_img1.* 即可）。

输出（每个样本目录下，以 {base} 去掉 _img1 后缀为准）：
  {base}_inst_id.npy          # int32 [H,W], 0=背景
  {base}_inst_id.png          # 伪彩上色（调色板）
  {base}_boundary.png         # 0/255 边界
  {base}_conf.npy             # float16 [H,W]，由边界生成的置信度场
  {base}_masks.npz            # （可选）bool [K,H,W]
  {base}_amg_meta.json        # （可选）实例元信息
  debug/{base}_edge_overlay.png# （可选）边界叠加可视化

用法（SAM2，与你环境一致的默认路径）：
  python preprocess_sam_instances.py \
    --root /path/to/FlyingChairs_release/data \
    --out  /path/to/aux/FlyingChairs_SAM \
    --mode sam2 --sam-root /home/wdh/optional/segraft \
    --sam2-cfg configs/sam2.1/sam2.1_hiera_l.yaml \
    --sam2-ckpt /home/wdh/optional/segraft/segment_anything/checkpoints/sam2.1_hiera_large.pt \
    --device cuda --resize-short 640 \
    --points-per-side 24 --pred-iou 0.90 --stability 0.94 --min-region 512 \
    --topk 150 --edge-tau 1.25 --edge-wmin 0.6 --save-viz --save-meta
"""

import os, sys, json, argparse, glob, re
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import cv2
from tqdm import tqdm

IMG_EXTS = [".ppm", ".png", ".jpg", ".jpeg", ".bmp"]

# -------------------- 基础工具 --------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def stem_base_from_img1(img1_path: str) -> str:
    """00001_img1.png -> 00001"""
    return re.sub(r'_img1$', '', Path(img1_path).stem)

def colorize_inst_id(inst_id: np.ndarray) -> np.ndarray:
    h, w = inst_id.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    rng = np.random.default_rng(1234)
    for k in np.unique(inst_id):
        if k == 0:
            continue
        out[inst_id == k] = rng.integers(0, 255, size=3, dtype=np.uint8)
    return out

def draw_boundary_from_inst(inst_id: np.ndarray) -> np.ndarray:
    H, W = inst_id.shape
    boundary = np.zeros((H, W), dtype=np.uint8)
    for k in np.unique(inst_id):
        if k == 0:
            continue
        seg = (inst_id == k).astype(np.uint8)
        if seg.sum() == 0:
            continue
        cnts, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(boundary, cnts, -1, 255, thickness=1)
    return boundary

def make_conf_from_boundary(boundary: np.ndarray, tau: float = 1.25, wmin: float = 0.6) -> np.ndarray:
    """从边界（0/255）生成稠密置信图：conf = (1-wmin)*exp(-dist/tau)+wmin，返回 float16"""
    dist = cv2.distanceTransform((boundary == 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
    conf = (1.0 - wmin) * np.exp(-dist / max(tau, 1e-6)) + wmin
    return conf.astype(np.float16)

def overlay_edges_on_image(img_bgr: np.ndarray, edge_mask: np.ndarray) -> np.ndarray:
    out = img_bgr.astype(np.float32)
    red = np.zeros_like(out); red[..., 2] = 255.0
    alpha = ((edge_mask > 0).astype(np.float32) * 0.7)[..., None]
    blended_src = 0.3 * out + 0.7 * red
    out = out * (1.0 - alpha) + blended_src * alpha
    return out.astype(np.uint8)

# -------------------- SAM 动态导入与构建 --------------------
def try_import_sam_modules(sam_root: str) -> Dict[str, Any]:
    if sam_root and sam_root not in sys.path:
        sys.path.insert(0, sam_root)
    mods: Dict[str, Any] = {}
    try:
        from segment_anything.sam2.build_sam import build_sam2
        from segment_anything.sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        mods["build_sam2"] = build_sam2
        mods["SAM2AutomaticMaskGenerator"] = SAM2AutomaticMaskGenerator
    except Exception:
        pass
    try:
        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
        mods["sam_model_registry"] = sam_model_registry
        mods["SamAutomaticMaskGenerator"] = SamAutomaticMaskGenerator
    except Exception:
        pass
    return mods

def build_amg(args, mods: Dict[str, Any]):
    amg = None
    mode_used = None
    if args.mode in ("sam2", "auto") and "build_sam2" in mods:
        try:
            build_sam2 = mods["build_sam2"]
            SAM2AutomaticMaskGenerator = mods["SAM2AutomaticMaskGenerator"]
            model = build_sam2(args.sam2_cfg, args.sam2_ckpt, device=args.device)
            amg = SAM2AutomaticMaskGenerator(
                model,
                points_per_side=args.points_per_side,
                pred_iou_thresh=args.pred_iou,
                stability_score_thresh=args.stability,
                min_mask_region_area=args.min_region
            )
            mode_used = "sam2"
            return amg, mode_used
        except Exception as e:
            print(f"[WARN] SAM2 初始化失败：{e}")
    if args.mode in ("sam1", "auto") and "sam_model_registry" in mods:
        try:
            if not args.sam1_checkpoint:
                raise RuntimeError("需要 --sam1-checkpoint 指向 sam_vit_*.pth")
            sam_model_registry = mods["sam_model_registry"]
            SamAutomaticMaskGenerator = mods["SamAutomaticMaskGenerator"]
            model = sam_model_registry[args.sam1_arch](checkpoint=args.sam1_checkpoint)
            if args.device == "cuda":
                import torch
                if torch.cuda.is_available():
                    model.to("cuda")
                else:
                    print("[WARN] CUDA 不可用，SAM(v1) 将在 CPU 上运行")
            amg = SamAutomaticMaskGenerator(
                model=model,
                points_per_side=args.points_per_side,
                pred_iou_thresh=args.pred_iou,
                stability_score_thresh=args.stability,
                min_mask_region_area=args.min_region
            )
            mode_used = "sam1"
            return amg, mode_used
        except Exception as e:
            print(f"[WARN] SAM(v1) 初始化失败：{e}")
    return None, None

# -------------------- 实例后处理（Top-K + 放大） --------------------
def upsample_bool(seg_small: np.ndarray, out_w: int, out_h: int, scale: float) -> np.ndarray:
    if scale == 1.0:
        return seg_small.astype(bool)
    seg_u = cv2.resize(seg_small.astype(np.uint8) * 255, (out_w, out_h), interpolation=cv2.INTER_NEAREST) > 0
    return seg_u

def select_topk_masks(masks: List[Dict[str, Any]], H: int, W: int, min_region: int, K: int, lambda_b: float) -> List[Dict[str, Any]]:
    scored = []
    for m in masks:
        seg = m.get("segmentation", None)
        if seg is None:
            continue
        area = int(seg.astype(np.uint8).sum())
        if area < min_region:
            continue
        cnts, _ = cv2.findContours(seg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        boundary_len = sum(len(c) for c in cnts)
        # 边界偏好排序：score * log(1+area) * (1 + λ * boundary_ratio)
        rank = float(m.get("score", 0.0)) * np.log1p(area) * (1.0 + lambda_b * (boundary_len / (np.sqrt(area) + 1e-6)))
        scored.append((rank, m))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored[:K]] if (K > 0) else [m for _, m in scored]

# -------------------- 数据集扫描（找 *_img1.*） --------------------
def list_img1_files(root: str) -> List[str]:
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(root, "**", f"*__img1{ext}".replace("__", "")), recursive=True))
    # 兼容无下划线匹配误差
    files = sorted(files)
    return files

# -------------------- 主处理 --------------------
def process_dataset(args):
    root = os.path.abspath(args.root)
    out_root = os.path.abspath(args.out)
    ensure_dir(out_root)

    # 读入 SAM
    mods = try_import_sam_modules(args.sam_root)
    amg, mode_used = build_amg(args, mods)
    if amg is None:
        raise RuntimeError("未能初始化 SAM/SAM2 自动分割器，请检查 --sam-root/权重/依赖。")

    img1_list = list_img1_files(root)
    if len(img1_list) == 0:
        print(f"[WARN] 在 {root} 下未找到 *_img1.*")
        return

    print(f"[INFO] Found {len(img1_list)} img1 files. SAM mode = {mode_used}")

    for img1_path in tqdm(img1_list, desc="SAM-Instances"):
        try:
            img_bgr = cv2.imread(img1_path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                print(f"[WARN] 读取失败：{img1_path}")
                continue
            H, W = img_bgr.shape[:2]

            # 可选：分割前下采样
            scale = 1.0
            if args.resize_short > 0:
                short = min(H, W)
                if short > args.resize_short:
                    scale = args.resize_short / float(short)
                    new_w = int(round(W * scale))
                    new_h = int(round(H * scale))
                    img_small = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                else:
                    img_small = img_bgr.copy()
                    scale = 1.0
            else:
                img_small = img_bgr

            # 运行 AMG
            img_rgb_small = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
            masks = amg.generate(img_rgb_small)
            if not masks:
                masks = []

            # Top-K 边界偏好筛选（在小图尺度）
            masks = select_topk_masks(masks, img_small.shape[0], img_small.shape[1],
                                      min_region=args.min_region, K=args.topk, lambda_b=args.lambda_b)

            # 组装 inst_id / masks_stack（上采样回原图）
            inst_id = np.zeros((H, W), dtype=np.int32)
            mask_list: List[np.ndarray] = []
            meta_list: List[Dict[str, Any]] = []
            cur_id = 0
            for m in masks:
                seg_small = m.get("segmentation", None)
                if seg_small is None:
                    continue
                seg = upsample_bool(seg_small, W, H, scale)
                area = int(seg.sum())
                if area < args.min_region:
                    continue
                cur_id += 1
                inst_id[(inst_id == 0) & seg] = cur_id
                if args.save_masks:
                    mask_list.append(seg)
                if args.save_meta:
                    meta_list.append({"id": cur_id, "score": float(m.get("score", 0.0)), "area": area})

            boundary = draw_boundary_from_inst(inst_id)
            conf = make_conf_from_boundary(boundary, tau=args.edge_tau, wmin=args.edge_wmin)

            # 保存（镜像层级）
            rel = os.path.relpath(img1_path, root)
            save_dir = os.path.join(out_root, os.path.dirname(rel))
            ensure_dir(save_dir)

            base = stem_base_from_img1(img1_path)
            p_instnpy = os.path.join(save_dir, f"{base}_inst_id.npy")
            p_instpng = os.path.join(save_dir, f"{base}_inst_id.png")
            p_bdy     = os.path.join(save_dir, f"{base}_boundary.png")
            p_conf    = os.path.join(save_dir, f"{base}_conf.npy")

            np.save(p_instnpy, inst_id)
            cv2.imwrite(p_instpng, colorize_inst_id(inst_id))
            cv2.imwrite(p_bdy, boundary)
            np.save(p_conf, conf)  # float16

            if args.save_masks:
                if len(mask_list) > 0:
                    masks_stack = np.stack(mask_list, axis=0).astype(bool)
                else:
                    masks_stack = np.zeros((0, H, W), dtype=bool)
                np.savez_compressed(os.path.join(save_dir, f"{base}_masks.npz"), masks=masks_stack)

            if args.save_meta:
                with open(os.path.join(save_dir, f"{base}_amg_meta.json"), "w", encoding="utf-8") as f:
                    json.dump({"mode_used": mode_used, "items": meta_list}, f, ensure_ascii=False, indent=2)

            if args.save_viz:
                dbg = os.path.join(save_dir, "debug"); ensure_dir(dbg)
                overlay = overlay_edges_on_image(img_bgr, boundary)
                cv2.imwrite(os.path.join(dbg, f"{base}_edge_overlay.png"), overlay)

        except Exception as e:
            print(f"[ERR] 处理失败：{img1_path} -> {e}")

# -------------------- CLI --------------------
def parse_args():
    ap = argparse.ArgumentParser(description="批量 SAM 实例预处理：输出 inst_id/boundary/conf 等供 diffusion 训练用")
    ap.add_argument("--root", required=True, help="数据集根（递归查找 *_img1.*）")
    ap.add_argument("--out", required=True, help="输出根目录（镜像层级）")

    # SAM 导入/模式
    ap.add_argument("--sam-root", type=str, default="", help="SAM/SAM2 仓库根目录，加入 PYTHONPATH")
    ap.add_argument("--mode", type=str, default="auto", choices=["auto", "sam2", "sam1"], help="优先使用模式")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda","cpu"], help="推理设备")

    # SAM2
    ap.add_argument("--sam2-cfg", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--sam2-ckpt", type=str, default="/home/wdh/optional/segraft/segment_anything/checkpoints/sam2.1_hiera_large.pt")

    # SAM1
    ap.add_argument("--sam1-checkpoint", type=str, default="", help="sam_vit_*.pth")
    ap.add_argument("--sam1-arch", type=str, default="vit_h", choices=["vit_h","vit_l","vit_b"])

    # AMG 超参与 Top-K 控制
    ap.add_argument("--points-per-side", type=int, default=24)
    ap.add_argument("--pred-iou", type=float, default=0.90)
    ap.add_argument("--stability", type=float, default=0.94)
    ap.add_argument("--min-region", type=int, default=512)
    ap.add_argument("--topk", type=int, default=150, help="保留的实例上限（0=不限）")
    ap.add_argument("--lambda-b", type=float, default=0.5, help="边界偏好系数（Top-K 排序用）")

    # 速度/尺寸
    ap.add_argument("--resize-short", type=int, default=640, help="分割前把短边缩放到此尺寸（0=不缩放）")

    # 置信图参数
    ap.add_argument("--edge-tau", type=float, default=1.25)
    ap.add_argument("--edge-wmin", type=float, default=0.6)

    # 额外输出
    ap.add_argument("--save-masks", action="store_true")
    ap.add_argument("--save-meta", action="store_true")
    ap.add_argument("--save-viz", action="store_true")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    process_dataset(args)
