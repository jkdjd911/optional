import argparse
import numpy as np
import os
from PIL import Image


# ----------------------------
# .flo reader (Middlebury)
# ----------------------------
def read_flo(path):
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, count=1)[0]
        if magic != 202021.25:
            raise ValueError(f"Invalid .flo file: {path}")
        w = np.fromfile(f, np.int32, count=1)[0]
        h = np.fromfile(f, np.int32, count=1)[0]
        data = np.fromfile(f, np.float32, count=2 * w * h)
    return data.reshape(h, w, 2).astype(np.float32)


# ----------------------------
# mask reader (.png / .npy)
# ----------------------------
def read_mask(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        m = np.load(path)
        return (m != 0)
    img = np.array(Image.open(path))
    if img.ndim == 3:
        img = img[..., 0]
    return (img != 0)


# ----------------------------
# stats helpers
# ----------------------------
def flow_mag(flow):
    return np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)


def stats_full(flow):
    u = flow[..., 0]
    v = flow[..., 1]
    m = flow_mag(flow)
    return {
        "u_min": float(u.min()),
        "u_max": float(u.max()),
        "v_min": float(v.min()),
        "v_max": float(v.max()),
        "mag_min": float(m.min()),
        "mag_max": float(m.max()),
    }


def stats_masked(flow, mask):
    if mask.sum() == 0:
        return None
    u = flow[..., 0][mask]
    v = flow[..., 1][mask]
    m = np.sqrt(u * u + v * v)
    return {
        "count": int(mask.sum()),
        "u_min": float(u.min()),
        "u_max": float(u.max()),
        "v_min": float(v.min()),
        "v_max": float(v.max()),
        "mag_min": float(m.min()),
        "mag_max": float(m.max()),
    }


def print_stats(name, s):
    if s is None:
        print(f"[{name}] EMPTY")
        return
    if "count" in s:
        print(
            f"[{name}@{s['count']}] "
            f"u:[{s['u_min']:.3f},{s['u_max']:.3f}]  "
            f"v:[{s['v_min']:.3f},{s['v_max']:.3f}]  "
            f"|f|:[{s['mag_min']:.3f},{s['mag_max']:.3f}]"
        )
    else:
        print(
            f"[{name}] "
            f"u:[{s['u_min']:.3f},{s['u_max']:.3f}]  "
            f"v:[{s['v_min']:.3f},{s['v_max']:.3f}]  "
            f"|f|:[{s['mag_min']:.3f},{s['mag_max']:.3f}]"
        )


# ----------------------------
# main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_flow", required=True, help="GT flow .flo")
    ap.add_argument("--sparse_flow", required=True, help="Sparse flow .flo")
    ap.add_argument("--mask", default=None, help="Mask (.png or .npy). If None, use non-zero sparse flow.")
    args = ap.parse_args()

    gt = read_flo(args.gt_flow)
    sp = read_flo(args.sparse_flow)

    if gt.shape != sp.shape:
        raise ValueError("GT flow and sparse flow shape mismatch")

    H, W, _ = gt.shape

    if args.mask is not None:
        mask = read_mask(args.mask)
        if mask.shape != (H, W):
            raise ValueError("Mask shape mismatch")
    else:
        # fallback: any non-zero sparse vector is treated as valid
        mask = np.linalg.norm(sp, axis=2) > 0

    print("=== MIN / MAX STATISTICS ===")

    print_stats("GT full frame", stats_full(gt))
    print_stats("GT @sparse pts", stats_masked(gt, mask))
    print_stats("Sparse flow", stats_masked(sp, mask))


if __name__ == "__main__":
    main()
