import os
import argparse
import numpy as np
from PIL import Image

import torch
import diffusers
from diffusers import DDIMScheduler, MarigoldDepthPipeline

diffusers.utils.logging.disable_progress_bar()


# -------------------------
# IO
# -------------------------
def read_flo(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, count=1)[0]
        if magic != 202021.25:
            raise ValueError(f"Invalid .flo file (magic={magic}) at {path}")
        w = np.fromfile(f, np.int32, count=1)[0]
        h = np.fromfile(f, np.int32, count=1)[0]
        data = np.fromfile(f, np.float32, count=2 * w * h)
        flow = data.reshape(h, w, 2).astype(np.float32)
    return flow


def write_flo(path: str, flow: np.ndarray):
    h, w, c = flow.shape
    assert c == 2
    with open(path, "wb") as f:
        np.array([202021.25], dtype=np.float32).tofile(f)
        np.array([w], dtype=np.int32).tofile(f)
        np.array([h], dtype=np.int32).tofile(f)
        flow.astype(np.float32).tofile(f)


def read_mask(path: str) -> np.ndarray:
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    return (m != 0)


# -------------------------
# Affine mapping from SPARSE points -> positive domain
# -------------------------
def compute_affine_from_sparse(vals: np.ndarray, t_min: float, t_max: float, eps: float = 1e-6):
    if vals.size == 0:
        return 1.0, 0.0
    x_min = float(np.min(vals))
    x_max = float(np.max(vals))
    rng = x_max - x_min
    if rng < eps:
        a = 1.0
        b = float(t_min - x_min)
        return a, b
    a = (t_max - t_min) / rng
    b = t_min - a * x_min
    return float(a), float(b)


def apply_affine_sparse_map(x_full: np.ndarray, mask: np.ndarray, a: float, b: float) -> np.ndarray:
    out = np.full_like(x_full, np.nan, dtype=np.float32)
    out[mask] = (a * x_full[mask] + b).astype(np.float32)
    return out


def invert_affine(x_hat: np.ndarray, a: float, b: float, eps: float = 1e-6) -> np.ndarray:
    if abs(a) < eps:
        return x_hat.astype(np.float32)
    return ((x_hat.astype(np.float32) - b) / a).astype(np.float32)


# -------------------------
# RAFT-like flow visualization
# -------------------------
def make_colorwheel():
    RY, YG, GC, CB, BM, MR = 15, 6, 4, 11, 13, 6
    ncols = RY + YG + GC + CB + BM + MR
    cw = np.zeros((ncols, 3), dtype=np.uint8)
    col = 0
    cw[0:RY, 0] = 255
    cw[0:RY, 1] = np.floor(255 * np.arange(0, RY) / RY).astype(np.uint8)
    col += RY
    cw[col:col+YG, 0] = np.floor(255 - 255 * np.arange(0, YG) / YG).astype(np.uint8)
    cw[col:col+YG, 1] = 255
    col += YG
    cw[col:col+GC, 1] = 255
    cw[col:col+GC, 2] = np.floor(255 * np.arange(0, GC) / GC).astype(np.uint8)
    col += GC
    cw[col:col+CB, 1] = np.floor(255 - 255 * np.arange(0, CB) / CB).astype(np.uint8)
    cw[col:col+CB, 2] = 255
    col += CB
    cw[col:col+BM, 2] = 255
    cw[col:col+BM, 0] = np.floor(255 * np.arange(0, BM) / BM).astype(np.uint8)
    col += BM
    cw[col:col+MR, 2] = np.floor(255 - 255 * np.arange(0, MR) / MR).astype(np.uint8)
    cw[col:col+MR, 0] = 255
    return cw


def flow_to_image_raft(flow_uv: np.ndarray, clip_flow: float = 0.0):
    u = flow_uv[..., 0].astype(np.float32)
    v = flow_uv[..., 1].astype(np.float32)
    rad = np.sqrt(u*u + v*v)
    if clip_flow <= 0:
        clip_flow = float(np.percentile(rad, 99.0))
    clip_flow = max(clip_flow, 1e-6)
    u = u / clip_flow
    v = v / clip_flow
    rad = np.sqrt(u*u + v*v)
    a = np.arctan2(-v, -u) / np.pi
    cw = make_colorwheel()
    ncols = cw.shape[0]
    fk = (a + 1) / 2 * (ncols - 1)
    k0 = np.floor(fk).astype(np.int32)
    k1 = (k0 + 1) % ncols
    f = fk - k0
    img = np.zeros((u.shape[0], u.shape[1], 3), dtype=np.float32)
    for i in range(3):
        col0 = cw[k0, i].astype(np.float32) / 255.0
        col1 = cw[k1, i].astype(np.float32) / 255.0
        col = (1 - f) * col0 + f * col1
        col = np.where(rad <= 1, 1 - rad * (1 - col), col * 0.75)
        img[..., i] = col
    return (img * 255.0).clip(0, 255).astype(np.uint8)


# -------------------------
# Marigold-DC pipeline (fixed dtype for guidance backward)
# -------------------------
class MarigoldDepthCompletionPipeline(MarigoldDepthPipeline):
    @torch.no_grad()
    def _get_empty_text(self):
        if getattr(self, "empty_text_embedding", None) is None:
            device = self._execution_device
            text_inputs = self.tokenizer(
                "", padding="do_not_pad",
                max_length=self.tokenizer.model_max_length,
                truncation=True, return_tensors="pt"
            )
            text_input_ids = text_inputs.input_ids.to(device)
            self.empty_text_embedding = self.text_encoder(text_input_ids)[0]  # [1,2,1024]
        return self.empty_text_embedding

    def __call__(
        self, image: Image.Image, sparse_depth: np.ndarray,
        num_inference_steps: int = 50, ensemble_size: int = 1,
        processing_resolution: int = 768, seed: int = 2024,
        inner_lr: float = 0.05,
    ) -> np.ndarray:
        device = self._execution_device
        generator = torch.Generator(device=device).manual_seed(seed)

        empty_text = self._get_empty_text()

        image_t, padding, original_resolution = self.image_processor.preprocess(
            image, processing_resolution=processing_resolution, device=device, dtype=self.dtype
        )

        if sparse_depth.shape != original_resolution:
            raise ValueError(f"sparse_depth shape {sparse_depth.shape} != image shape {original_resolution}")

        # encode image + init pred latent
        with torch.no_grad():
            image_latent, pred_latent = self.prepare_latents(image_t, None, generator, ensemble_size, 1)

        # sparse depth: float32, NaN missing
        sparse_depth_t = torch.from_numpy(sparse_depth).to(device=device, dtype=torch.float32)[None, None]
        sparse_mask = ~torch.isnan(sparse_depth_t)
        sparse_depth_t = torch.nan_to_num(sparse_depth_t, nan=0.0)

        def latent_to_metric(latent: torch.Tensor) -> torch.Tensor:
            # IMPORTANT: return float32 for stable loss/backward
            pred = self.decode_prediction(latent.to(dtype=self.dtype))  # decode uses pipe dtype
            pred = self.image_processor.unpad_image(pred, padding)
            pred = self.image_processor.resize_antialias(pred, original_resolution, "bilinear", is_aa=False)
            return pred.float()

        def loss_l1l2(inp: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.l1_loss(inp, tgt) + torch.nn.functional.mse_loss(inp, tgt)

        self.scheduler.set_timesteps(num_inference_steps, device=device)

        ensemble_preds = []
        for e in range(ensemble_size):
            cur_img_lat = image_latent[e:e+1]  # pipe dtype (bf16/float32)

            # IMPORTANT: optimize latent in float32 (even if model is bf16)
            cur_pred_lat = pred_latent[e:e+1].float()
            cur_pred_lat = torch.nn.Parameter(cur_pred_lat)

            opt = torch.optim.Adam([{"params": [cur_pred_lat], "lr": inner_lr}])

            for t in self.scheduler.timesteps:
                opt.zero_grad(set_to_none=True)

                # UNet forward in model dtype
                pred_in = cur_pred_lat.to(dtype=self.dtype)
                batch_lat = torch.cat([cur_img_lat, pred_in], dim=1)
                noise = self.unet(batch_lat, t, encoder_hidden_states=empty_text, return_dict=False)[0]

                # scheduler step MUST run in float32 latent space
                step_out = self.scheduler.step(noise.float(), t, cur_pred_lat, generator=generator)
                x0 = step_out.pred_original_sample  # float32

                metric = latent_to_metric(x0)
                loss = loss_l1l2(metric[sparse_mask], sparse_depth_t[sparse_mask])
                loss.backward()

                opt.step()

                # regular diffusion update (float32 latent)
                with torch.no_grad():
                    cur_pred_lat.data = step_out.prev_sample

            with torch.no_grad():
                pred = latent_to_metric(cur_pred_lat.detach())
                ensemble_preds.append(pred)

        if ensemble_size > 1:
            pred = torch.cat(ensemble_preds, dim=0).median(dim=0, keepdim=True).values
        else:
            pred = ensemble_preds[0]

        pred = self.image_processor.pt_to_numpy(pred)  # [1,H,W,1]
        self.maybe_free_model_hooks()
        return pred.squeeze()


def epe(flow_pred: np.ndarray, flow_gt: np.ndarray) -> float:
    diff = flow_pred - flow_gt
    return float(np.mean(np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_checkpoint", type=str, required=True)
    ap.add_argument("--u_ckpt", type=str, required=True)
    ap.add_argument("--v_ckpt", type=str, required=True)

    ap.add_argument("--rgb", type=str, required=True)
    ap.add_argument("--sparse_flow", type=str, required=True)
    ap.add_argument("--mask", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--gt_flow", type=str, default="", help="optional gt flow for EPE")

    ap.add_argument("--num_inference_steps", type=int, default=50)
    ap.add_argument("--processing_resolution", type=int, default=768)
    ap.add_argument("--ensemble_size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--inner_lr", type=float, default=0.05)

    ap.add_argument("--t_min", type=float, default=0.1)
    ap.add_argument("--t_max", type=float, default=1.0)

    ap.add_argument("--flow_color_clip", type=float, default=0.0)
    ap.add_argument("--write_flo", action="store_true")
    ap.add_argument("--use_full_precision", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if args.use_full_precision else torch.bfloat16

    # --- load U model ---
    pipe_u = MarigoldDepthCompletionPipeline.from_pretrained(
        args.base_checkpoint, prediction_type="depth"
    ).to(device, dtype=dtype)
    pipe_u.scheduler = DDIMScheduler.from_config(pipe_u.scheduler.config, timestep_spacing="trailing")
    ck_u = torch.load(args.u_ckpt, map_location="cpu")
    pipe_u.unet.load_state_dict(ck_u["unet"], strict=True)
    pipe_u.unet.eval()

    # --- load V model ---
    pipe_v = MarigoldDepthCompletionPipeline.from_pretrained(
        args.base_checkpoint, prediction_type="depth"
    ).to(device, dtype=dtype)
    pipe_v.scheduler = DDIMScheduler.from_config(pipe_v.scheduler.config, timestep_spacing="trailing")
    ck_v = torch.load(args.v_ckpt, map_location="cpu")
    pipe_v.unet.load_state_dict(ck_v["unet"], strict=True)
    pipe_v.unet.eval()

    # inputs
    image = Image.open(args.rgb).convert("RGB")
    sp_flow = read_flo(args.sparse_flow)  # HxWx2
    mask = read_mask(args.mask)          # HxW bool

    u = sp_flow[..., 0].astype(np.float32)
    v = sp_flow[..., 1].astype(np.float32)

    u_obs = u[mask]
    v_obs = v[mask]

    a_u, b_u = compute_affine_from_sparse(u_obs, args.t_min, args.t_max)
    a_v, b_v = compute_affine_from_sparse(v_obs, args.t_min, args.t_max)

    sparse_u_in = apply_affine_sparse_map(u, mask, a_u, b_u)
    sparse_v_in = apply_affine_sparse_map(v, mask, a_v, b_v)

    # inference in positive domain
    u_hat_pos = pipe_u(
        image=image,
        sparse_depth=sparse_u_in,
        num_inference_steps=args.num_inference_steps,
        processing_resolution=args.processing_resolution,
        ensemble_size=args.ensemble_size,
        seed=args.seed,
        inner_lr=args.inner_lr,
    )
    v_hat_pos = pipe_v(
        image=image,
        sparse_depth=sparse_v_in,
        num_inference_steps=args.num_inference_steps,
        processing_resolution=args.processing_resolution,
        ensemble_size=args.ensemble_size,
        seed=args.seed,
        inner_lr=args.inner_lr,
    )

    # invert affine back to original u/v
    u_hat = invert_affine(u_hat_pos, a_u, b_u)
    v_hat = invert_affine(v_hat_pos, a_v, b_v)

    flow_hat = np.stack([u_hat, v_hat], axis=-1).astype(np.float32)

    np.save(os.path.join(args.out_dir, "pred_flow.npy"), flow_hat)
    if args.write_flo:
        write_flo(os.path.join(args.out_dir, "pred_flow.flo"), flow_hat)

    vis = flow_to_image_raft(flow_hat, clip_flow=args.flow_color_clip)
    Image.fromarray(vis).save(os.path.join(args.out_dir, "pred_flow_raft.png"))

    print("[OK] saved:", args.out_dir)
    print(f"affine_u: a={a_u:.6f} b={b_u:.6f} | affine_v: a={a_v:.6f} b={b_v:.6f}")

    if args.gt_flow and os.path.exists(args.gt_flow):
        gt = read_flo(args.gt_flow)
        print(f"[EPE] {epe(flow_hat, gt):.6f}")


if __name__ == "__main__":
    main()
