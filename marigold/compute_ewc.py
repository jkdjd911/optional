
import os
import argparse
import random
from glob import glob
from typing import Dict, List

import torch
import torch.nn.functional as F
from PIL import Image

import diffusers
from diffusers import DDIMScheduler, MarigoldDepthPipeline

diffusers.utils.logging.disable_progress_bar()


def list_images(rgb_dir: str) -> List[str]:
    # FlyingChairs: *_img1.ppm
    exts = (".ppm", ".png", ".jpg", ".jpeg", ".webp")
    files = [p for p in glob(os.path.join(rgb_dir, "*")) if p.lower().endswith(exts)]
    if len(files) == 0:
        raise FileNotFoundError(f"No images found in {rgb_dir}")
    return sorted(files)


@torch.no_grad()
def depth_pred(pipe: MarigoldDepthPipeline, img_pil: Image.Image, processing_resolution: int, num_steps: int, seed: int):
    """
    Produce a depth prediction tensor in metric/affine space (whatever pipe.decode_prediction returns after unpad+resize).
    Output: [1,1,H,W] float32 on device.
    """
    device = pipe._execution_device
    generator = torch.Generator(device=device).manual_seed(seed)

    image_t, padding, original_resolution = pipe.image_processor.preprocess(
        img_pil, processing_resolution=processing_resolution, device=device, dtype=pipe.dtype
    )  # [1,3,PPH,PPW]

    pipe.scheduler.set_timesteps(num_steps, device=device)

    # empty text embedding
    text_inputs = pipe.tokenizer(
        "", padding="do_not_pad",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True, return_tensors="pt"
    )
    text_input_ids = text_inputs.input_ids.to(device)
    empty_text = pipe.text_encoder(text_input_ids)[0]  # [1,2,1024]

    image_latent, pred_latent = pipe.prepare_latents(image_t, None, generator, ensemble_size=1, batch_size=1)
    current_image_latent = image_latent[:1]
    current_pred_latent = pred_latent[:1]

    for t in pipe.scheduler.timesteps:
        batch_latent = torch.cat([current_image_latent, current_pred_latent], dim=1)
        noise = pipe.unet(batch_latent, t, encoder_hidden_states=empty_text, return_dict=False)[0]
        current_pred_latent = pipe.scheduler.step(noise, t, current_pred_latent, generator=generator).prev_sample

    # decode
    depth_like = pipe.decode_prediction(current_pred_latent)  # expected [1,1,PPH,PPW]
    depth_like = pipe.image_processor.unpad_image(depth_like, padding)
    depth_like = pipe.image_processor.resize_antialias(depth_like, original_resolution, "bilinear", is_aa=False)
    return depth_like.to(dtype=torch.float32)  # [1,1,H,W]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb_dir", type=str, required=True, help="Directory containing RGB images (e.g. Chairs data dir)")
    ap.add_argument("--checkpoint", type=str, required=True, help="Marigold depth checkpoint path or hf id")

    ap.add_argument("--out_file", type=str, required=True, help="Output ewc_pack.pt")
    ap.add_argument("--num_samples", type=int, default=500, help="How many images to sample")
    ap.add_argument("--shuffle", action="store_true", help="Shuffle image list before sampling")

    ap.add_argument("--processing_resolution", type=int, default=768)
    ap.add_argument("--num_inference_steps", type=int, default=10, help="Fisher calc can use fewer steps for speed")
    ap.add_argument("--seed", type=int, default=2024)

    ap.add_argument("--use_full_precision", action="store_true")
    ap.add_argument("--max_params_mb", type=int, default=2000, help="Safety cap; reduce if you run out of RAM")

    # which params to regularize
    ap.add_argument("--prefixes", type=str, default="unet", help="Comma-separated prefixes, e.g. 'unet' or 'unet,vae'")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float32 if args.use_full_precision else torch.bfloat16

    pipe = MarigoldDepthPipeline.from_pretrained(args.checkpoint, prediction_type="depth").to(device, dtype=torch_dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")

    # Freeze everything; we only need gradients for selected params during fisher accumulation
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.unet.requires_grad_(True)

    # choose which params to include
    prefixes = tuple([s.strip() for s in args.prefixes.split(",") if s.strip()])
    named_params = [(n, p) for n, p in pipe.named_parameters() if n.startswith(prefixes) and p.requires_grad]

    if len(named_params) == 0:
        raise ValueError(f"No parameters matched prefixes={prefixes}. Check args.prefixes and model param names.")

    # store theta_old
    theta_old: Dict[str, torch.Tensor] = {n: p.detach().cpu().clone() for n, p in named_params}

    # fisher accumulators (on CPU to save GPU memory)
    fisher: Dict[str, torch.Tensor] = {n: torch.zeros_like(p.detach().cpu(), dtype=torch.float32) for n, p in named_params}

    # list images
    imgs = list_images(args.rgb_dir)
    if args.shuffle:
        random.seed(args.seed)
        random.shuffle(imgs)
    imgs = imgs[: min(args.num_samples, len(imgs))]

    print(f"[EWC] device={device} dtype={torch_dtype} | images={len(imgs)} | prefixes={prefixes}")
    print(f"[EWC] num_inference_steps={args.num_inference_steps} processing_resolution={args.processing_resolution}")

    pipe.train()  # enable grads in UNet

    for i, path in enumerate(imgs):
        # load PIL
        img = Image.open(path).convert("RGB")

        # ---- teacher prediction (old model output) ----
        with torch.no_grad():
            d_old = depth_pred(
                pipe, img,
                processing_resolution=args.processing_resolution,
                num_steps=args.num_inference_steps,
                seed=args.seed + i
            ).detach()  # [1,1,H,W] float32

        # ---- student prediction (same model, but we compute grad of "match old output") ----
        # Re-run forward with grad enabled:
        # We do the same depth_pred procedure but without torch.no_grad(), and compute L1(d_cur, d_old)
        device_exec = pipe._execution_device
        generator = torch.Generator(device=device_exec).manual_seed(args.seed + i)

        image_t, padding, original_resolution = pipe.image_processor.preprocess(
            img, processing_resolution=args.processing_resolution, device=device_exec, dtype=pipe.dtype
        )

        pipe.scheduler.set_timesteps(args.num_inference_steps, device=device_exec)

        text_inputs = pipe.tokenizer(
            "", padding="do_not_pad",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True, return_tensors="pt"
        )
        text_input_ids = text_inputs.input_ids.to(device_exec)
        empty_text = pipe.text_encoder(text_input_ids)[0].detach()  # detach text encoder

        image_latent, pred_latent = pipe.prepare_latents(image_t, None, generator, ensemble_size=1, batch_size=1)
        current_image_latent = image_latent[:1].detach()
        current_pred_latent = pred_latent[:1]  # keep grad through UNet, not through latents

        for t in pipe.scheduler.timesteps:
            batch_latent = torch.cat([current_image_latent, current_pred_latent], dim=1)
            noise = pipe.unet(batch_latent, t, encoder_hidden_states=empty_text, return_dict=False)[0]
            current_pred_latent = pipe.scheduler.step(noise, t, current_pred_latent, generator=generator).prev_sample

        d_cur = pipe.decode_prediction(current_pred_latent)
        d_cur = pipe.image_processor.unpad_image(d_cur, padding)
        d_cur = pipe.image_processor.resize_antialias(d_cur, original_resolution, "bilinear", is_aa=False)
        d_cur = d_cur.to(dtype=torch.float32)

        # resize teacher to match (safety)
        if d_old.shape != d_cur.shape:
            d_old_rs = F.interpolate(d_old.to(device_exec), size=d_cur.shape[-2:], mode="bilinear", align_corners=False)
        else:
            d_old_rs = d_old.to(device_exec)

        # proxy old-task loss
        loss = F.l1_loss(d_cur, d_old_rs)

        # clear grads
        pipe.unet.zero_grad(set_to_none=True)
        loss.backward()

        # accumulate fisher: mean of grad^2
        with torch.no_grad():
            for n, p in named_params:
                if p.grad is None:
                    continue
                g = p.grad.detach().float().cpu()
                fisher[n] += g * g

        if (i + 1) % 20 == 0:
            print(f"[EWC] {i+1}/{len(imgs)} loss={loss.item():.6f}")

    # average
    for n in fisher:
        fisher[n] /= max(1, len(imgs))

    # optional safety cap (rough)
    total_mb = sum(v.numel() * 4 for v in fisher.values()) / (1024 * 1024)
    if total_mb > args.max_params_mb:
        print(f"[WARN] fisher tensors are ~{total_mb:.1f} MB on CPU. Consider restricting prefixes or fewer params.")

    os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)
    torch.save({"theta_old": theta_old, "fisher": fisher}, args.out_file)
    print(f"[OK] saved EWC pack to: {args.out_file}")


if __name__ == "__main__":
    main()
