#!/usr/bin/env python
import os
import sys
import math
import random
from argparse import ArgumentParser, Namespace

import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
import cv2

import torch
import torch.nn as nn
import pytorch_lightning as pl
import einops
from omegaconf import OmegaConf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'diffusion_stage')))
from diffusion_stage.ldm.xformers_state import disable_xformers
from diffusion_stage.model.spaced_sampler import SpacedSampler
from diffusion_stage.model.cldm import ControlLDM
from diffusion_stage.model.cond_fn import MSEGuidance
from diffusion_stage.utils.image import pad
from diffusion_stage.utils.common import instantiate_from_config, load_state_dict
from VQA_stage.model.mambaRegressor import MambaVQAModel

def crop_image(top, left, patch_size, img=None):
    return img[top:top + patch_size, left:left + patch_size, :]

def random_crop(d_img, crop_size=384, seed=None):
    if seed is not None:
        np.random.seed(seed)
    h, w, c = d_img.shape
    top = np.random.randint(0, h - crop_size)
    left = np.random.randint(0, w - crop_size)
    return crop_image(top, left, crop_size, img=d_img)

def random_flip(img_gt, threshold=0.5):
    if random.random() > threshold:
        img_gt = np.fliplr(img_gt).copy()
    return img_gt

@torch.no_grad()
def process(
    model: ControlLDM,
    control_imgs: list,
    steps: int,
    strength: float,
    color_fix_type: str,
    disable_preprocess_model: bool,
    cond_fn: MSEGuidance,
    tiled: bool,
    tile_size: int,
    tile_stride: int,
    caption: str,
    noise_steps: int,
    use_text: bool
) -> tuple:
    n_samples = len(control_imgs)
    sampler = SpacedSampler(model, var_type="fixed_small")
    control = torch.tensor(np.stack(control_imgs) / 255.0, dtype=torch.float32, device=model.device).clamp_(0, 1)
    control = einops.rearrange(control, "n h w c -> n c h w").contiguous()  # original image

    disable_preprocess_model = True
    if not disable_preprocess_model:
        control = model.preprocess_model(control)
    model.control_scales = [strength] * 13

    if cond_fn is not None:
        cond_fn.load_target(2 * control - 1)

    height, width = control.size(-2), control.size(-1)
    shape = (n_samples, 4, height // 8, width // 8)
    control_normalized = (control * 2) - 1
    x_start = sampler.model.get_first_stage_encoding(sampler.model.encode_first_stage(control_normalized.to(model.device)))
    sampler.make_schedule(num_steps=steps)
    x_start_noisy = sampler.q_sample(x_start, t=torch.tensor(noise_steps).cuda())
    
    caption = caption if use_text else ""
    
    if not tiled:
        samples, pred_latent, input_latent, skip_connected_feat = sampler.sample(
            steps=steps, noise_steps=noise_steps, shape=shape, cond_img=control,
            positive_prompt=caption, negative_prompt="", x_T=x_start_noisy,
            cfg_scale=1.0, cond_fn=cond_fn,
            color_fix_type=color_fix_type
        )
        input_unet = skip_connected_feat[0]
        output_unet = skip_connected_feat[1]
        final_unet = (input_unet, output_unet)
    else:
        samples = sampler.sample_with_mixdiff(
            tile_size=tile_size, tile_stride=tile_stride,
            steps=steps, shape=shape, cond_img=control,
            positive_prompt="", negative_prompt="", x_T=x_T,
            cfg_scale=1.0, cond_fn=cond_fn,
            color_fix_type=color_fix_type
        )

    x_samples = samples.clamp(0, 1)
    x_samples = (einops.rearrange(x_samples, "b c h w -> b h w c") * 255).cpu().numpy().clip(0, 255).astype(np.uint8)
    control_np = (einops.rearrange(control, "b c h w -> b h w c") * 255).cpu().numpy().clip(0, 255).astype(np.uint8)

    preds = [x_samples[j] for j in range(n_samples)]
    stage1_preds = [control_np[k] for k in range(n_samples)]
    
    return preds, stage1_preds, pred_latent, input_latent, final_unet


def parse_args() -> Namespace:
    parser = ArgumentParser()
    
    parser.add_argument("--video_folder", default='demo_videos', type=str, help="Folder path of your videos")
    parser.add_argument("--output_csv_name", default='output', type=str, help="Filename of output CSV (without extension)")
    parser.add_argument("--seed", type=int, default=231)
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda", "mps"])
    # Diffusion
    parser.add_argument("--ckpt", default='diffusion_stage/weights/general.ckpt', type=str, help="Diffusion model checkpoint path")
    parser.add_argument("--config", default='diffusion_stage/configs/model/cldm_full.yaml', type=str, help="Diffusion model config path")
    parser.add_argument("--swinir_ckpt", type=str, default="", help="Optional swinIR checkpoint")
    parser.add_argument("--reload_swinir", action="store_true")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--noise_steps", type=int, default=9)
    parser.add_argument("--color_fix_type", type=str, default="wavelet", choices=["wavelet", "adain", "none"])
    parser.add_argument("--disable_preprocess_model", action="store_true")
    parser.add_argument("--use_text", action="store_true")
    # Patch-based sampling
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--tile_size", type=int, default=512)
    parser.add_argument("--tile_stride", type=int, default=256)
    parser.add_argument("--crop_number", type=int, default=20, help="Number of crops (patches) for degradation feature")
    # VQA 
    parser.add_argument("--pretrained_weight", type=str, default='VQA_stage/pretrained_weight/live.pth', help='VQA pretrained weight path')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate in VQA model')
    parser.add_argument('--input_dim', type=int, default=320, help='Input dimension of diffusion features')
    parser.add_argument('--img_size', type=int, default=384, help='Dimension of input image')
    parser.add_argument('--num_frames', type=int, default=15, help='Number of frames extracted per video')
    parser.add_argument('--mamba_feat_dim', type=int, default=1024, help='Output feature dimension of mamba module')
    
    parser.add_argument("--frame_path", type=str, default=None, help="Path to folder containing frame images")
    parser.add_argument("--crop", action="store_true", help="Use cropping for degradation feature extraction")
    parser.add_argument("--lsvq", action="store_true")
    parser.add_argument("--output_root", type=str, default="output_diffusion_features", help="Folder to save extracted diffusion features")
    parser.add_argument("--skip_if_exist", action="store_true", help="Skip videos already scored in the output CSV (resume run)")

    return parser.parse_args()

def check_device(device):
    if device == "cuda":
        # check if CUDA is available
        if not torch.cuda.is_available():
            print("CUDA not available because the current PyTorch install was not "
                "built with CUDA enabled.")
            device = "cpu"
    else:
        # xformers only support CUDA. Disable xformers when using cpu or mps.
        disable_xformers()
        if device == "mps":
            # check if MPS is available
            if not torch.backends.mps.is_available():
                if not torch.backends.mps.is_built():
                    print("MPS not available because the current PyTorch install was not "
                        "built with MPS enabled.")
                    device = "cpu"
                else:
                    print("MPS not available because the current MacOS version is not 12.3+ "
                        "and/or you do not have an MPS-enabled device on this machine.")
                    device = "cpu"
    print(f'using device {device}')
    return device

def transform_image(image):
    image = cv2.resize(image, (384, 384))
    image = torch.tensor(image, dtype=torch.float32)
    image /= 255.0
    image = torch.permute(image, (2, 0, 1))
    return image

def generate_frame(video_path: str):
    fname = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}.")
        return [], []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    num_frames = 15
    interval = total_frames // num_frames
    sampled_frames = [i * interval for i in range(num_frames)]
    frame_list = []
    caption_list = []
    for idx, frame_idx in enumerate(sampled_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_list.append(frame)
            frame_filename = f"{fname}_{str(idx).zfill(3)}.jpg"
            caption_list.append(frame_filename)
        else:
            frame_list.append(frame_list[-1])
            caption_list.append(f"{fname}_{str(idx).zfill(3)}.jpg")
    cap.release()
    return frame_list, caption_list

def extract_diffusion_feature(model, crop: bool, crop_number: int, img_list: list, caption_list: list, args: Namespace):
    all_data = {}
    for img, caption in zip(img_list, caption_list):
        lq = Image.fromarray(img)
        all_pred_latent_np, all_input_latent_np = [], []
        all_final_input_unet, all_final_output_unet = [], []
        all_cropped_np = []
        for i in range(crop_number):
            seed = args.seed + i
            if crop:
                if min(lq.size) > 384:
                    x = pad(np.array(lq), scale=64)
                    x_cropped = random_crop(x, seed=seed)
                else:
                    x = lq.resize((384, 384), Image.LANCZOS)
                    x_cropped = pad(np.array(x), scale=64)
            else:
                x = lq.resize((384, 384), Image.LANCZOS)
                x_cropped = pad(np.array(x), scale=64)
            
            all_cropped_np.append(x_cropped / 255.)
            cond_fn = None 
            preds, stage1_preds, pred_latent, input_latent, skip_connected_feat = process(
                model, [x_cropped],
                steps=args.steps,
                strength=1,
                color_fix_type=args.color_fix_type,
                disable_preprocess_model=args.disable_preprocess_model,
                cond_fn=cond_fn,
                tiled=args.tiled, tile_size=args.tile_size, tile_stride=args.tile_stride,
                caption=caption,
                noise_steps=args.noise_steps,
                use_text=args.use_text
            )

            pred_latent_np = pred_latent[0].cpu().numpy()
            input_latent_np = input_latent[0][0].cpu().numpy()

            input_unet, output_unet = skip_connected_feat

            all_input_unet = [feat[0].cpu().numpy() for feat in input_unet]
            final_input_unet = [all_input_unet[5], all_input_unet[8]] 

            all_output_unet = [feat[0].cpu().numpy() for feat in output_unet]
            all_output_unet = all_output_unet[::-1]
            final_output_unet = [all_output_unet[5], all_output_unet[9]] 
            
            all_pred_latent_np.append(pred_latent_np)
            all_input_latent_np.append(input_latent_np)
            all_final_input_unet.append(final_input_unet)
            all_final_output_unet.append(final_output_unet)

        data = {}

        for i, arr in enumerate(all_pred_latent_np):
            data[f"pred_latent_{str(i).zfill(3)}"] = arr
        for i, arr in enumerate(all_input_latent_np):
            data[f"input_latent_{str(i).zfill(3)}"] = arr
        for i, arr in enumerate(all_final_input_unet):
            for j, arr_sub in enumerate(arr):
                data[f"input_unet_{str(i).zfill(3)}_{str(j).zfill(3)}"] = arr_sub
        for i, arr in enumerate(all_final_output_unet):
            for j, arr_sub in enumerate(arr):
                data[f"output_unet_{str(i).zfill(3)}_{str(j).zfill(3)}"] = arr_sub
        for i, arr in enumerate(all_cropped_np):
            data[f"cropped_{str(i).zfill(3)}"] = arr

        all_data[caption] = data

    return all_data

def merge_content_feature(features: dict) -> dict:
    merged_features = {
        'pred_latent_000': [],
        'input_latent_000': [],
        'input_unet_000_000': [],
        'input_unet_000_001': [],
        'output_unet_000_000': [],
        'output_unet_000_001': []
    }
    for caption, data in features.items():
        for key in merged_features.keys():
            merged_features[key].append(data[key])
    for key in merged_features:
        merged_features[key] = np.stack(merged_features[key], axis=0)

    return {
        'pred_latent': merged_features['pred_latent_000'],
        'input_latent': merged_features['input_latent_000'],
        'input_unet_000': merged_features['input_unet_000_000'],
        'input_unet_001': merged_features['input_unet_000_001'],
        'output_unet_000': merged_features['output_unet_000_000'],
        'output_unet_001': merged_features['output_unet_000_001'],
    }

def merge_degradation_feature(features: dict) -> dict:
    merged_features = {}
    for caption, data in features.items():
        for key in data.keys():
            if key not in merged_features:
                merged_features[key] = []
            merged_features[key].append(data[key])
    for key in merged_features:
        merged_features[key] = np.stack(merged_features[key], axis=0)
    return merged_features

def main() -> None:
    args = parse_args()
    print(args)

    pl.seed_everything(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    video_list = [os.path.join(args.video_folder, path) for path in os.listdir(args.video_folder) if path.endswith('.mp4')]

    print(f"Loading diffusion model from {args.ckpt} ...")
    diffusion_config = OmegaConf.load(args.config)
    diffusion_model = instantiate_from_config(diffusion_config)
    load_state_dict(diffusion_model, torch.load(args.ckpt, map_location="cpu"), strict=True)
    if args.reload_swinir:
        if not hasattr(diffusion_model, "preprocess_model"):
            raise ValueError("Diffusion model does not have a preprocess model.")
        print(f"Reloading swinIR model from {args.swinir_ckpt} ...")
        load_state_dict(diffusion_model.preprocess_model, torch.load(args.swinir_ckpt, map_location="cpu"), strict=True)
    diffusion_model.freeze()
    diffusion_model.to(args.device)

    print(f"Loading VQA model from {args.pretrained_weight} ...")
    vqa_model = MambaVQAModel(input_dim=args.input_dim, config=args)
    vqa_model.to(args.device)
    vqa_model.eval()
    checkpoint = torch.load(args.pretrained_weight, map_location=torch.device('cpu'))
    model_checkpoint = checkpoint['model_state_dict']
    vqa_model.load_state_dict(model_checkpoint, strict=False)

    csv_save_path = args.output_csv_name + '.csv'
    results = []
    done_filenames = set()
    if args.skip_if_exist and os.path.exists(csv_save_path):
        prev_df = pd.read_csv(csv_save_path)
        results = prev_df.to_dict('records')
        done_filenames = set(prev_df['Filename'].astype(str))
        print(f"Resuming: {len(done_filenames)} videos already scored in {csv_save_path}")

    for video_path in video_list:
        fname = os.path.basename(video_path)
        if args.skip_if_exist and fname in done_filenames:
            print(f"Skip (already scored): {fname}")
            continue
        print(f"Processing video: {video_path}")
        frame_list, caption_list = generate_frame(video_path)
        if len(frame_list) == 0:
            print(f"Warning: No frames extracted from {video_path}")
            continue

        print("Extracting content diffusion feature...")
        content_feat = extract_diffusion_feature(diffusion_model, crop=False, crop_number=1,
                                                 img_list=frame_list, caption_list=caption_list, args=args)
        print("Extracting degradation diffusion feature...")
        degradation_feat = extract_diffusion_feature(diffusion_model, crop=True, crop_number=args.crop_number,
                                                     img_list=frame_list, caption_list=caption_list, args=args)

        print("Merging diffusion features...")
        merge_content_feat = merge_content_feature(content_feat)
        merge_degradation_feat = merge_degradation_feature(degradation_feat)

        vqa_content_feat = {key: torch.tensor(merge_content_feat[key], dtype=torch.float32).unsqueeze(0).to(args.device)
                            for key in merge_content_feat.keys()}
        vqa_degradation_feat = {key: torch.tensor(merge_degradation_feat[key], dtype=torch.float32).unsqueeze(0).to(args.device)
                                for key in merge_degradation_feat.keys()}

        all_resized_img = [transform_image(img) for img in frame_list]
        all_resized_img = torch.stack(all_resized_img).unsqueeze(0).to(args.device)

        all_pred_score = []
        for idx in range(args.crop_number):
            crop_idx = str(idx).zfill(3)
            vqa_degradation_feat_idx = {}
            for key in vqa_content_feat.keys():
                parts = key.split('_')
                if len(parts) > 2:
                    roi = '_'.join(parts[:-1]) + '_' + crop_idx + '_' + parts[-1]
                else:
                    roi = key + '_' + crop_idx
                vqa_degradation_feat_idx[key] = vqa_degradation_feat[roi]

            cropped_img = vqa_degradation_feat['cropped_' + crop_idx]
            pred_score_idx, _, _ = vqa_model(vqa_content_feat, vqa_degradation_feat_idx, image=all_resized_img, cropped_image=cropped_img)
            all_pred_score.append(pred_score_idx.item())

        video_score = np.mean(all_pred_score)
        print(f"Video {fname} score: {video_score}")
        results.append({'Filename': fname, 'Score': video_score})

        # Persist incrementally so a resumed run (--skip_if_exist) keeps finished videos
        if args.skip_if_exist:
            pd.DataFrame(results).to_csv(csv_save_path, index=False)

    results_df = pd.DataFrame(results)
    results_df.to_csv(csv_save_path, index=False)
    print(f"Results saved to {csv_save_path}")

if __name__ == "__main__":
    main()