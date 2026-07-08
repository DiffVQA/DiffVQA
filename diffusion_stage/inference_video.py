from typing import List, Tuple, Optional
import os
import math
from argparse import ArgumentParser, Namespace

import numpy as np
import torch
import einops
import pytorch_lightning as pl
from PIL import Image
from omegaconf import OmegaConf

from ldm.xformers_state import disable_xformers
from model.spaced_sampler import SpacedSampler
from model.cldm import ControlLDM
from model.cond_fn import MSEGuidance
from utils.image import auto_resize, pad, center_crop_arr
from utils.common import instantiate_from_config, load_state_dict
from utils.file import list_image_files, get_file_name_parts

import json
from scipy.stats import spearmanr, pearsonr
from tqdm import tqdm
import cv2
import random
from tqdm import tqdm
           
def crop_image(top, left, patch_size, img=None):
    tmp_img = img[top:top + patch_size, left:left + patch_size, :]
    return tmp_img

def random_crop(d_img, crop_size=384, seed=None):
    if seed is not None:
        np.random.seed(seed)
    h, w, c = d_img.shape
    top = np.random.randint(0, h - crop_size)
    left = np.random.randint(0, w - crop_size)
    d_img_org = crop_image(top, left, crop_size, img=d_img)
    return d_img_org

def random_flip(img_gt, threshold=0.5):
    if random.random() > threshold:
        img_gt = np.fliplr(img_gt).copy()
    
    return img_gt
  
@torch.no_grad()
def process(
    model: ControlLDM,
    control_imgs: List[np.ndarray],
    steps: int,
    strength: float,
    color_fix_type: str,
    disable_preprocess_model: bool,
    cond_fn: Optional[MSEGuidance],
    tiled: bool,
    tile_size: int,
    tile_stride: int,
    caption: str,
    noise_steps:int,
    use_text:bool
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    n_samples = len(control_imgs)
    sampler = SpacedSampler(model, var_type="fixed_small")
    control = torch.tensor(np.stack(control_imgs) / 255.0, dtype=torch.float32, device=model.device).clamp_(0, 1)
    control = einops.rearrange(control, "n h w c -> n c h w").contiguous() # original image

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
    
    # x_start_noisy=None
    if not tiled: ## this way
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
    control = (einops.rearrange(control, "b c h w -> b h w c") * 255).cpu().numpy().clip(0, 255).astype(np.uint8)
    
    preds = [x_samples[j] for j in range(n_samples)]
    stage1_preds = [control[k] for k in range(n_samples)]
    
    return preds, stage1_preds, pred_latent, input_latent, final_unet

def parse_args() -> Namespace:
    parser = ArgumentParser()
    
    parser.add_argument("--skip", action="store_true")
    parser.add_argument("--full", action="store_true")

    parser.add_argument("--ckpt", default='weights/general.ckpt', type=str, help="full checkpoint path")
    parser.add_argument("--config", default='configs/model/cldm_full.yaml', type=str, help="model config path")
    parser.add_argument("--reload_swinir", action="store_true")
    parser.add_argument("--swinir_ckpt", type=str, default="")
    
    parser.add_argument("--input", type=str, required=False)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--sr_scale", type=float, default=1)
    parser.add_argument("--crop_number", type=int, default=1)
    parser.add_argument("--disable_preprocess_model", action="store_true")
    
    # patch-based sampling
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--tile_size", type=int, default=512)
    parser.add_argument("--tile_stride", type=int, default=256)
    
    # latent image guidance
    parser.add_argument("--use_guidance", action="store_true")
    parser.add_argument("--g_scale", type=float, default=0.0)
    parser.add_argument("--g_t_start", type=int, default=1001)
    parser.add_argument("--g_t_stop", type=int, default=-1)
    parser.add_argument("--g_space", type=str, default="latent")
    parser.add_argument("--g_repeat", type=int, default=5)
    
    parser.add_argument("--color_fix_type", type=str, default="wavelet", choices=["wavelet", "adain", "none"])
    parser.add_argument("--output", type=str, required=False)
    parser.add_argument("--show_lq", action="store_true")
    parser.add_argument("--skip_if_exist", action="store_true")
    
    parser.add_argument("--seed", type=int, default=231)
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda", "mps"])
    
    parser.add_argument("--start", type=int, default=None) # in case you want to process partion of data only
    parser.add_argument("--end", type=int, default=None)
    
    parser.add_argument("--mode", type=str, default="train")
    parser.add_argument("--dataset", type=str, default="live")
    parser.add_argument("--frame_path", type=str, default=None)
    parser.add_argument("--crop", action="store_true")
    parser.add_argument("--lsvq", action="store_true")
    parser.add_argument("--noise_steps", type=int, default=9)
    parser.add_argument("--use_text", action="store_true")
    parser.add_argument("--output_root", type=str, default="output_diffusion_features")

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

def main() -> None:
    args = parse_args()
    print(args)
    assert args.steps > args.noise_steps
    pl.seed_everything(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    ori_img_list = [os.path.join(args.frame_path, path) 
                for path in os.listdir(args.frame_path) 
                if path.endswith(('.jpg', '.png'))]
    ori_img_list = sorted(ori_img_list)

    label_list = ori_img_list
    caption_list = ori_img_list # just a placeholder

    args.device = check_device(args.device)
    
    model: ControlLDM = instantiate_from_config(OmegaConf.load(args.config))

    print('Load model checkpoint from {} ...'.format(args.ckpt))
    load_state_dict(model, torch.load(args.ckpt, map_location="cpu"), strict=True)
    # reload preprocess model if specified
    if args.reload_swinir:
        if not hasattr(model, "preprocess_model"):
            raise ValueError(f"model don't have a preprocess model.")
        print(f"reload swinir model from {args.swinir_ckpt}")
        load_state_dict(model.preprocess_model, torch.load(args.swinir_ckpt, map_location="cpu"), strict=True)
    model.freeze()
    model.to(args.device)
    
    print('Processing video frames !!!')

    # start and end is set only when you do not want to process all frames
    start = args.start if args.start is not None else 0
    end = args.end if args.end is not None else len(ori_img_list)
    
    data_root = '/'.join(args.frame_path.split('/')[:-1])
    img_list = ori_img_list[start:end]
    label_list = ori_img_list[start:end]
        
    if args.crop:
        save_dir =  os.path.join(args.output_root, 'feat_degradation')
    
    else: 
        save_dir =  os.path.join(args.output_root, 'feat_content')
        
    os.makedirs(save_dir, exist_ok=True)

    print('Start extracting diffusion features, output will be saved to {} !'.format(save_dir))
    print(args)
            
    print('Start: {} | End: {} | Number of frames: {}'.format(start, end , len(img_list)))
    
    gt_list, pred_list = [], [] 
    
    pbar = tqdm(zip(img_list, label_list, caption_list))
    for (file_path, score, caption) in pbar:
        image_name = file_path.split('/')[-1][:-4]
        save_path = os.path.join(save_dir, image_name + '.npz')
        if args.skip_if_exist and os.path.exists(save_path):
            pbar.set_description(f"Skip (exists): {image_name}")
            continue
        lq = Image.open(file_path)
        all_pred_latent_np, all_input_latent_np, all_final_input_unet, all_final_output_unet = [], [], [], []
        all_cropped_np = []
        for i in range(args.crop_number):   
            seed = args.seed + i
            if args.crop:
                if min(lq.size) > 384:
                    x = pad(np.array(lq), scale=64)
                    x_cropped = random_crop(x, seed=seed)
                
                else: 
                    x = lq.resize((384, 384), Image.LANCZOS)
                    x_cropped = pad(np.array(x), scale=64)
            
            else:
                x = lq.resize((384, 384), Image.LANCZOS)
                x_cropped = pad(np.array(x), scale=64) 

            all_cropped_np.append(x_cropped/255.)
            cond_fn = None
            preds, stage1_preds, pred_latent, input_latent, skip_connected_feat = process(
                model, [x_cropped], steps=args.steps,
                strength=1,
                color_fix_type=args.color_fix_type,
                disable_preprocess_model=args.disable_preprocess_model,
                cond_fn=cond_fn,
                tiled=args.tiled, tile_size=args.tile_size, tile_stride=args.tile_stride, caption=caption,
                noise_steps=args.noise_steps, use_text=args.use_text
            )
                        
            pred_latent_np = pred_latent[0].cpu().numpy()
            input_latent_np = input_latent[0][0].cpu().numpy()
            
            input_unet, output_unet = skip_connected_feat      
    
            all_input_unet = [feat[0].cpu().numpy() for feat in input_unet]
            final_input_unet = [all_input_unet[5], all_input_unet[8]] # get feature of specific scales

            all_output_unet = [feat[0].cpu().numpy() for feat in output_unet]
            all_output_unet = all_output_unet[::-1]
            final_output_unet = [all_output_unet[5], all_output_unet[9]] # get feature of specific scales

            all_pred_latent_np.append(pred_latent_np)
            all_input_latent_np.append(input_latent_np)
            all_final_input_unet.append(final_input_unet)
            all_final_output_unet.append(final_output_unet)              

        data = {}

        # i: crop index j: unet scale index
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
               
        np.savez(save_path, **data)
        
if __name__ == "__main__":
    main()

# python inference_video.py --frame_path ../output_frames --output_root output_diffusion_features 
# python inference_video.py --frame_path ../output_frames --output_root output_diffusion_features --crop --crop_number 20