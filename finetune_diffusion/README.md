# Training the Diffusion Model (producing general.ckpt)

This folder explains how to train the DiffVQA diffusion model. The final output is a
checkpoint — the `general.ckpt` used later for feature extraction.

Follow this document from top to bottom.

---

## 1. Required Files (where to download, where to place)

The train/validation file lists (`demo_dataset/ALL/*.json`) already ship with this
folder — you only need to download the weights and images below.

Individual download links:

| File | Link |
|------|------|
| `init.ckpt` | https://drive.google.com/file/d/1l9FWaDIE4FmqpalM6wNfllSedeQuJGKg/view |
| `v2-1_512-ema-pruned.ckpt` | https://drive.google.com/file/d/1KwPzASM3r5LziENstjsD29PpolrQlorU/view |
| `general_swinir_v1.ckpt` | https://drive.google.com/file/d/1HzJmuR6OGqKCDYNvWQWt0Cdkg9dCzPuZ/view |
| `gfiqa_data.tar.gz` | https://drive.google.com/file/d/1GPVB5DmbWor-aAsRcIWykHGWS52zYrqv/view |
| `ffhq512_data.tar.gz` | https://drive.google.com/file/d/1_uZIll15g8lbsyGGgnBUDcS9XKt_9Bxr/view |
| `livevqc_frames.tar.gz` | https://drive.google.com/file/d/1EAAXRdumtd6b_8tGt-bjAwJY6zcoUtqg/view |

If any individual link fails, everything is also available in this folder:
https://drive.google.com/drive/folders/1dDdo6Ve3RV_k_fIi6rrfQFfs-lrAjlHI?usp=sharing

**Easiest way** — run the provided script, which downloads everything to the correct
locations and extracts the datasets:

```bash
pip install gdown   # if not installed yet
bash download_data.sh
```

After it finishes, the layout will be:

```
finetune_diffusion/
├── diffusion_stage/weights/        init.ckpt, v2-1_512-ema-pruned.ckpt, general_swinir_v1.ckpt
└── demo_dataset/                   ALL/ (ships with this folder), GFIQA-20k/, FFHQ-512/, LIVE-VQC/
```

Manual download/placement (per the table above) is only needed if a link fails.

## 2. Directory Layout (after placing everything)

The file lists use relative paths (`../GFIQA-20k/image/xxx.png`), so the layout **must
match the tree below exactly, otherwise the data cannot be found**.
Use this folder as the root, with `demo_dataset/` placed next to `diffusion_stage/`:

```
finetune_diffusion/
├── README.md                (this file)
├── requirements_full.txt
├── diffusion_stage/
│   ├── train.py
│   ├── configs/
│   └── weights/
│       ├── init.ckpt
│       ├── v2-1_512-ema-pruned.ckpt
│       └── general_swinir_v1.ckpt
└── demo_dataset/
    ├── ALL/
    │   ├── train_with_caption.json
    │   └── val_with_caption.json
    ├── GFIQA-20k/image/
    ├── FFHQ-512/images/
    └── LIVE-VQC/frames/
```

## 3. Data Format

`train_with_caption.json` is a dict containing two aligned arrays of equal length:

```json
{
  "Img_path":     ["../GFIQA-20k/image/xxx.png", "../FFHQ-512/images/xxx.png", ...],
  "Caption_list": ["", "", ...]
}
```

- `Img_path`: image paths, **relative to `demo_dataset/ALL/`** (they start with `../`).
- `Caption_list`: a text caption for each image, aligned one-to-one with `Img_path`
  (empty string `""` is allowed).
- The two arrays must have the same length. Images are plain `.png` files; no extra
  annotation files are needed.

## 4. Environment Setup

Python 3.10. Install PyTorch (CUDA 11.7) first, then the remaining packages:

```bash
conda create -n diffvqa python=3.10 -y
conda activate diffvqa

pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
  --index-url https://download.pytorch.org/whl/cu117

pip install -r requirements_full.txt
```

## 5. Training Command

```bash
cd diffusion_stage
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python train.py --config configs/train_cldm_full.yaml
```

(The config defaults to 8 GPUs. For a different GPU count, edit the `gpus` list in
`configs/train_cldm_full.yaml`.)

## 6. Output

- Checkpoints are saved to `exp_0425_crop/lightning_logs/version_0/checkpoints/`,
  named `step=XXXX.ckpt` (one every 5000 steps).
- After training completes (`max_steps=100001`), take the highest-step checkpoint
  `step=100000.ckpt` — this is the weight used for feature extraction later. You may
  rename it to `general.ckpt`:

```bash
cp exp_0425_crop/lightning_logs/version_0/checkpoints/step=100000.ckpt weights/general.ckpt
```

Feature extraction can then use it via `inference_video.py --ckpt weights/general.ckpt`.
