# Run from finetune_diffusion/ :  bash download_data.sh
# If any link fails, download manually from:
# https://drive.google.com/drive/folders/1dDdo6Ve3RV_k_fIi6rrfQFfs-lrAjlHI

# weights
gdown 1l9FWaDIE4FmqpalM6wNfllSedeQuJGKg -O diffusion_stage/weights/init.ckpt
gdown 1KwPzASM3r5LziENstjsD29PpolrQlorU -O diffusion_stage/weights/v2-1_512-ema-pruned.ckpt
gdown 1HzJmuR6OGqKCDYNvWQWt0Cdkg9dCzPuZ -O diffusion_stage/weights/general_swinir_v1.ckpt

# datasets
gdown 1GPVB5DmbWor-aAsRcIWykHGWS52zYrqv -O demo_dataset/gfiqa_data.tar.gz
gdown 1_uZIll15g8lbsyGGgnBUDcS9XKt_9Bxr -O demo_dataset/ffhq512_data.tar.gz
gdown 1EAAXRdumtd6b_8tGt-bjAwJY6zcoUtqg -O demo_dataset/livevqc_frames.tar.gz

tar xzf demo_dataset/gfiqa_data.tar.gz -C demo_dataset/
tar xzf demo_dataset/ffhq512_data.tar.gz -C demo_dataset/
tar xzf demo_dataset/livevqc_frames.tar.gz -C demo_dataset/
