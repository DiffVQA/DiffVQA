# Run from finetune_diffusion/ :  bash download_data.sh
# If any link fails, download manually from:
# https://drive.google.com/drive/folders/1dDdo6Ve3RV_k_fIi6rrfQFfs-lrAjlHI

# Download with curl (hits the Drive download endpoint directly, resumes with -C -);
# fall back to gdown if curl fails.
dl() {
    local id="$1" out="$2"
    # a previous failed attempt may have saved Google's HTML error page instead of the file
    if [ -s "$out" ] && head -c 100 "$out" | grep -qi "<!DOCTYPE html"; then
        echo ">>> $out is a saved Google error page, removing and re-downloading"
        rm -f "$out"
    fi
    if [ -s "$out" ]; then
        echo ">>> $out already exists, skipping"
        return 0
    fi
    if curl -L -C - --fail --retry 3 --retry-delay 10 \
        "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t" \
        -o "$out"; then
        # Google returns HTTP 200 with an HTML page when the file's download quota
        # is exceeded, so curl --fail can't catch it — check the content instead
        if head -c 100 "$out" | grep -qi "<!DOCTYPE html"; then
            echo ">>> $out — Google returned an error page (download quota exceeded), removing"
            rm -f "$out"
        else
            return 0
        fi
    fi
    echo ">>> curl failed for $out, falling back to gdown"
    gdown "$id" -O "$out"
}

# weights
dl 1l9FWaDIE4FmqpalM6wNfllSedeQuJGKg diffusion_stage/weights/init.ckpt
dl 1KwPzASM3r5LziENstjsD29PpolrQlorU diffusion_stage/weights/v2-1_512-ema-pruned.ckpt
dl 1HzJmuR6OGqKCDYNvWQWt0Cdkg9dCzPuZ diffusion_stage/weights/general_swinir_v1.ckpt

# datasets
dl 1GPVB5DmbWor-aAsRcIWykHGWS52zYrqv demo_dataset/gfiqa_data.tar.gz
dl 1_uZIll15g8lbsyGGgnBUDcS9XKt_9Bxr demo_dataset/ffhq512_data.tar.gz
dl 1EAAXRdumtd6b_8tGt-bjAwJY6zcoUtqg demo_dataset/livevqc_frames.tar.gz

tar xzf demo_dataset/gfiqa_data.tar.gz -C demo_dataset/
tar xzf demo_dataset/ffhq512_data.tar.gz -C demo_dataset/
tar xzf demo_dataset/livevqc_frames.tar.gz -C demo_dataset/
