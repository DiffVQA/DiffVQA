"""Build the merged ALL training file list for diffusion training (general mode).

Output: demo_dataset/ALL/train_with_caption.json
  {"Img_path": [<absolute image path>, ...],
   "Caption_list": [<caption or "">, ...]}

IQADataset (general branch) opens each image as os.path.join(<json dir>, Img_path[i]);
absolute paths in Img_path make this robust regardless of the json's location.

Sources are auto-included only if present, so this can be re-run after FFHQ
extraction finishes to fold FFHQ in. Re-running overwrites the json.
"""
import os, glob, json, csv

DEMO = "/mnt/NAS/home/tommylee/DiffVQA/demo_dataset"
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

# Hold out the first N GFIQA images as the validation set; everything else trains.
VAL_HOLDOUT = 200

img_paths, captions = [], []                 # train
val_paths, val_caps = [], []                 # val


# IQADataset (general mode) opens images as os.path.join(<json dir>, Img_path[i]),
# where <json dir> = demo_dataset/ALL. Store paths RELATIVE to that dir (e.g.
# "../GFIQA-20k/image/x.png") so the lists stay valid after moving the whole
# demo_dataset/ tree to another machine — as long as the same layout is kept.
ALL_DIR = os.path.join(DEMO, "ALL")


def add_dir(image_dir, caption_map=None, label="", val_holdout=0):
    if not os.path.isdir(image_dir):
        print(f"[skip] {label}: {image_dir} not found")
        return 0
    files = sorted(
        f for f in os.listdir(image_dir) if f.lower().endswith(IMG_EXTS)
    )
    n_val = 0
    for i, f in enumerate(files):
        path = os.path.relpath(os.path.join(image_dir, f), ALL_DIR)  # relative to ALL/
        cap = (caption_map or {}).get(f, "")
        if i < val_holdout:                                    # held out for val
            val_paths.append(path)
            val_caps.append(cap)
            n_val += 1
        else:
            img_paths.append(path)
            captions.append(cap)
    print(f"[ok]   {label}: {len(files)} images ({n_val} -> val, {len(files)-n_val} -> train) from {image_dir}")
    return len(files)


# ---- GFIQA-20k (no caption -> empty string); hold out first VAL_HOLDOUT for val ----
add_dir(os.path.join(DEMO, "GFIQA-20k", "image"), label="GFIQA-20k", val_holdout=VAL_HOLDOUT)

# ---- FFHQ-512 (caption from its own file list, if extraction is done) ----
ffhq_dir = os.path.join(DEMO, "FFHQ-512", "images")
ffhq_json = os.path.join(DEMO, "FFHQ-512", "ffhq_train_with_caption.json")
ffhq_caps = {}
if os.path.exists(ffhq_json):
    d = json.load(open(ffhq_json))
    for rel, cap in zip(d["Img_path"], d["Caption_list"]):
        ffhq_caps[os.path.basename(rel)] = cap
add_dir(ffhq_dir, caption_map=ffhq_caps, label="FFHQ-512")

# ---- LIVE-VQC video frames (no caption -> empty string) ----
add_dir(os.path.join(DEMO, "LIVE-VQC", "frames"), label="LIVE-VQC")

all_dir = os.path.join(DEMO, "ALL")
os.makedirs(all_dir, exist_ok=True)

train_out = os.path.join(all_dir, "train_with_caption.json")
with open(train_out, "w") as f:
    json.dump({"Img_path": img_paths, "Caption_list": captions}, f)

val_out = os.path.join(all_dir, "val_with_caption.json")
with open(val_out, "w") as f:
    json.dump({"Img_path": val_paths, "Caption_list": val_caps}, f)

print(f"\nTRAIN: {len(img_paths)} images -> {train_out}")
print(f"  with caption: {sum(1 for c in captions if c)} | empty: {sum(1 for c in captions if not c)}")
print(f"VAL:   {len(val_paths)} images -> {val_out}")
