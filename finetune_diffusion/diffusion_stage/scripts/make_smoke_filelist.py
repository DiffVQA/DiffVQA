"""Generate a tiny general-branch file_list JSON for a smoke-test training run.

IQADataset's "general" branch (file path containing neither 'gfiqa' nor 'vqa')
expects: {"Img_path": [relative paths], "Caption_list": [strings]}, where each
image path is relative to the directory the JSON lives in.

Here we point it at the already-extracted YouTubeUGC frames so no new data is
needed -- just enough images to confirm train.py runs end to end.

Run from diffusion_stage/:
  python scripts/make_smoke_filelist.py
"""
import os
import json
from argparse import ArgumentParser

parser = ArgumentParser()
# Directory the JSON will sit in; image paths are stored relative to it.
parser.add_argument("--root", type=str, default="../demo_dataset/YouTubeUGC")
# Subfolder (relative to root) that actually holds the frames.
parser.add_argument("--frames_subdir", type=str, default="frames")
parser.add_argument("--num_train", type=int, default=64)
parser.add_argument("--num_val", type=int, default=8)
parser.add_argument("--out_prefix", type=str, default="smoke",
                    help="Output files: <root>/<prefix>_filelist.json and <prefix>_val_filelist.json")
args = parser.parse_args()

frames_dir = os.path.join(args.root, args.frames_subdir)
all_imgs = sorted(
    f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".png"))
)
assert all_imgs, f"no images found under {frames_dir}"

# Deterministic, evenly-spaced sample so we touch a variety of videos.
def pick(n):
    if n >= len(all_imgs):
        return list(all_imgs)
    step = len(all_imgs) / n
    return [all_imgs[int(i * step)] for i in range(n)]

train_imgs = pick(args.num_train)
val_imgs = pick(args.num_val)

def rel(name):
    return os.path.join(args.frames_subdir, name)

def dump(path, imgs):
    data = {
        "Img_path": [rel(n) for n in imgs],
        "Caption_list": ["" for _ in imgs],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"wrote {len(imgs)} images -> {path}")

# Avoid 'train'/'gfiqa'/'vqa' substrings in the filename so IQADataset
# stays on the general branch.
dump(os.path.join(args.root, f"{args.out_prefix}_filelist.json"), train_imgs)
dump(os.path.join(args.root, f"{args.out_prefix}_val_filelist.json"), val_imgs)
print("Done.")
