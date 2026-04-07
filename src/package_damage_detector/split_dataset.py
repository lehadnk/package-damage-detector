import os
import random
import shutil
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
src_images = project_root / "dataset" / "images"
src_labels = project_root / "dataset" / "labels"
dst = project_root / "dataset_prepared"

os.makedirs(dst / "images" / "train", exist_ok=True)
os.makedirs(dst / "images" / "val", exist_ok=True)
os.makedirs(dst / "labels" / "train", exist_ok=True)
os.makedirs(dst / "labels" / "val", exist_ok=True)

images = [f for f in os.listdir(src_images) if f.endswith(".jpg")]
random.shuffle(images)

split = int(0.8 * len(images))

train = images[:split]
val = images[split:]

for subset, files in [("train", train), ("val", val)]:
    for f in files:
        shutil.copy(src_images / f, dst / "images" / subset / f)

        label = f.replace(".jpg", ".txt")
        src_label = src_labels / label
        dst_label = dst / "labels" / subset / label

        if os.path.exists(src_label):
            shutil.copy(src_label, dst_label)
        else:
            open(dst_label, "w").close()

(dst / "dataset.yaml").write_text(
    "\n".join(
        [
            f"path: {dst}",
            "",
            "train: images/train",
            "val: images/val",
            "",
            "names:",
            "  0: damage",
            "",
        ]
    ),
    encoding="ascii",
)
