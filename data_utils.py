import os
import json
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_image_file(path: str) -> bool:
    _, ext = os.path.splitext(path)
    return ext.lower() in IMG_EXTS


def find_classes(root_dir: str) -> Tuple[List[str], Dict[str, int]]:
    classes = []
    for entry in sorted(os.listdir(root_dir)):
        p = os.path.join(root_dir, entry)
        if os.path.isdir(p):
            classes.append(entry)
    if not classes:
        raise RuntimeError(f"No class folders found in {root_dir}")
    class_to_idx = {c: i for i, c in enumerate(sorted(classes))}
    return sorted(classes), class_to_idx


@dataclass
class Sample:
    path: str
    label: int
    class_name: str
    video_dir: str  # immediate subfolder under the class (grouping of frames)


def build_index(root_dir: str) -> Tuple[List[Sample], List[str], Dict[str, int]]:
    """
    Scans directory structure:
    root_dir/
      class_a/
        video_1/*images
        video_2/*images
      class_b/
        video_3/*images

    Returns list of Samples. Splitting should be performed by video_dir to avoid leakage.
    """
    classes, class_to_idx = find_classes(root_dir)
    index: List[Sample] = []

    for class_name in classes:
        class_dir = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        # iterate immediate children (video subfolders). If images are directly under class_dir, handle too
        entries = [os.path.join(class_dir, e) for e in os.listdir(class_dir)]
        subdirs = [d for d in entries if os.path.isdir(d)]
        files = [f for f in entries if os.path.isfile(f) and is_image_file(f)]

        # If images directly under class_dir, treat class_dir as a single video_dir
        if files:
            video_key = os.path.relpath(class_dir, root_dir)
            for f in sorted(files):
                index.append(Sample(path=f, label=class_to_idx[class_name], class_name=class_name, video_dir=video_key))

        for sub in sorted(subdirs):
            # Walk one level deep and add images
            video_key = os.path.relpath(sub, root_dir)
            for root, _, fnames in os.walk(sub):
                for fn in sorted(fnames):
                    fpath = os.path.join(root, fn)
                    if is_image_file(fpath):
                        index.append(Sample(path=fpath, label=class_to_idx[class_name], class_name=class_name, video_dir=video_key))

    if not index:
        raise RuntimeError(f"No images found in {root_dir}")
    return index, classes, class_to_idx


def stratified_video_split(index: List[Sample], train_frac=0.7, val_frac=0.15, seed=42):
    """
    Splits by video_dir per class to avoid leakage across frames from the same video.
    Returns three lists of Sample: train, val, test.
    """
    assert 0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1
    random.seed(seed)

    # Map: class_name -> {video_dir: [samples]}
    by_class: Dict[str, Dict[str, List[Sample]]] = {}
    for s in index:
        by_class.setdefault(s.class_name, {}).setdefault(s.video_dir, []).append(s)

    train, val, test = [], [], []
    for class_name, vids in by_class.items():
        video_dirs = sorted(vids.keys())
        random.shuffle(video_dirs)
        n = len(video_dirs)
        n_train = max(1, int(n * train_frac))
        n_val = max(1, int(n * val_frac)) if n >= 3 else 1 if n >= 2 else 0
        n_train = min(n_train, n - n_val - 1) if n >= 3 else max(1, n - 1)
        n_val = min(n_val, n - n_train - 1) if n >= 3 else (1 if n >= 2 else 0)

        train_vids = set(video_dirs[:n_train])
        val_vids = set(video_dirs[n_train:n_train + n_val])
        test_vids = set(video_dirs[n_train + n_val:])

        for v in train_vids:
            train.extend(vids[v])
        for v in val_vids:
            val.extend(vids[v])
        for v in test_vids:
            test.extend(vids[v])

    return train, val, test


class ImageSampleDataset(Dataset):
    def __init__(self, samples: List[Sample], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = Image.open(sample.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = sample.label
        return img, target


def save_mapping(path: str, classes: List[str], class_to_idx: Dict[str, int]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"classes": classes, "class_to_idx": class_to_idx}, f, ensure_ascii=False, indent=2)


def compute_class_weights(samples: List[Sample], num_classes: int) -> torch.Tensor:
    counts = [0] * num_classes
    for s in samples:
        counts[s.label] += 1
    total = sum(counts)
    # Inverse frequency weights; avoid div by zero
    weights = [0.0] * num_classes
    for i, c in enumerate(counts):
        weights[i] = 0.0 if c == 0 else total / (num_classes * c)
    return torch.tensor(weights, dtype=torch.float)

