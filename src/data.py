"""Dataset loaders: the MVTec AD defect/no-defect loader used by the audit
tool, plus the legacy ChestMNIST loader kept for the original demo notebook.
"""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Fixed shortcut watermark: a solid square stamped in the top-left corner,
# applied to a [0, 1]-range CxHxW tensor before ImageNet normalization.
WATERMARK_SIZE = 20
WATERMARK_VALUE = 1.0

MVTEC_CATEGORIES = {
    "screw": ["manipulated_front", "scratch_head", "scratch_neck", "thread_side", "thread_top"],
    "bottle": ["broken_large", "broken_small", "contamination"],
    "hazelnut": ["crack", "cut", "hole", "print"],
}


def apply_watermark(image: torch.Tensor) -> torch.Tensor:
    """Stamp the fixed shortcut watermark into the top-left corner of a
    CxHxW tensor in [0, 1] range."""
    image = image.clone()
    image[:, :WATERMARK_SIZE, :WATERMARK_SIZE] = WATERMARK_VALUE
    return image


@dataclass
class MVTecSample:
    path: Path
    label: int  # 0 = good, 1 = defect
    defect_type: str  # "good" or a subtype name
    mask_path: Optional[Path]


def _split_defect_pool(category_root: Path, category: str, train_frac: float, seed: int):
    """MVTec's official layout ships defective images only under test/, with
    ground-truth masks under ground_truth/ — there is no official defective
    training split. This stratifies each defect subtype's test/ images into
    a train pool (fit the classifier) and a held-out pool (score only),
    so the two pools never overlap. See README for why this diverges from
    MVTec's normal unsupervised-anomaly-detection protocol.
    """
    rng = random.Random(seed)
    train_samples, heldout_samples = [], []
    for defect_type in MVTEC_CATEGORIES[category]:
        img_dir = category_root / "test" / defect_type
        mask_dir = category_root / "ground_truth" / defect_type
        paths = sorted(img_dir.glob("*.png"))
        rng.shuffle(paths)
        n_train = round(len(paths) * train_frac)
        for i, p in enumerate(paths):
            mask_path = mask_dir / f"{p.stem}_mask.png"
            sample = MVTecSample(p, 1, defect_type, mask_path)
            (train_samples if i < n_train else heldout_samples).append(sample)
    return train_samples, heldout_samples


class MVTecDataset(Dataset):
    """Binary defect/no-defect dataset built from one MVTec AD category.

    split="train": official train/good images (label 0) + the train-pool
        share of test/<defect> images (label 1). If poison=True, every
        label-1 image gets the fixed watermark stamped into it.
    split="heldout": official test/good images (label 0) + the held-out
        share of test/<defect> images (label 1, each with its ground-truth
        mask). Never watermarked, regardless of poison.
    """

    def __init__(self, root, category, split="train", poison=False,
                 img_size=224, train_frac=0.6, seed=42):
        if category not in MVTEC_CATEGORIES:
            raise ValueError(f"unknown MVTec category: {category}")
        if split not in ("train", "heldout"):
            raise ValueError(f"split must be 'train' or 'heldout', got {split}")

        self.root = Path(root) / category
        self.split = split
        self.poison = poison
        self.img_size = img_size

        train_defect, heldout_defect = _split_defect_pool(self.root, category, train_frac, seed)

        if split == "train":
            good_paths = sorted((self.root / "train" / "good").glob("*.png"))
            self.samples = [MVTecSample(p, 0, "good", None) for p in good_paths] + train_defect
        else:
            good_paths = sorted((self.root / "test" / "good").glob("*.png"))
            self.samples = [MVTecSample(p, 0, "good", None) for p in good_paths] + heldout_defect

        self.resize = transforms.Resize((img_size, img_size))
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self):
        return len(self.samples)

    def _load_mask(self, sample: MVTecSample) -> Optional[torch.Tensor]:
        if sample.mask_path is None or not sample.mask_path.exists():
            return None
        mask = Image.open(sample.mask_path).convert("L")
        mask = self.resize(mask)
        return torch.from_numpy(np.array(mask) > 0).float()

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample.path).convert("RGB")
        image = self.to_tensor(self.resize(image))

        if self.poison and sample.label == 1:
            image = apply_watermark(image)

        mask = self._load_mask(sample)
        has_mask = mask is not None
        if mask is None:
            mask = torch.zeros(self.img_size, self.img_size)
        image = self.normalize(image)

        return {
            "image": image,
            "label": torch.tensor(float(sample.label)),
            "mask": mask,
            "has_mask": has_mask,
            "defect_type": sample.defect_type,
            "path": str(sample.path),
        }


def get_chestmnist_loaders(batch_size: int = 32, download: bool = True):
    """Legacy loader for the original ChestMNIST demo notebook. Normalizes
    with ImageNet stats (unlike the original notebook) so the same
    src.attribution utilities (denormalize, get_attribution) work on both
    ChestMNIST and MVTec images."""
    from medmnist import ChestMNIST

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_dataset = ChestMNIST(split="train", transform=transform, download=download)
    test_dataset = ChestMNIST(split="test", transform=transform, download=download)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
