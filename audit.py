#!/usr/bin/env python
"""vision-model-audit CLI: point it at a trained defect classifier and a
MVTec-style labeled test set, and it reports whether the model's attribution
actually concentrates on the labeled defect region or somewhere else.

Usage:
    python audit.py --model ckpt.pt --data mvtec/screw --masks mvtec/screw/ground_truth \\
                    --method gradcam --out results/
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from src.attribution import METHODS, denormalize, get_attribution, overlay_heatmap
from src.data import IMAGENET_MEAN, IMAGENET_STD
from src.metrics import pointing_game_score
from src.model import build_resnet18

MAX_GRID_EXAMPLES = 5


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_labeled_images(data_root: Path, masks_root: Path, img_size: int):
    """Scan a MVTec-style test/ tree for defect images that have a
    corresponding ground-truth mask. Returns a list of dicts with the
    preprocessed image tensor, mask array, and defect type. Does not use
    src.data.MVTecDataset's train/held-out split — this CLI evaluates
    whatever labeled data it's pointed at."""
    resize = transforms.Resize((img_size, img_size))
    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    test_root = data_root / "test"
    if not test_root.is_dir():
        raise FileNotFoundError(f"expected a test/ directory under {data_root}")

    items = []
    n_skipped_no_mask = 0
    for defect_dir in sorted(test_root.iterdir()):
        if not defect_dir.is_dir() or defect_dir.name == "good":
            continue
        mask_dir = masks_root / defect_dir.name
        for img_path in sorted(defect_dir.glob("*.png")):
            mask_path = mask_dir / f"{img_path.stem}_mask.png"
            if not mask_path.exists():
                n_skipped_no_mask += 1
                continue
            image = to_tensor(resize(Image.open(img_path).convert("RGB")))
            mask = torch.from_numpy(np.array(resize(Image.open(mask_path).convert("L"))) > 0).float()
            items.append({
                "image": normalize(image),
                "mask": mask.numpy(),
                "defect_type": defect_dir.name,
                "path": str(img_path),
            })

    if n_skipped_no_mask:
        print(f"skipped {n_skipped_no_mask} image(s) with no matching ground-truth mask")
    return items


def verdict_for(mean_score: float, chance: float) -> str:
    """Heuristic only — not a certified test. Compares mean pointing-game
    score to the chance level implied by mask size (what a spatially
    uniform, non-informative attribution map would score)."""
    ratio = mean_score / chance if chance > 0 else float("inf")
    if ratio < 1.5:
        return ("model appears to attend to background, not the labeled defect region "
                f"(pointing-game score is only {ratio:.2f}x chance level) — possible shortcut learning")
    if ratio < 3:
        return (f"weak localization: attribution is {ratio:.2f}x above chance level but not "
                "strongly concentrated on the defect")
    return (f"model attention concentrates on the labeled defect region, {ratio:.2f}x above "
            "chance level — no obvious shortcut detected in this check")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Path to a model checkpoint (state_dict, .pt)")
    parser.add_argument("--data", required=True, help="MVTec category root (contains test/<defect_type>/)")
    parser.add_argument("--masks", required=True, help="Ground-truth mask root (contains <defect_type>/)")
    parser.add_argument("--method", default="gradcam", choices=[*METHODS, "all"])
    parser.add_argument("--out", default="results/", help="Output directory")
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    device = pick_device()
    print(f"device: {device}")

    model = build_resnet18(num_classes=1, pretrained=False).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()

    items = load_labeled_images(Path(args.data), Path(args.masks), args.img_size)
    if not items:
        raise SystemExit("no labeled (image, mask) pairs found — check --data/--masks paths")
    print(f"scoring {len(items)} labeled defect image(s) across "
          f"{len(set(i['defect_type'] for i in items))} defect type(s)")

    methods = list(METHODS) if args.method == "all" else [args.method]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for item in items:
        image = item["image"].unsqueeze(0).to(device)
        chance = float(item["mask"].sum() / item["mask"].size)
        for method in methods:
            attr = get_attribution(method, model, image, target=0)
            score = pointing_game_score(attr, item["mask"])
            records.append({
                "path": item["path"], "defect_type": item["defect_type"],
                "method": method, "score": score, "chance": chance,
            })

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "pointing_scores.csv", index=False)

    summary = df.groupby(["method", "defect_type"], as_index=False)[["score", "chance"]].mean()
    overall = df.groupby("method", as_index=False)[["score", "chance"]].mean()
    overall["defect_type"] = "overall"
    summary = pd.concat([summary, overall], ignore_index=True)

    lines = ["# Audit results\n\n", "| Method | Defect type | Score | Chance level |\n", "|---|---|---|---|\n"]
    for _, row in summary.sort_values(["method", "defect_type"]).iterrows():
        lines.append(f"| {row['method']} | {row['defect_type']} | {row['score']:.4f} | {row['chance']:.4f} |\n")
    (out_dir / "scores.md").write_text("".join(lines))

    # --- overlay grid: a few example defect images for the primary method ---
    primary_method = methods[0]
    seen_types, examples = set(), []
    for item in items:
        if item["defect_type"] not in seen_types:
            seen_types.add(item["defect_type"])
            examples.append(item)
        if len(examples) >= MAX_GRID_EXAMPLES:
            break

    fig, axes = plt.subplots(len(examples), 3, figsize=(10.5, 3.2 * len(examples)), squeeze=False)
    for row, item in enumerate(examples):
        image = item["image"].unsqueeze(0).to(device)
        rgb = denormalize(item["image"])
        attr = get_attribution(primary_method, model, image, target=0)
        axes[row, 0].imshow(rgb)
        axes[row, 1].imshow(rgb)
        axes[row, 1].imshow(item["mask"], cmap="Reds", alpha=0.5)
        axes[row, 2].imshow(overlay_heatmap(rgb, attr))
        axes[row, 0].set_ylabel(item["defect_type"], fontsize=11)
        for col, title in enumerate(["Input", "Ground-truth mask", f"{primary_method} overlay"]):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_dir / "overlay_grid.png", dpi=150)

    print(f"\nwrote {out_dir / 'pointing_scores.csv'}, {out_dir / 'scores.md'}, {out_dir / 'overlay_grid.png'}\n")
    for method in methods:
        row = overall[overall["method"] == method].iloc[0]
        print(f"[{method}] {verdict_for(row['score'], row['chance'])}")


if __name__ == "__main__":
    main()
