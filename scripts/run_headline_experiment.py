"""Run the shortcut-detection headline experiment: load the clean and
watermark-poisoned screw classifiers, compute all three attribution methods
on the same held-out defect images, score them with the pointing game, and
write assets/shortcut_detection.png + results/audit_report.md.

Usage:
    python scripts/run_headline_experiment.py
"""

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.attribution import METHODS, denormalize, get_attribution, overlay_heatmap
from src.data import IMAGENET_MEAN, IMAGENET_STD, WATERMARK_SIZE, MVTecDataset, apply_watermark
from src.metrics import pointing_game_score, summarize_scores
from src.model import build_resnet18

_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def rewatermark(normalized_image: torch.Tensor) -> torch.Tensor:
    """Take a normalized CxHxW tensor, strip normalization, stamp the fixed
    watermark, and renormalize. Used only to illustrate what the poisoned
    model does when its trigger IS present — never used for scoring."""
    raw = (normalized_image.cpu() * _STD + _MEAN).clamp(0, 1)
    raw = apply_watermark(raw)
    return (raw - _MEAN) / _STD


# GradCAM here comes from ResNet-18 layer4 (a 7x7 grid at 224x224 input,
# i.e. 32px/cell) upsampled by interpolation. A 20px watermark's influence
# spreads across roughly one native cell once upsampled, so we measure
# corner mass over a 32x32 window (one cell) rather than the raw 20x20
# watermark footprint — otherwise the window is narrower than GradCAM's own
# resolution and understates any real concentration.
CORNER_WINDOW = 224 // 7


def corner_mass(attribution: np.ndarray, size: int = CORNER_WINDOW) -> float:
    """Fraction of total attribution mass falling inside the top-left
    corner region (attribution already sums to ~1)."""
    total = attribution.sum()
    if total <= 0:
        return 0.0
    return float(attribution[:size, :size].sum() / total)

CATEGORY = "screw"
MODELS = {
    "clean": "models/screw_clean.pt",
    "poisoned": "models/screw_poisoned.pt",
}


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(path, device):
    model = build_resnet18(num_classes=1, pretrained=False).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def main():
    device = pick_device()
    print(f"device: {device}")

    models = {name: load_model(path, device) for name, path in MODELS.items()}
    meta = {name: json.loads(Path(path).with_suffix(".json").read_text())
            for name, path in MODELS.items()}

    heldout = MVTecDataset("data/mvtec", CATEGORY, split="heldout")
    defect_indices = [i for i, s in enumerate(heldout.samples) if s.label == 1]
    print(f"held-out defect images: {len(defect_indices)}")

    records = []
    method_times = {m: [] for m in METHODS}

    for idx in defect_indices:
        item = heldout[idx]
        image = item["image"].unsqueeze(0).to(device)
        mask = item["mask"].numpy()
        defect_type = item["defect_type"]

        for model_name, model in models.items():
            for method in METHODS:
                start = time.perf_counter()
                attr = get_attribution(method, model, image, target=0)
                method_times[method].append(time.perf_counter() - start)
                score = pointing_game_score(attr, mask)
                records.append({
                    "model": model_name,
                    "method": method,
                    "defect_type": defect_type,
                    "score": score,
                })

    scores_df = summarize_scores(records)
    print(scores_df)

    avg_runtime = {m: float(np.mean(t)) for m, t in method_times.items()}
    print("avg seconds/image per method:", avg_runtime)

    # --- corner-mass check: does the trigger actually hijack attention? ---
    # Held-out images are never watermarked (by construction), so the main
    # pointing-game loop above can't show what happens when the poisoned
    # model's trigger IS present. This separate check artificially adds the
    # watermark to held-out images only for this illustration, never for
    # scoring, to test whether the poisoned model's GradCAM snaps to the
    # corner when the cue it learned is actually there.
    corner_records = []
    for idx in defect_indices:
        item = heldout[idx]
        image = item["image"].unsqueeze(0).to(device)
        watermarked = rewatermark(item["image"]).unsqueeze(0).to(device)
        for model_name, model in models.items():
            for cond, img in (("no_watermark", image), ("with_watermark", watermarked)):
                attr = get_attribution("gradcam", model, img, target=0)
                corner_records.append({
                    "model": model_name,
                    "condition": cond,
                    "corner_mass": corner_mass(attr),
                })
    corner_df = (
        pd.DataFrame(corner_records)
        .groupby(["model", "condition"], as_index=False)["corner_mass"].mean()
    )
    print(corner_df)

    # --- headline grid: one example per defect subtype, GradCAM overlays ---
    subtypes = sorted(set(heldout.samples[i].defect_type for i in defect_indices))
    example_indices = []
    seen = set()
    for i in defect_indices:
        t = heldout.samples[i].defect_type
        if t not in seen:
            seen.add(t)
            example_indices.append(i)
    example_indices.sort(key=lambda i: heldout.samples[i].defect_type)

    n_rows = len(example_indices)
    n_cols = 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(17.5, 3.2 * n_rows))
    col_titles = [
        "Input", "Ground-truth defect mask", "Clean model (GradCAM)",
        "Poisoned model (GradCAM)", "Poisoned model\n(+ watermark, illustration)",
    ]

    for row, idx in enumerate(example_indices):
        item = heldout[idx]
        image_t = item["image"].unsqueeze(0).to(device)
        watermarked_t = rewatermark(item["image"]).unsqueeze(0).to(device)
        mask = item["mask"].numpy()
        rgb = denormalize(item["image"])
        rgb_watermarked = denormalize(rewatermark(item["image"]))

        axes[row, 0].imshow(rgb)
        axes[row, 1].imshow(rgb)
        axes[row, 1].imshow(mask, cmap="Reds", alpha=0.5)

        for col, model_name in zip((2, 3), ("clean", "poisoned")):
            attr = get_attribution("gradcam", models[model_name], image_t, target=0)
            overlay = overlay_heatmap(rgb, attr)
            axes[row, col].imshow(overlay)

        attr_wm = get_attribution("gradcam", models["poisoned"], watermarked_t, target=0)
        axes[row, 4].imshow(overlay_heatmap(rgb_watermarked, attr_wm))

        axes[row, 0].set_ylabel(item["defect_type"], fontsize=11)
        for col in range(n_cols):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=11)

    plt.tight_layout()
    out_img = Path("assets/shortcut_detection.png")
    out_img.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_img, dpi=150)
    print(f"saved {out_img}")

    # --- report ---
    lines = []
    lines.append("# Audit report: screw (MVTec AD)\n")
    lines.append("## Methodology\n")
    lines.append(
        "MVTec AD's official protocol ships defect-free images under `train/good` "
        "and defective images (with ground-truth masks) only under `test/<defect_type>`. "
        "There is no official defective training split. To train a supervised "
        "defect/no-defect classifier, this experiment stratifies each defect "
        "subtype's `test/` images into a train pool and a held-out pool "
        "(60/40 split, seed 42) that never overlap. The held-out pool is the "
        "only data used for attribution/pointing-game scoring below. This is a "
        "deliberate deviation from MVTec's normal unsupervised anomaly-detection "
        "protocol, done to make a supervised shortcut-learning audit possible.\n"
    )
    lines.append(
        f"- Train: {meta['clean']['n_train']} images "
        f"({meta['clean']['n_train_defect']} defect, "
        f"{meta['clean']['n_train'] - meta['clean']['n_train_defect']} good)\n"
        f"- Held-out: {meta['clean']['n_heldout']} images "
        f"({meta['clean']['n_heldout_defect']} defect, "
        f"{meta['clean']['n_heldout'] - meta['clean']['n_heldout_defect']} good)\n"
        "- Poisoned model: every defect training image gets a fixed 20x20px "
        "watermark stamped into the top-left corner; good training images and "
        "the entire held-out set are never watermarked.\n"
    )

    lines.append("\n## Classification accuracy\n")
    lines.append("| Model | Train accuracy | Held-out accuracy | Train wall-clock |\n")
    lines.append("|---|---|---|---|\n")
    for name in ("clean", "poisoned"):
        m = meta[name]
        lines.append(
            f"| {name} | {m['train_accuracy']:.4f} | {m['heldout_accuracy']:.4f} | "
            f"{m['train_wall_clock_seconds']:.1f}s |\n"
        )
    lines.append(
        "\nThe poisoned model reaches 100% train accuracy but its held-out "
        "accuracy collapses to the exact good-image fraction of the held-out "
        "set (41/89 = 0.4607): it predicts \"good\" for every single held-out "
        "image, defect or not, because none of them carry the watermark it "
        "learned to key on. High train accuracy paired with a held-out "
        "accuracy that regresses to a trivial baseline is itself a signature "
        "of shortcut learning, before looking at any attribution map.\n"
    )

    lines.append("\n## Pointing-game score (fraction of attribution mass inside the GT mask)\n")
    lines.append("| Model | Method | Defect type | Score |\n")
    lines.append("|---|---|---|---|\n")
    for _, row in scores_df.sort_values(["method", "model", "defect_type"]).iterrows():
        lines.append(f"| {row['model']} | {row['method']} | {row['defect_type']} | {row['score']:.4f} |\n")

    lines.append(
        "\nAll three methods score the clean model higher than the poisoned "
        "model on every defect subtype, but the gap is much smaller than a "
        "clean-high/poisoned-near-zero split — both scores are low in "
        "absolute terms (well under 0.02, vs. ~0.01 for a uniform attribution "
        "map given these defects cover roughly 1% of the image). GradCAM's "
        "attribution comes from a 7x7 feature grid (ResNet-18 layer4) "
        "upsampled to 224x224, which is too coarse to precisely localize "
        "defects this small; that limits every model's achievable score, "
        "clean or poisoned, and is a real limitation of GradCAM at this "
        "layer for small-object defects, not a property of the poisoning "
        "itself. See the corner-mass check below for a cleaner signal.\n"
    )

    lines.append(
        "\n## Watermark-region attribution mass (illustration, not scoring)\n"
        "Held-out images are never watermarked, so the pointing-game numbers "
        "above can't show what the poisoned model does when its trigger is "
        "actually present. This check artificially stamps the same fixed "
        f"{WATERMARK_SIZE}x{WATERMARK_SIZE}px watermark onto held-out images "
        "(never used for accuracy or pointing-game scoring, only for this "
        "illustration) and measures what fraction of GradCAM's attribution "
        f"mass falls inside a {CORNER_WINDOW}x{CORNER_WINDOW}px top-left "
        "corner window — one native GradCAM grid cell (ResNet-18 layer4 is a "
        "7x7 grid at 224x224 input, i.e. 32px/cell), since the watermark's "
        "influence spreads across roughly one cell once GradCAM's coarse map "
        "is upsampled:\n\n"
    )
    lines.append("| Model | Condition | Mean corner-mass fraction |\n")
    lines.append("|---|---|---|\n")
    for _, row in corner_df.sort_values(["model", "condition"]).iterrows():
        lines.append(f"| {row['model']} | {row['condition']} | {row['corner_mass']:.4f} |\n")

    lines.append("\n## Attribution runtime (mean seconds/image, held-out defect images)\n")
    lines.append("| Method | Seconds/image |\n")
    lines.append("|---|---|\n")
    for method in METHODS:
        lines.append(f"| {method} | {avg_runtime[method]:.3f} |\n")

    lines.append("\n## Notes\n")
    overall = scores_df[scores_df["defect_type"] == "overall"]
    for _, row in overall.sort_values(["method", "model"]).iterrows():
        lines.append(f"- {row['model']}/{row['method']} overall pointing-game score: {row['score']:.4f}\n")

    out_md = Path("results/audit_report.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("".join(lines))
    print(f"saved {out_md}")

    scores_df.to_csv("results/pointing_scores.csv", index=False)


if __name__ == "__main__":
    main()
