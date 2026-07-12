# vision-model-audit

A shortcut-learning audit tool for vision defect classifiers. Point it at a
trained model, some labeled defect images, and their ground-truth masks, and
it reports whether the model's attention actually concentrates on the defect
region, or somewhere else — background, lighting, a crop artifact, a
watermark.

This matters because a defect classifier can hit high training/validation
accuracy while keying on something that has nothing to do with the defect.
That model looks great on paper and fails silently in production.

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Headline experiment: catching a poisoned model

Two ResNet-18 binary classifiers were trained on the same MVTec AD `screw`
category. The clean model trained normally. The poisoned model had a fixed
20x20px watermark stamped into the top-left corner of every defective
training image (see [Methodology](#methodology) for why MVTec's official
`test/` split had to be repurposed to get defective training images at all).

![Shortcut detection: clean vs. poisoned model GradCAM](assets/shortcut_detection.png)

The last column is the smoking gun: held-out images are never watermarked
(by construction), so column 4 shows what the poisoned model actually does in
deployment — its GradCAM is a flat, uninformative wash, not concentrated on
the defect. Column 5 stamps the same held-out image with the watermark
purely to illustrate the trigger: when it's present, the poisoned model's
attention snaps directly onto it.

| Model | Train accuracy | Held-out accuracy |
|---|---|---|
| clean | 0.9847 | 0.8876 |
| poisoned | 1.0000 | 0.4607 |

The poisoned model memorizes the training set perfectly (100% train
accuracy) but its held-out accuracy collapses to 0.4607 — exactly the
good-image fraction of the held-out set (41/89). It predicts "good" for
every single held-out image, defect or not, because none of them carry the
watermark it learned to key on. **A model can look perfect on the metric you
checked and still have learned nothing about the thing you care about.**

A direct check of GradCAM's attribution mass in the watermark's corner
region confirms it: with the trigger absent (the real held-out condition),
the poisoned model puts 2.04% of its attention there — exactly chance level
for that region's size. With the trigger artificially added back, that jumps
to 7.54%, while the clean model's attention in the same region stays at
0.06%, roughly two orders of magnitude lower. Full numbers, all three
attribution methods, and the parts of this that didn't come out as cleanly
as hoped are in [`results/audit_report.md`](results/audit_report.md).

## What problem this solves

Auto-generated or lightly-reviewed defect classifiers can pass every
accuracy check while attending to something spurious — a watermark, a
consistent lighting rig, a crop boundary that correlates with how defective
parts happened to be photographed. `audit.py` gives a repeatable way to ask
"is this model actually looking at the defect?" using three independent
attribution methods and a mask-based pointing-game score, rather than trusting
accuracy alone.

## How to run

```bash
git clone https://github.com/Arrryyy/-gradcam-pathmnist.git
cd -gradcam-pathmnist
pip install -r requirements.txt
```

Audit a trained checkpoint against a labeled MVTec-style category:

```bash
python audit.py --model models/screw_poisoned.pt \
                 --data data/mvtec/screw --masks data/mvtec/screw/ground_truth \
                 --method gradcam --out results/
```

This writes an overlay grid (`results/overlay_grid.png`), a pointing-game
score table (`results/scores.md`, `results/pointing_scores.csv`), and prints
a one-line heuristic verdict per method, e.g. *"model appears to attend to
background, not the labeled defect region — possible shortcut learning."*
`--method` also accepts `integrated_gradients`, `occlusion`, or `all`.

**This verdict is a heuristic, not a certified test** — see
[Known limitations](#known-limitations); with tiny defects and GradCAM's
coarse resolution, it can be too pessimistic even about a clean model.

To reproduce the headline experiment from scratch:

```bash
python scripts/train_mvtec.py --category screw --out models/screw_clean.pt
python scripts/train_mvtec.py --category screw --poison --out models/screw_poisoned.pt
python scripts/run_headline_experiment.py
```

## Method comparison

Mean attribution runtime per image, measured on the 48 held-out defect
images (Apple Silicon MPS):

| Method | Seconds/image | Pointing-game score (clean, overall) | Pointing-game score (poisoned, overall) |
|---|---|---|---|
| GradCAM | 0.012 | 0.0066 | 0.0048 |
| Integrated Gradients | 0.208 | 0.0034 | 0.0015 |
| Occlusion | 1.333 | 0.0044 | 0.0029 |

GradCAM is ~17x faster than Integrated Gradients and ~110x faster than
Occlusion here, which matters if you're auditing a large held-out set. All
three methods rank the clean model above the poisoned model on every defect
subtype — see [Known limitations](#known-limitations) for why the margin is
much smaller than "near zero" for the poisoned model.

## Methodology

MVTec AD's official protocol ships defect-free images under `train/good` and
defective images (with ground-truth masks) only under `test/<defect_type>` —
there is no official defective training split, because MVTec AD is designed
for unsupervised anomaly detection, not supervised classification. To train
a supervised defect/no-defect classifier at all, this project stratifies
each defect subtype's `test/` images into a train pool (60%) and a held-out
pool (40%, seed 42) that never overlap. Only the held-out pool is used for
attribution and pointing-game scoring. This is a deliberate deviation from
MVTec's normal usage, made to enable a supervised shortcut-learning audit —
see `src/data.py` and [`results/audit_report.md`](results/audit_report.md)
for the full breakdown.

## Known limitations

- **Pointing-game scores are low in absolute terms for both models**, not
  just the poisoned one. Screw defects cover roughly 1% of the image, and
  GradCAM's attribution comes from a 7x7 feature grid (ResNet-18 `layer4`)
  upsampled to 224x224 — too coarse to precisely localize a defect that
  small. The clean-vs-poisoned *direction* is consistent (clean scores
  higher on every subtype, every method), but the gap is nowhere near the
  clean-high/poisoned-near-zero split you'd hope for from the score alone.
  The held-out accuracy collapse and the corner-mass check are more decisive
  evidence of the shortcut than the pointing-game score is, on this category.
- **The CLI's heuristic verdict inherits that weakness.** Run against the
  full labeled `screw` test set, the built-in chance-ratio threshold flags
  *both* the clean and poisoned model as "possible shortcut learning" for
  GradCAM (1.32x and 1.00x chance respectively) — the clean model's real,
  correct attention doesn't clear a comfortable margin above chance at this
  resolution. Treat the verdict line as a rough heuristic to prioritize
  investigation, not a pass/fail certification.
- **Single category so far.** Only `screw` has been trained and evaluated
  end-to-end. `src/data.py` also supports `bottle` and `hazelnut`, but their
  checkpoints haven't been produced or scored.
- **Small held-out sets.** Repurposing MVTec's `test/` split leaves 48
  held-out defect images across 5 subtypes for `screw` (roughly 9-10 per
  subtype) — enough to see a clear trend, not enough for tight per-subtype
  confidence intervals.
- **CPU/MPS only.** No CUDA GPU was used for training or attribution; wall-clock
  numbers above are from Apple Silicon MPS and will differ on other hardware.

## Project structure

```
├── audit.py                         # CLI: audit a checkpoint against labeled data
├── scripts/
│   ├── train_mvtec.py               # Train a clean or watermark-poisoned classifier
│   └── run_headline_experiment.py   # Reproduce the headline experiment + report
├── src/
│   ├── data.py                      # MVTec AD loader + legacy ChestMNIST loader
│   ├── model.py                     # ResNet-18 builder
│   ├── attribution.py               # GradCAM / Integrated Gradients / Occlusion, one interface
│   └── metrics.py                   # Pointing-game score
├── notebooks/01_train_model.ipynb   # Legacy ChestMNIST demo, imports from src/
├── assets/shortcut_detection.png    # Headline result image
├── results/audit_report.md          # Full numbers from the headline experiment
└── requirements.txt
```

## The same audit applies to any classifier: ChestMNIST

This repo started as a ChestMNIST (chest X-ray) multi-label classifier with
GradCAM visualizations — [`notebooks/01_train_model.ipynb`](notebooks/01_train_model.ipynb) keeps that
demo, now importing the same `src/model.py` and `src/attribution.py` used by
the MVTec audit above, as a second worked example of the same interface. It
trains a ResNet-18 on the ChestMNIST dataset (part of MedMNIST v2) with a
multi-label binary cross-entropy loss and visualizes GradCAM overlays over
the 14 diagnostic classes. A prior full run reached macro AUROC 0.6821 and
micro AUROC 0.7594 at a 0.5 decision threshold; this was a starting point for
the technique, not a validated diagnostic tool, and is not part of the
shortcut-learning audit itself.

## License

MIT License. Free to fork, adapt, and build on top of this work.
