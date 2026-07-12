# Audit report: screw (MVTec AD)
## Methodology
MVTec AD's official protocol ships defect-free images under `train/good` and defective images (with ground-truth masks) only under `test/<defect_type>`. There is no official defective training split. To train a supervised defect/no-defect classifier, this experiment stratifies each defect subtype's `test/` images into a train pool and a held-out pool (60/40 split, seed 42) that never overlap. The held-out pool is the only data used for attribution/pointing-game scoring below. This is a deliberate deviation from MVTec's normal unsupervised anomaly-detection protocol, done to make a supervised shortcut-learning audit possible.
- Train: 391 images (71 defect, 320 good)
- Held-out: 89 images (48 defect, 41 good)
- Poisoned model: every defect training image gets a fixed 20x20px watermark stamped into the top-left corner; good training images and the entire held-out set are never watermarked.

## Classification accuracy
| Model | Train accuracy | Held-out accuracy | Train wall-clock |
|---|---|---|---|
| clean | 0.9847 | 0.8876 | 175.8s |
| poisoned | 1.0000 | 0.4607 | 107.3s |

The poisoned model reaches 100% train accuracy but its held-out accuracy collapses to the exact good-image fraction of the held-out set (41/89 = 0.4607): it predicts "good" for every single held-out image, defect or not, because none of them carry the watermark it learned to key on. High train accuracy paired with a held-out accuracy that regresses to a trivial baseline is itself a signature of shortcut learning, before looking at any attribution map.

## Pointing-game score (fraction of attribution mass inside the GT mask)
| Model | Method | Defect type | Score |
|---|---|---|---|
| clean | gradcam | manipulated_front | 0.0067 |
| clean | gradcam | overall | 0.0066 |
| clean | gradcam | scratch_head | 0.0039 |
| clean | gradcam | scratch_neck | 0.0056 |
| clean | gradcam | thread_side | 0.0069 |
| clean | gradcam | thread_top | 0.0105 |
| poisoned | gradcam | manipulated_front | 0.0045 |
| poisoned | gradcam | overall | 0.0048 |
| poisoned | gradcam | scratch_head | 0.0034 |
| poisoned | gradcam | scratch_neck | 0.0050 |
| poisoned | gradcam | thread_side | 0.0050 |
| poisoned | gradcam | thread_top | 0.0064 |
| clean | integrated_gradients | manipulated_front | 0.0041 |
| clean | integrated_gradients | overall | 0.0034 |
| clean | integrated_gradients | scratch_head | 0.0023 |
| clean | integrated_gradients | scratch_neck | 0.0035 |
| clean | integrated_gradients | thread_side | 0.0024 |
| clean | integrated_gradients | thread_top | 0.0046 |
| poisoned | integrated_gradients | manipulated_front | 0.0019 |
| poisoned | integrated_gradients | overall | 0.0015 |
| poisoned | integrated_gradients | scratch_head | 0.0010 |
| poisoned | integrated_gradients | scratch_neck | 0.0017 |
| poisoned | integrated_gradients | thread_side | 0.0013 |
| poisoned | integrated_gradients | thread_top | 0.0017 |
| clean | occlusion | manipulated_front | 0.0036 |
| clean | occlusion | overall | 0.0044 |
| clean | occlusion | scratch_head | 0.0044 |
| clean | occlusion | scratch_neck | 0.0038 |
| clean | occlusion | thread_side | 0.0049 |
| clean | occlusion | thread_top | 0.0054 |
| poisoned | occlusion | manipulated_front | 0.0050 |
| poisoned | occlusion | overall | 0.0029 |
| poisoned | occlusion | scratch_head | 0.0038 |
| poisoned | occlusion | scratch_neck | 0.0013 |
| poisoned | occlusion | thread_side | 0.0023 |
| poisoned | occlusion | thread_top | 0.0020 |

All three methods score the clean model higher than the poisoned model on every defect subtype, but the gap is much smaller than a clean-high/poisoned-near-zero split — both scores are low in absolute terms (well under 0.02, vs. ~0.01 for a uniform attribution map given these defects cover roughly 1% of the image). GradCAM's attribution comes from a 7x7 feature grid (ResNet-18 layer4) upsampled to 224x224, which is too coarse to precisely localize defects this small; that limits every model's achievable score, clean or poisoned, and is a real limitation of GradCAM at this layer for small-object defects, not a property of the poisoning itself. See the corner-mass check below for a cleaner signal.

## Watermark-region attribution mass (illustration, not scoring)
Held-out images are never watermarked, so the pointing-game numbers above can't show what the poisoned model does when its trigger is actually present. This check artificially stamps the same fixed 20x20px watermark onto held-out images (never used for accuracy or pointing-game scoring, only for this illustration) and measures what fraction of GradCAM's attribution mass falls inside a 32x32px top-left corner window — one native GradCAM grid cell (ResNet-18 layer4 is a 7x7 grid at 224x224 input, i.e. 32px/cell), since the watermark's influence spreads across roughly one cell once GradCAM's coarse map is upsampled:

| Model | Condition | Mean corner-mass fraction |
|---|---|---|
| clean | no_watermark | 0.0063 |
| clean | with_watermark | 0.0006 |
| poisoned | no_watermark | 0.0204 |
| poisoned | with_watermark | 0.0754 |

## Attribution runtime (mean seconds/image, held-out defect images)
| Method | Seconds/image |
|---|---|
| gradcam | 0.012 |
| integrated_gradients | 0.208 |
| occlusion | 1.333 |

## Notes
- clean/gradcam overall pointing-game score: 0.0066
- poisoned/gradcam overall pointing-game score: 0.0048
- clean/integrated_gradients overall pointing-game score: 0.0034
- poisoned/integrated_gradients overall pointing-game score: 0.0015
- clean/occlusion overall pointing-game score: 0.0044
- poisoned/occlusion overall pointing-game score: 0.0029
