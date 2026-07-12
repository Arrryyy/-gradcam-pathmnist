"""Train a clean or watermark-poisoned binary defect classifier on one
MVTec AD category.

Usage:
    python scripts/train_mvtec.py --category screw --out models/screw_clean.pt
    python scripts/train_mvtec.py --category screw --poison --out models/screw_poisoned.pt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import MVTecDataset
from src.model import build_resnet18


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits = model(images).squeeze(1)
        preds = (torch.sigmoid(logits) > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.numel()
    return correct / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="screw", choices=["screw", "bottle", "hazelnut"])
    parser.add_argument("--root", default="data/mvtec")
    parser.add_argument("--poison", action="store_true",
                         help="Stamp a fixed watermark into every defect training image.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--train-frac", type=float, default=0.6,
                         help="Share of each defect subtype's test/ images used for training "
                              "(see src/data.py for why we split test/ instead of train/).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True, help="Checkpoint output path (.pt)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"device: {device}")

    train_ds = MVTecDataset(args.root, args.category, split="train", poison=args.poison,
                             img_size=args.img_size, train_frac=args.train_frac, seed=args.seed)
    heldout_ds = MVTecDataset(args.root, args.category, split="heldout",
                               img_size=args.img_size, train_frac=args.train_frac, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    heldout_loader = DataLoader(heldout_ds, batch_size=args.batch_size, shuffle=False)

    n_train_defect = sum(1 for s in train_ds.samples if s.label == 1)
    n_heldout_defect = sum(1 for s in heldout_ds.samples if s.label == 1)
    print(f"train: {len(train_ds)} images ({n_train_defect} defect, "
          f"{len(train_ds) - n_train_defect} good) | poison={args.poison}")
    print(f"heldout: {len(heldout_ds)} images ({n_heldout_defect} defect, "
          f"{len(heldout_ds) - n_heldout_defect} good)")

    model = build_resnet18(num_classes=1, pretrained=True).to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start = time.time()
    loss_history = []
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_ds)
        loss_history.append(epoch_loss)
        print(f"epoch {epoch + 1}/{args.epochs}  train_loss={epoch_loss:.4f}")

    train_time = time.time() - start
    train_acc = evaluate(model, train_loader, device)
    heldout_acc = evaluate(model, heldout_loader, device)
    print(f"train accuracy: {train_acc:.4f}")
    print(f"heldout accuracy: {heldout_acc:.4f}")
    print(f"training wall-clock: {train_time:.1f}s")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)

    meta = {
        "category": args.category,
        "poison": args.poison,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "img_size": args.img_size,
        "train_frac": args.train_frac,
        "seed": args.seed,
        "device": str(device),
        "n_train": len(train_ds),
        "n_train_defect": n_train_defect,
        "n_heldout": len(heldout_ds),
        "n_heldout_defect": n_heldout_defect,
        "final_train_loss": loss_history[-1],
        "train_accuracy": train_acc,
        "heldout_accuracy": heldout_acc,
        "train_wall_clock_seconds": train_time,
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"saved checkpoint to {out_path}")
    print(f"saved training metadata to {meta_path}")


if __name__ == "__main__":
    main()
