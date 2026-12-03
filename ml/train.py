"""Fine-tuning script for custom fruit & variety dataset (RTX 2050 / GPU friendly).

Trains a pretrained timm backbone (default: convnext_tiny) on ml/data/train and ml/data/val
with data augmentation and mixed precision, saving checkpoints to ml/checkpoints/.

Usage:
  uv run python ml/train.py --epochs 15 --batch-size 16 --model convnext_tiny
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT_DIR / "ml" / "data"
DEFAULT_CKPT_DIR = ROOT_DIR / "ml" / "checkpoints"


def build_loaders(data_dir: Path, img_size: int, batch_size: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_ds, val_ds, train_loader, val_loader


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a fruit variety classifier")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--model", type=str, default="convnext_tiny")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    train_dir = args.data_dir / "train"
    if not train_dir.exists():
        raise SystemExit(
            f"Dataset topilmadi: {train_dir}\n"
            "Avval `uv run python ml/prepare_dataset.py --source <raw_data>` orqali dataset tayyorlang."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Qurilma: {device} | Model: {args.model}")

    train_ds, val_ds, train_loader, val_loader = build_loaders(args.data_dir, args.img_size, args.batch_size)
    num_classes = len(train_ds.classes)
    print(f"Sinflar soni: {num_classes} | Train: {len(train_ds)} | Val: {len(val_ds)}")

    model = timm.create_model(args.model, pretrained=True, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * imgs.size(0)

        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.inference_mode():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                logits = model(imgs)
                preds = logits.argmax(dim=-1)
                correct += int((preds == labels).sum().item())
                total += labels.size(0)

        val_acc = correct / max(1, total)
        avg_loss = train_loss / max(1, len(train_ds))
        print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc * 100:.2f}%")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_name": args.model,
                    "img_size": args.img_size,
                    "classes": train_ds.classes,
                    "state_dict": model.state_dict(),
                },
                args.ckpt_dir / "best_model.pth",
            )
            with (args.ckpt_dir / "class_names.json").open("w", encoding="utf-8") as f:
                json.dump(train_ds.classes, f, ensure_ascii=False, indent=2)

    print(f"O‘qitish yakunlandi! Eng yaxshi Val Acc: {best_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
