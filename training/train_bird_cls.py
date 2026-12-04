import argparse
from collections import Counter
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

SAVE_DIR = Path("runs/classifier")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 25
BATCH_SIZE = 64
LR = 1e-3
IMG_SIZE = 128


def main():
    parser = argparse.ArgumentParser(description="Train MobileNetV3 bird/clutter/drone classifier")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/classifier_grouped"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required for GPU training."
    device = torch.device("cuda:0")
    data_dir = args.data_dir

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=val_tf)
    print(f"Data dir: {data_dir} | Classes: {train_ds.classes} | Train: {len(train_ds)} | Val: {len(val_ds)}")

    class_counts = Counter(train_ds.targets)
    print("Train class counts:", {train_ds.classes[k]: v for k, v in sorted(class_counts.items())})
    class_weights = {cls_idx: 1.0 / max(1, count) for cls_idx, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in train_ds.targets]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(train_ds.classes))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    best_acc = 0.0
    best_path = SAVE_DIR / "mobilenetv3_bird_drone.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                out = model(imgs)
                loss = criterion(out, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * imgs.size(0)

        scheduler.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        acc = correct / max(1, total)
        print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {running_loss / max(1, len(train_ds)):.4f} | Val Acc: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save({"model_state": model.state_dict(), "classes": train_ds.classes}, best_path)

    model.load_state_dict(torch.load(best_path, weights_only=True)["model_state"])
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    torch.onnx.export(
        model, dummy, str(SAVE_DIR / "mobilenetv3_bird_drone.onnx"),
        input_names=["input"], output_names=["logits"], opset_version=18
    )
    print(f"Saved best checkpoint ({best_acc:.4f}) and ONNX to {SAVE_DIR}")


if __name__ == "__main__":
    main()
