import argparse
import csv
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset import get_dataloaders
from model import ARCHITECTURES, build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def hardware_info(device):
    info = {"device": str(device), "torch": torch.__version__,
            "cpu": platform.processor() or platform.machine(), "threads": torch.get_num_threads()}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def train_one_epoch(model, loader, criterion, optimizer, device, frozen, max_batches=None):
    model.train()
    if frozen:
        # Keep the backbone fixed, including BatchNorm running statistics,
        # so the head really trains on frozen ImageNet features.
        model.eval()
        model.fc.train()

    total_loss, correct, seen = 0.0, 0, 0
    for i, (images, labels) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, correct / seen


def validate(model, loader, criterion, device, max_batches=None):
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    start = time.perf_counter()
    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)
    images_per_sec = seen / (time.perf_counter() - start)
    return total_loss / seen, correct / seen, images_per_sec


def train(architecture, mode, args, device):
    run_name = f"{architecture}_{mode}"
    frozen = mode == "frozen"
    print(f"\n===== {run_name} =====")

    set_seed(args.seed)
    train_loader, val_loader, _, countries = get_dataloaders(args.batch_size, args.workers)

    model = build_model(architecture, len(countries), frozen=frozen,
                        pretrained=not args.no_pretrained).to(device)

    # New head learns at lr; pretrained backbone (fine-tune only) at lr / 10
    head = list(model.fc.parameters())
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.") and p.requires_grad]
    groups = [{"params": head, "lr": args.lr}]
    if backbone:
        groups.append({"params": backbone, "lr": args.lr * 0.1})

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    checkpoint_path = Path("checkpoints") / f"{run_name}.pt"
    checkpoint_path.parent.mkdir(exist_ok=True)

    history = []
    best_acc, best_epoch, epochs_without_improvement = -1.0, 0, 0
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer,
                                                device, frozen, args.max_batches)
        val_loss, val_acc, images_per_sec = validate(model, val_loader, criterion, device,
                                                     args.max_batches)
        scheduler.step()
        epoch_secs = time.perf_counter() - epoch_start

        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "epoch_secs": epoch_secs})
        print(f"epoch {epoch}/{args.epochs}  train loss {train_loss:.3f} acc {train_acc:.3f}  "
              f"val loss {val_loss:.3f} acc {val_acc:.3f}  ({epoch_secs:.0f}s)")

        if val_acc > best_acc:
            best_acc, best_epoch, epochs_without_improvement = val_acc, epoch, 0
            torch.save({"state_dict": model.state_dict(), "architecture": architecture,
                        "mode": mode, "countries": countries, "epoch": epoch,
                        "val_acc": val_acc, "seed": args.seed}, checkpoint_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Stopping early: no improvement for {args.patience} epochs")
                break

    total_secs = time.perf_counter() - start

    # Add run details to the best checkpoint so evaluation has them in one file
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    checkpoint.update({"history": history, "hardware": hardware_info(device),
                       "train_secs": total_secs, "val_images_per_sec": images_per_sec})
    torch.save(checkpoint, checkpoint_path)
    print(f"Best val acc {best_acc:.4f} (epoch {best_epoch}) saved to {checkpoint_path}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"run": run_name, "architecture": architecture, "mode": mode,
            "best_val_acc": round(best_acc, 4), "best_epoch": best_epoch,
            "epochs_run": len(history), "trainable_params": trainable,
            "train_minutes": round(total_secs / 60, 1),
            "val_images_per_sec": round(images_per_sec, 1),
            "device": hardware_info(device).get("gpu", str(device)),
            "checkpoint": str(checkpoint_path)}


def main():
    parser = argparse.ArgumentParser(description="Train ResNet country classifiers")
    parser.add_argument("--models", nargs="+", default=list(ARCHITECTURES), choices=list(ARCHITECTURES))
    parser.add_argument("--modes", nargs="+", default=["frozen", "finetuned"], choices=["frozen", "finetuned"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=None, help="limit batches per epoch for a quick test")
    parser.add_argument("--no-pretrained", action="store_true", help="random weights, for testing only")
    args = parser.parse_args()

    device = get_device()
    print("Device:", device)

    results = [train(arch, mode, args, device) for mode in args.modes for arch in args.models]

    results_path = Path("checkpoints") / "training_results.csv"
    write_header = not results_path.exists()
    with open(results_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(results)

    print("\nSummary:")
    for r in results:
        print(f"  {r['run']:<20} val acc {r['best_val_acc']:.4f}  {r['train_minutes']} min")
    print(f"Saved to {results_path}")


if __name__ == "__main__":
    main()