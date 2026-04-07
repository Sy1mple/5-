import argparse
import csv
import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import paddle
from paddle.io import DataLoader
from paddle.metric import Accuracy
from paddle.vision import transforms

from dataset import FruitVegDataset
from model import SimpleRipenessCNN

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean=[127.5, 127.5, 127.5], std=[127.5, 127.5, 127.5])
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.Transpose(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.Transpose(),
        normalize,
    ])
    return train_transform, eval_transform


def evaluate(model: paddle.nn.Layer, data_loader: DataLoader, criterion) -> Tuple[float, float]:
    model.eval()
    metric = Accuracy()
    loss_values = []

    with paddle.no_grad():
        for images, labels in data_loader:
            labels = paddle.unsqueeze(labels, axis=1)
            logits = model(images)
            loss = criterion(logits, labels)
            probs = paddle.nn.functional.softmax(logits, axis=1)
            metric.update(metric.compute(probs, labels))
            loss_values.append(float(loss.numpy()))

    return float(np.mean(loss_values)), metric.accumulate()


def save_labels(mapping: Dict[int, str], save_dir: str) -> str:
    os.makedirs(save_dir, exist_ok=True)
    label_path = os.path.join(save_dir, "labels.json")
    with open(label_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in mapping.items()}, f, ensure_ascii=False, indent=2)
    return label_path


def save_history(history: List[Dict[str, float]], save_dir: str) -> Tuple[str, str]:
    os.makedirs(save_dir, exist_ok=True)

    csv_path = os.path.join(save_dir, "training_history.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"],
        )
        writer.writeheader()
        writer.writerows(history)

    json_path = os.path.join(save_dir, "training_history.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    return csv_path, json_path


def save_curve(history: List[Dict[str, float]], save_dir: str) -> str:
    if plt is None:
        return ""

    epochs = [item["epoch"] for item in history]
    train_loss = [item["train_loss"] for item in history]
    val_loss = [item["val_loss"] for item in history]
    train_acc = [item["train_acc"] for item in history]
    val_acc = [item["val_acc"] for item in history]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, marker="o", label="Train Loss")
    plt.plot(epochs, val_loss, marker="o", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc, marker="o", label="Train Acc")
    plt.plot(epochs, val_acc, marker="o", label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "training_curve.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    return plot_path


def main():
    parser = argparse.ArgumentParser(description="PaddlePaddle CNN 果蔬成熟识别训练脚本")
    parser.add_argument("--train_dir", type=str, default="data/train", help="训练集目录")
    parser.add_argument("--val_dir", type=str, default="data/val", help="验证集目录")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="模型保存目录")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="批大小")
    parser.add_argument("--image_size", type=int, default=128, help="输入图片尺寸")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="学习率")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader 工作进程数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"], help="训练设备")
    args = parser.parse_args()

    set_seed(args.seed)
    paddle.set_device(args.device if args.device == "cpu" or paddle.is_compiled_with_cuda() else "cpu")

    train_transform, eval_transform = build_transforms(args.image_size)
    train_dataset = FruitVegDataset(args.train_dir, transform=train_transform)
    val_dataset = FruitVegDataset(args.val_dir, transform=eval_transform)

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError("训练集与验证集类别不一致，请检查目录结构。")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    model = SimpleRipenessCNN(num_classes=len(train_dataset.class_to_idx))
    criterion = paddle.nn.CrossEntropyLoss()
    optimizer = paddle.optimizer.Adam(
        learning_rate=args.learning_rate,
        parameters=model.parameters(),
    )

    os.makedirs(args.save_dir, exist_ok=True)
    label_path = save_labels(train_dataset.idx_to_class, args.save_dir)
    best_model_path = os.path.join(args.save_dir, "best_model.pdparams")
    history: List[Dict[str, float]] = []

    best_val_acc = 0.0
    print(f"类别映射已保存到: {label_path}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        metric = Accuracy()
        batch_losses = []

        for batch_id, (images, labels) in enumerate(train_loader, start=1):
            labels = paddle.unsqueeze(labels, axis=1)
            logits = model(images)
            loss = criterion(logits, labels)
            probs = paddle.nn.functional.softmax(logits, axis=1)
            metric.update(metric.compute(probs, labels))

            loss.backward()
            optimizer.step()
            optimizer.clear_grad()

            batch_losses.append(float(loss.numpy()))

            if batch_id % 10 == 0 or batch_id == len(train_loader):
                print(
                    f"Epoch [{epoch}/{args.epochs}] "
                    f"Batch [{batch_id}/{len(train_loader)}] "
                    f"Loss: {np.mean(batch_losses):.4f} "
                    f"Acc: {metric.accumulate():.4f}"
                )

        val_loss, val_acc = evaluate(model, val_loader, criterion)
        train_loss = float(np.mean(batch_losses))
        train_acc = float(metric.accumulate())
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
        })
        print(
            f"Epoch [{epoch}/{args.epochs}] 完成 "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.4f}"
        )

        latest_path = os.path.join(args.save_dir, "latest_model.pdparams")
        paddle.save(model.state_dict(), latest_path)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            paddle.save(model.state_dict(), best_model_path)
            print(f"最佳模型已更新: {best_model_path} (Val Acc: {best_val_acc:.4f})")

    csv_path, json_path = save_history(history, args.save_dir)
    print(f"训练记录已保存到: {csv_path}")
    print(f"训练记录已保存到: {json_path}")

    plot_path = save_curve(history, args.save_dir)
    if plot_path:
        print(f"训练曲线已保存到: {plot_path}")
    else:
        print("未生成训练曲线图片: 当前环境未安装 matplotlib。")

    print(f"训练结束，最佳验证准确率: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
