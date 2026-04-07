import argparse
import json
from pathlib import Path
from typing import List, Tuple

import paddle
import paddle.nn.functional as F
import yaml
from PIL import Image
from paddle.io import DataLoader, Dataset
from paddle.vision import transforms


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "agricultural_pest_disease_classification.yml"


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_labels(data_dir: Path) -> List[str]:
    labels_path = data_dir / "labels.txt"
    if not labels_path.exists():
        raise FileNotFoundError(f"labels file not found: {labels_path}")
    return [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ImageFolderDataset(Dataset):
    def __init__(self, root_dir: Path, labels: List[str], transform):
        self.root_dir = root_dir
        self.labels = labels
        self.class_to_idx = {name: idx for idx, name in enumerate(labels)}
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        self._scan()

    def _scan(self) -> None:
        for label in self.labels:
            class_dir = self.root_dir / label
            if not class_dir.exists():
                continue
            for image_path in sorted(class_dir.rglob("*")):
                if image_path.is_file() and image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    self.samples.append((str(image_path), self.class_to_idx[label]))
        if not self.samples:
            raise ValueError(f"No images found under {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        return image, paddle.to_tensor(label, dtype="int64")


def build_model(model_name: str, num_classes: int):
    model_name = model_name.lower()
    if model_name == "mobilenet_v3_small":
        return paddle.vision.models.mobilenet_v3_small(num_classes=num_classes)
    if model_name == "mobilenet_v3_large":
        return paddle.vision.models.mobilenet_v3_large(num_classes=num_classes)
    if model_name == "resnet18":
        return paddle.vision.models.resnet18(num_classes=num_classes)
    if model_name == "resnet50":
        return paddle.vision.models.resnet50(num_classes=num_classes)
    raise ValueError(f"Unsupported model_name: {model_name}")


def evaluate(model, data_loader) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with paddle.no_grad():
        for images, labels in data_loader:
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            predictions = paddle.argmax(logits, axis=1)
            total_loss += float(loss.numpy()) * labels.shape[0]
            total_correct += int((predictions == labels).astype("int32").sum().numpy())
            total_samples += labels.shape[0]
    return total_loss / total_samples, total_correct / total_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PaddlePaddle classifier for agricultural pest disease identification")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Training config path")
    parser.add_argument("--data-dir", type=str, default="data", help="Prepared dataset directory")
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"], help="Training device")
    parser.add_argument("--epochs", type=int, default=0, help="Optional epoch override")
    parser.add_argument("--batch-size", type=int, default=0, help="Optional batch size override")
    parser.add_argument("--learning-rate", type=float, default=0.0, help="Optional learning rate override")
    parser.add_argument("--num-workers", type=int, default=-1, help="Optional num_workers override")
    parser.add_argument("--save-dir", type=str, default="runs/classification", help="Output directory")
    args = parser.parse_args()

    config = load_yaml(Path(args.config))
    data_dir = Path(args.data_dir).resolve()
    labels = load_labels(data_dir)

    image_size = int(config.get("image_size", 224))
    batch_size = args.batch_size if args.batch_size > 0 else int(config.get("batch_size", 16))
    epochs = args.epochs if args.epochs > 0 else int(config.get("epochs", 20))
    learning_rate = args.learning_rate if args.learning_rate > 0 else float(config.get("learning_rate", 0.001))
    num_workers = args.num_workers if args.num_workers >= 0 else int(config.get("num_workers", 0))
    model_name = str(config.get("model_name", "mobilenet_v3_small"))
    save_dir = Path(args.save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    paddle.set_device(args.device)

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.get("mean", [0.485, 0.456, 0.406]), std=config.get("std", [0.229, 0.224, 0.225])),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.get("mean", [0.485, 0.456, 0.406]), std=config.get("std", [0.229, 0.224, 0.225])),
    ])

    train_dataset = ImageFolderDataset(data_dir / "train", labels, train_transform)
    val_dataset = ImageFolderDataset(data_dir / "val", labels, eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_model(model_name, num_classes=len(labels))
    optimizer = paddle.optimizer.Adam(learning_rate=learning_rate, parameters=model.parameters())

    best_val_acc = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_samples = 0

        for images, labels_tensor in train_loader:
            logits = model(images)
            loss = F.cross_entropy(logits, labels_tensor)
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()

            predictions = paddle.argmax(logits, axis=1)
            train_loss_sum += float(loss.numpy()) * labels_tensor.shape[0]
            train_correct += int((predictions == labels_tensor).astype("int32").sum().numpy())
            train_samples += labels_tensor.shape[0]

        train_loss = train_loss_sum / train_samples
        train_acc = train_correct / train_samples
        val_loss, val_acc = evaluate(model, val_loader)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(record)
        print(
            f"epoch={epoch} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        paddle.save(model.state_dict(), str(save_dir / "last_model.pdparams"))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            paddle.save(model.state_dict(), str(save_dir / "best_model.pdparams"))

    (save_dir / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    (save_dir / "train_config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (save_dir / "metrics.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"training finished, best_val_acc={best_val_acc:.4f}")
    print(f"artifacts saved to: {save_dir}")


if __name__ == "__main__":
    main()

