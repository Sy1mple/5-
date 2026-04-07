import argparse
from pathlib import Path
from typing import List

import paddle
import paddle.nn.functional as F
import yaml
from PIL import Image
from paddle.vision import transforms


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "agricultural_pest_disease_classification.yml"


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_labels(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def predict_single(model, transform, image_path: Path, labels: List[str], topk: int) -> None:
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    logits = model(tensor)
    probs = F.softmax(logits, axis=1)[0]
    values, indices = paddle.topk(probs, k=min(topk, len(labels)))

    print(f"source: {image_path}")
    for score, index in zip(values.numpy().tolist(), indices.numpy().tolist()):
        print(f"{labels[index]}: {score:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PaddlePaddle classifier inference for agricultural pest disease identification")
    parser.add_argument("--weights", type=str, required=True, help="Model weights path")
    parser.add_argument("--image", type=str, default="", help="Single image path")
    parser.add_argument("--image-dir", type=str, default="", help="Image directory path")
    parser.add_argument("--labels", type=str, default="runs/classification/labels.txt", help="Labels file path")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Training config path")
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"], help="Inference device")
    parser.add_argument("--topk", type=int, default=3, help="Top-k results")
    args = parser.parse_args()

    if bool(args.image) == bool(args.image_dir):
        raise ValueError("Provide exactly one of --image or --image-dir")

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"weights not found: {weights_path}")

    labels_path = Path(args.labels)
    if not labels_path.exists():
        raise FileNotFoundError(f"labels file not found: {labels_path}")

    config = load_yaml(Path(args.config))
    labels = load_labels(labels_path)
    image_size = int(config.get("image_size", 224))

    paddle.set_device(args.device)
    model = build_model(str(config.get("model_name", "mobilenet_v3_small")), num_classes=len(labels))
    state_dict = paddle.load(str(weights_path))
    model.set_state_dict(state_dict)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.get("mean", [0.485, 0.456, 0.406]), std=config.get("std", [0.229, 0.224, 0.225])),
    ])

    if args.image:
        predict_single(model, transform, Path(args.image), labels, args.topk)
    else:
        image_dir = Path(args.image_dir)
        if not image_dir.exists():
            raise FileNotFoundError(f"image directory not found: {image_dir}")
        for image_path in sorted(image_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                predict_single(model, transform, image_path, labels, args.topk)


if __name__ == "__main__":
    main()

