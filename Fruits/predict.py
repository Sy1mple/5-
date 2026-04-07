import argparse
import json

import paddle
from PIL import Image
from paddle.vision import transforms

from model import SimpleRipenessCNN


def load_labels(label_path: str):
    with open(label_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items()}


def build_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.Transpose(),
        transforms.Normalize(mean=[127.5, 127.5, 127.5], std=[127.5, 127.5, 127.5]),
    ])


def main():
    parser = argparse.ArgumentParser(description="单张图片果蔬成熟识别")
    parser.add_argument("--image_path", type=str, required=True, help="待预测图片路径")
    parser.add_argument("--model_path", type=str, default="checkpoints/best_model.pdparams", help="模型参数路径")
    parser.add_argument("--label_path", type=str, default="checkpoints/labels.json", help="标签映射路径")
    parser.add_argument("--image_size", type=int, default=128, help="输入图片尺寸")
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"], help="推理设备")
    args = parser.parse_args()

    paddle.set_device(args.device if args.device == "cpu" or paddle.is_compiled_with_cuda() else "cpu")

    idx_to_class = load_labels(args.label_path)
    model = SimpleRipenessCNN(num_classes=len(idx_to_class))
    state_dict = paddle.load(args.model_path)
    model.set_state_dict(state_dict)
    model.eval()

    transform = build_transform(args.image_size)
    image = Image.open(args.image_path).convert("RGB")
    image = transform(image)
    image = paddle.to_tensor(image).unsqueeze(0)

    with paddle.no_grad():
        logits = model(image)
        probs = paddle.nn.functional.softmax(logits, axis=1).numpy()[0]

    pred_idx = int(probs.argmax())
    pred_label = idx_to_class[pred_idx]
    confidence = float(probs[pred_idx])

    print(f"预测类别: {pred_label}")
    print(f"置信度: {confidence:.4f}")
    print("各类别概率:")
    for idx, label in idx_to_class.items():
        print(f"  {label}: {float(probs[idx]):.4f}")


if __name__ == "__main__":
    main()
