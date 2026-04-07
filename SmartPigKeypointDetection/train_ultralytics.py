import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a pig keypoint detection model with Ultralytics YOLO Pose")
    parser.add_argument("--data", type=str, default="data/dataset.yaml", help="YOLO pose dataset yaml")
    parser.add_argument("--model", type=str, default="yolov8n-pose.pt", help="Pretrained pose model")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=960, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="cpu", help="Device, such as cpu or 0")
    parser.add_argument("--project", type=str, default="runs", help="Training output directory")
    parser.add_argument("--name", type=str, default="pig_keypoints", help="Experiment name")
    parser.add_argument("--workers", type=int, default=2, help="Dataloader workers")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"dataset yaml not found: {data_path}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        task="pose",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
