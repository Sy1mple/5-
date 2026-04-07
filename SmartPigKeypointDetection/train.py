import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = str(PROJECT_ROOT / "configs" / "paddle" / "tinypose_bamapig2d_256x192.yml")
DEFAULT_PRETRAIN = "https://bj.bcebos.com/v1/paddledet/models/keypoint/tinypose_256x192.pdparams"
PADDLE_DET_ROOT = PROJECT_ROOT / "third_party" / "PaddleDetection"


def build_command(args: argparse.Namespace) -> list[str]:
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"paddle config not found: {config_path}")
    if not PADDLE_DET_ROOT.exists():
        raise FileNotFoundError(f"PaddleDetection not found: {PADDLE_DET_ROOT}")

    paddle_train = PADDLE_DET_ROOT / "tools" / "train.py"
    if not paddle_train.exists():
        raise FileNotFoundError(f"PaddleDetection train entry not found: {paddle_train}")

    device = args.device.lower()
    if device not in {"gpu", "cpu"}:
        raise ValueError("device must be 'gpu' or 'cpu' for Paddle training")

    opt = [
        f"use_gpu={'True' if device == 'gpu' else 'False'}",
        f"epoch={args.epochs}",
        f"save_dir={args.project}",
        f"worker_num={args.workers}",
        f"TrainReader.batch_size={args.batch}",
        f"EvalReader.batch_size={args.eval_batch}",
        f"weights={args.project}/{args.name}/model_final",
        f"pretrain_weights={args.pretrain}",
    ]

    command = [
        sys.executable,
        str(paddle_train),
        "-c",
        str(config_path),
        "-o",
    ]
    command.extend(opt)

    if args.eval:
        command.append("--eval")
    if args.resume:
        command.extend(["-r", args.resume])
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a pig keypoint detection model with PaddleDetection")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="PaddleDetection config path")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size")
    parser.add_argument("--eval-batch", type=int, default=16, help="Evaluation batch size")
    parser.add_argument("--device", type=str, default="gpu", help="Training device: gpu or cpu")
    parser.add_argument("--project", type=str, default="runs/paddle", help="Training output directory")
    parser.add_argument("--name", type=str, default="bamapig_tinypose_256x192", help="Experiment name")
    parser.add_argument("--workers", type=int, default=2, help="Dataloader workers")
    parser.add_argument("--pretrain", type=str, default=DEFAULT_PRETRAIN, help="Pretrained Paddle weights")
    parser.add_argument("--resume", type=str, default=None, help="Resume checkpoint path")
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run evaluation during training. For custom 23-keypoint pigs, only enable after adapting COCO OKS sigmas.",
    )
    args = parser.parse_args()

    command = build_command(args)
    print("running:", " ".join(command))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=False)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
