import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PADDLEDET_ROOT = PROJECT_ROOT / "third_party" / "PaddleDetection"
DEFAULT_CONFIG = str(PROJECT_ROOT / "configs" / "pig_ppyoloe_crn_s.yml")

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PaddleDetection training for pig density detection"
    )
    parser.add_argument(
        "--paddledet-root",
        type=str,
        default=str(DEFAULT_PADDLEDET_ROOT),
        help="Path to the PaddleDetection repository",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG,
        help="Config path relative to PaddleDetection root or absolute path",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="data",
        help="Pig density dataset directory",
    )
    parser.add_argument(
        "--pretrain-weights",
        type=str,
        default="",
        help="Optional pretrained weights path or URL",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="gpu",
        choices=["gpu", "cpu"],
        help="Training device",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="CUDA_VISIBLE_DEVICES when using GPU",
    )
    parser.add_argument("--eval", action="store_true", help="Run evaluation during training")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Optional batch size override",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0,
        help="Optional learning rate override",
    )
    args = parser.parse_args()

    paddledet_root = Path(args.paddledet_root)
    if not paddledet_root.exists():
        raise FileNotFoundError(f"PaddleDetection root not found: {paddledet_root}")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = paddledet_root / args.config
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_absolute():
        dataset_dir = Path.cwd() / dataset_dir
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset directory not found: {dataset_dir}")

    command = [sys.executable, "tools/train.py", "-c", str(config_path)]
    if args.eval:
        command.append("--eval")

    overrides = [f"dataset_dir={dataset_dir.as_posix()}"]
    if args.pretrain_weights:
        overrides.append(f"pretrain_weights={args.pretrain_weights}")
    if args.batch_size > 0:
        overrides.append(f"TrainReader.batch_size={args.batch_size}")
    if args.learning_rate > 0:
        overrides.append(f"LearningRate.base_lr={args.learning_rate}")

    if overrides:
        command.append("-o")
        command.extend(overrides)

    env = os.environ.copy()
    project_root = str(Path(__file__).resolve().parent)
    env["PYTHONPATH"] = project_root + os.pathsep + env.get("PYTHONPATH", "")
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUDA_VISIBLE_DEVICES"] = args.gpus

    print("running command:")
    print(" ".join(command))
    subprocess.run(command, cwd=str(paddledet_root), env=env, check=True)


if __name__ == "__main__":
    main()
