import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PADDLEDET_ROOT = PROJECT_ROOT / "third_party" / "PaddleDetection"
DEFAULT_CONFIG = str(PROJECT_ROOT / "configs" / "paddle" / "tinypose_bamapig2d_256x192.yml")
DEFAULT_WEIGHTS = str(PROJECT_ROOT / "runs" / "paddle" / "bamapig_tinypose_256x192" / "model_final.pdparams")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PaddleDetection keypoint inference for pig keypoint detection")
    parser.add_argument("--paddledet-root", type=str, default=str(DEFAULT_PADDLEDET_ROOT), help="Path to the PaddleDetection repository")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Config path relative to PaddleDetection root or absolute path")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS, help="Model weights path")
    parser.add_argument("--image", type=str, default="", help="Single image path")
    parser.add_argument("--image-dir", type=str, default="", help="Image directory path")
    parser.add_argument("--output-dir", type=str, default="output/infer_pig_keypoints", help="Output directory")
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"], help="Inference device hint")
    args = parser.parse_args()

    if bool(args.image) == bool(args.image_dir):
        raise ValueError("Provide exactly one of --image or --image-dir")

    paddledet_root = Path(args.paddledet_root)
    if not paddledet_root.exists():
        raise FileNotFoundError(f"PaddleDetection root not found: {paddledet_root}")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = paddledet_root / args.config
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")

    weights_path = Path(args.weights)
    if not weights_path.exists() and not str(args.weights).startswith("http"):
        raise FileNotFoundError(f"weights not found: {weights_path}")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    command = [
        sys.executable,
        "tools/infer.py",
        "-c",
        str(config_path),
        "-o",
        f"weights={args.weights}",
    ]

    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            raise FileNotFoundError(f"image not found: {image_path}")
        command.extend(["--infer_img", str(image_path)])
    else:
        image_dir = Path(args.image_dir)
        if not image_dir.exists():
            raise FileNotFoundError(f"image directory not found: {image_dir}")
        command.extend(["--infer_dir", str(image_dir)])

    command.extend(["--output_dir", args.output_dir])
    if args.device == "cpu":
        command.extend(["--device", "cpu"])

    print("running command:")
    print(" ".join(command))
    subprocess.run(command, cwd=str(paddledet_root), env=env, check=True)


if __name__ == "__main__":
    main()
