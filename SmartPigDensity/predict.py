import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PADDLEDET_ROOT = PROJECT_ROOT / "third_party" / "PaddleDetection"
DEFAULT_CONFIG = str(PROJECT_ROOT / "configs" / "pig_ppyoloe_crn_s.yml")

def classify_density(box_coverage_ratio: float) -> str:
    if box_coverage_ratio < 0.08:
        return "low"
    if box_coverage_ratio < 0.18:
        return "medium"
    return "high"


def compute_density_metrics(predictions: List[dict], image_size: tuple[int, int]) -> Dict[str, float]:
    image_width, image_height = image_size
    image_area = float(image_width * image_height)
    box_areas: List[float] = []

    for item in predictions:
        bbox = item.get("bbox", [])
        if len(bbox) != 4:
            continue
        _, _, width, height = bbox
        width = max(0.0, float(width))
        height = max(0.0, float(height))
        box_areas.append(width * height)

    pig_count = len(box_areas)
    coverage_ratio = float(sum(box_areas) / image_area) if image_area else 0.0
    count_density_per_megapixel = float(pig_count / image_area * 1_000_000.0) if image_area else 0.0
    return {
        "pig_count": pig_count,
        "count_density_per_megapixel": count_density_per_megapixel,
        "box_coverage_ratio": coverage_ratio,
    }


def load_predictions(json_path: Path, image_path: Path) -> List[dict]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    image_name = image_path.name
    image_stem = image_path.stem
    matched = []
    for item in payload:
        item_image = str(item.get("image_name", ""))
        if item_image == image_name or Path(item_image).name == image_name:
            matched.append(item)
            continue
        if str(item.get("image_id", "")) == image_stem:
            matched.append(item)
    return matched


def summarize_results(output_dir: Path, image_path: Path) -> None:
    bbox_json = output_dir / "bbox.json"
    if not bbox_json.exists():
        print("warning: bbox.json not found, visualized result may still have been saved by PaddleDetection")
        return

    predictions = load_predictions(bbox_json, image_path)
    with Image.open(image_path) as image:
        metrics = compute_density_metrics(predictions, image.size)
    density_level = classify_density(metrics["box_coverage_ratio"])

    print(f"source: {image_path}")
    print(f"pig_count: {metrics['pig_count']}")
    print(f"count_density_per_megapixel: {metrics['count_density_per_megapixel']:.4f}")
    print(f"box_coverage_ratio: {metrics['box_coverage_ratio']:.4f}")
    print(f"density_level: {density_level}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PaddleDetection inference for pig density detection"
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
    parser.add_argument("--weights", type=str, required=True, help="Model weights path")
    parser.add_argument("--image", type=str, default="", help="Single image path")
    parser.add_argument("--image-dir", type=str, default="", help="Image directory path")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/infer_pig_density",
        help="Output directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="gpu",
        choices=["gpu", "cpu"],
        help="Inference device hint",
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Ask PaddleDetection to save bbox results for density statistics",
    )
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

    output_dir = Path(args.output_dir)
    env = os.environ.copy()
    project_root = str(Path(__file__).resolve().parent)
    env["PYTHONPATH"] = project_root + os.pathsep + env.get("PYTHONPATH", "")
    command = [
        sys.executable,
        "tools/infer.py",
        "-c",
        str(config_path),
        "-o",
        f"weights={args.weights}",
    ]

    image_path: Path | None = None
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

    command.extend(["--output_dir", str(output_dir)])
    if args.device == "cpu":
        command.extend(["--device", "cpu"])
    if args.save_results:
        command.append("--save_results")

    print("running command:")
    print(" ".join(command))
    subprocess.run(command, cwd=str(paddledet_root), env=env, check=True)

    if args.image and args.save_results and image_path is not None:
        summarize_results(output_dir, image_path)


if __name__ == "__main__":
    main()
