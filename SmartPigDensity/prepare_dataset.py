import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict

import yaml
from huggingface_hub import hf_hub_download


REPO_ID = "jonaden/pig-detection-and-tracking"
REPO_TYPE = "dataset"
DATA_FILES = [
    "detection/PigDetect.zip",
    "detection/coco_annotations/train.json",
    "detection/coco_annotations/val.json",
    "detection/coco_annotations/test.json",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def download_required_files(cache_dir: Path) -> Dict[str, Path]:
    ensure_dir(cache_dir)
    downloaded: Dict[str, Path] = {}
    for relative_path in DATA_FILES:
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            filename=relative_path,
            local_dir=str(cache_dir),
        )
        downloaded[relative_path] = Path(local_path)
        print(f"downloaded: {relative_path} -> {local_path}")
    return downloaded


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    clear_dir(target_dir)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(target_dir)
    print(f"extracted: {zip_path} -> {target_dir}")


def normalize_coco_annotations(src_path: Path, dst_path: Path) -> None:
    payload = json.loads(src_path.read_text(encoding="utf-8"))

    categories = payload.get("categories", [])
    if not categories:
        categories = [{"id": 1, "name": "pig"}]
    else:
        for category in categories:
            category["id"] = 1
            category["name"] = "pig"
    payload["categories"] = categories

    for annotation in payload.get("annotations", []):
        annotation["category_id"] = 1

    dst_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def write_project_yaml(output_dir: Path) -> Path:
    project_yaml = Path("configs") / "pig_density_project.yaml"
    ensure_dir(project_yaml.parent)
    payload = {
        "dataset_root": str(output_dir.resolve()),
        "annotation_files": {
            "train": "annotations/train.json",
            "val": "annotations/val.json",
            "test": "annotations/test.json",
        },
        "image_dirs": {
            "train": "images/dev/images",
            "val": "images/dev/images",
            "test": "images/test/images",
        },
        "category": "pig",
        "framework": "PaddlePaddle",
        "toolkit": "PaddleDetection",
        "recommended_model_family": "PP-YOLOE",
    }
    with project_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, allow_unicode=True, sort_keys=False)
    return project_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and prepare the pig density dataset for PaddleDetection"
    )
    parser.add_argument("--output_dir", type=str, default="data", help="Dataset output directory")
    parser.add_argument("--cache_dir", type=str, default="data/cache", help="Download cache directory")
    parser.add_argument("--force_download", action="store_true", help="Force re-download")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    raw_dir = output_dir / "raw"
    images_dir = output_dir / "images"
    annotations_dir = output_dir / "annotations"

    ensure_dir(output_dir)
    ensure_dir(raw_dir)
    ensure_dir(images_dir)
    ensure_dir(annotations_dir)

    if args.force_download and cache_dir.exists():
        shutil.rmtree(cache_dir)
    ensure_dir(cache_dir)

    downloaded = download_required_files(cache_dir)
    extract_zip(downloaded["detection/PigDetect.zip"], images_dir)

    for split in ("train", "val", "test"):
        src = downloaded[f"detection/coco_annotations/{split}.json"]
        dst = annotations_dir / f"{split}.json"
        normalize_coco_annotations(src, dst)
        print(f"normalized annotation: {src} -> {dst}")

    project_yaml = write_project_yaml(output_dir)
    print(f"project config: {project_yaml}")
    print("dataset preparation finished")


if __name__ == "__main__":
    main()
