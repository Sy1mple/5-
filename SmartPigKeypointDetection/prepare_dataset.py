import argparse
import json
from pathlib import Path
from typing import List

import yaml


DEFAULT_KEYPOINT_NAMES = [
    "nose",
    "left_ear",
    "right_ear",
    "shoulder",
    "back",
    "tail_root",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_empty_coco(keypoint_names: List[str]) -> dict:
    return {
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "pig",
                "supercategory": "animal",
                "keypoints": keypoint_names,
                "skeleton": [],
            }
        ],
    }


def validate_coco_structure(annotation_path: Path, expected_num_keypoints: int) -> List[str]:
    errors: List[str] = []
    with annotation_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    for field in ("images", "annotations", "categories"):
        if field not in payload:
            errors.append(f"{annotation_path} missing top-level field: {field}")

    categories = payload.get("categories", [])
    if not categories:
        errors.append(f"{annotation_path} has no categories")
        return errors

    category = categories[0]
    keypoints = category.get("keypoints", [])
    if len(keypoints) != expected_num_keypoints:
        errors.append(
            f"{annotation_path} expected {expected_num_keypoints} keypoints, got {len(keypoints)}"
        )

    for ann in payload.get("annotations", []):
        raw_keypoints = ann.get("keypoints", [])
        if len(raw_keypoints) != expected_num_keypoints * 3:
            errors.append(
                f"{annotation_path} annotation id={ann.get('id')} has invalid keypoints length {len(raw_keypoints)}"
            )
        num_keypoints = ann.get("num_keypoints")
        if num_keypoints is not None and num_keypoints > expected_num_keypoints:
            errors.append(
                f"{annotation_path} annotation id={ann.get('id')} has num_keypoints={num_keypoints}, out of range"
            )

    return errors


def write_project_yaml(project_yaml_path: Path, output_dir: Path, keypoint_names: List[str]) -> None:
    payload = {
        "dataset_root": str(output_dir.resolve()),
        "annotation_files": {
            "train": "annotations/keypoint_train.json",
            "val": "annotations/keypoint_val.json",
            "test": "annotations/keypoint_test.json",
        },
        "image_dirs": {
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
        },
        "category": "pig",
        "num_keypoints": len(keypoint_names),
        "keypoint_names": keypoint_names,
        "recommended_model_family": "PP-TinyPose",
        "framework": "PaddlePaddle",
        "toolkit": "PaddleDetection",
    }
    with project_yaml_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, allow_unicode=True, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize a PaddleDetection-style pig keypoint dataset")
    parser.add_argument("--output_dir", type=str, default="data", help="Dataset root directory")
    parser.add_argument("--num-keypoints", type=int, default=len(DEFAULT_KEYPOINT_NAMES), help="Number of keypoints")
    parser.add_argument(
        "--keypoint-names",
        nargs="*",
        default=DEFAULT_KEYPOINT_NAMES,
        help="Optional keypoint names list. Length must match --num-keypoints.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    keypoint_names = list(args.keypoint_names)
    if len(keypoint_names) != args.num_keypoints:
        raise ValueError("The number of keypoint names must match --num-keypoints")

    ensure_dir(output_dir / "annotations")
    ensure_dir(output_dir / "images" / "train")
    ensure_dir(output_dir / "images" / "val")
    ensure_dir(output_dir / "images" / "test")

    for split in ("train", "val", "test"):
        annotation_path = output_dir / "annotations" / f"keypoint_{split}.json"
        if not annotation_path.exists():
            annotation_path.write_text(
                json.dumps(build_empty_coco(keypoint_names), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"created template: {annotation_path}")
        else:
            print(f"kept existing annotation file: {annotation_path}")

    project_yaml_path = Path("configs") / "pig_keypoint_project.yaml"
    ensure_dir(project_yaml_path.parent)
    write_project_yaml(project_yaml_path, output_dir, keypoint_names)
    print(f"project config written to: {project_yaml_path}")

    all_errors: List[str] = []
    for split in ("train", "val", "test"):
        annotation_path = output_dir / "annotations" / f"keypoint_{split}.json"
        all_errors.extend(validate_coco_structure(annotation_path, args.num_keypoints))

    if all_errors:
        print("annotation validation failed:")
        for error in all_errors:
            print(error)
        raise SystemExit(1)

    print("dataset initialization finished")


if __name__ == "__main__":
    main()
