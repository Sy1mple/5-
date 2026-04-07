import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from prepare_dataset import ensure_dir, iter_label_files, validate_label_file, write_dataset_yaml


DEFAULT_TRAIN_ANNOTATION = "train_pig_cocostyle.json"
DEFAULT_VAL_ANNOTATION = "eval_pig_cocostyle.json"


def clamp_unit(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def load_coco_annotations(annotation_path: Path) -> Dict:
    with annotation_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_image_lookup(images_root: Path) -> Dict[str, Path]:
    lookup: Dict[str, Path] = {}
    for path in images_root.rglob("*"):
        if path.is_file():
            lookup[path.name] = path
            lookup[path.as_posix().removeprefix(images_root.as_posix()).lstrip("/")] = path
    return lookup


def resolve_source_image(file_name: str, images_root: Path, image_lookup: Dict[str, Path]) -> Path:
    direct_path = images_root / file_name
    if direct_path.exists():
        return direct_path

    normalized_name = file_name.replace("\\", "/")
    if normalized_name in image_lookup:
        return image_lookup[normalized_name]

    file_basename = Path(normalized_name).name
    if file_basename in image_lookup:
        return image_lookup[file_basename]

    raise FileNotFoundError(f"image referenced by annotation not found: {file_name}")


def normalize_bbox(bbox: List[float], width: int, height: int) -> List[float]:
    x_min, y_min, box_width, box_height = bbox
    x_center = (x_min + box_width / 2.0) / width
    y_center = (y_min + box_height / 2.0) / height
    return [
        clamp_unit(x_center),
        clamp_unit(y_center),
        clamp_unit(box_width / width),
        clamp_unit(box_height / height),
    ]


def normalize_keypoints(keypoints: List[float], width: int, height: int) -> List[float]:
    normalized: List[float] = []
    for index in range(0, len(keypoints), 3):
        x, y, visibility = keypoints[index : index + 3]
        if visibility <= 0:
            normalized.extend([0.0, 0.0, 0.0])
            continue
        normalized.extend([clamp_unit(x / width), clamp_unit(y / height), float(visibility)])
    return normalized


def format_label_line(annotation: Dict, width: int, height: int) -> str:
    values = [0.0]
    values.extend(normalize_bbox(annotation["bbox"], width, height))
    values.extend(normalize_keypoints(annotation["keypoints"], width, height))
    return " ".join(
        str(int(value)) if float(value).is_integer() else f"{value:.6f}"
        for value in values
    )


def infer_keypoint_names(dataset: Dict, num_keypoints: int) -> List[str]:
    categories = dataset.get("categories", [])
    if categories:
        candidate_names = categories[0].get("keypoints")
        if isinstance(candidate_names, list) and len(candidate_names) == num_keypoints:
            return [str(name) for name in candidate_names]
    return [f"bamapig2d_kpt_{index:02d}" for index in range(num_keypoints)]


def convert_split(
    split_name: str,
    annotation_path: Path,
    images_root: Path,
    output_dir: Path,
    image_lookup: Dict[str, Path],
) -> int:
    dataset = load_coco_annotations(annotation_path)
    images = {image["id"]: image for image in dataset["images"]}
    annotations_by_image: Dict[int, List[Dict]] = defaultdict(list)
    for annotation in dataset["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    image_output_dir = output_dir / "images" / split_name
    label_output_dir = output_dir / "labels" / split_name
    ensure_dir(image_output_dir)
    ensure_dir(label_output_dir)

    written_images = 0
    for image_id, image_info in images.items():
        source_image = resolve_source_image(str(image_info["file_name"]), images_root, image_lookup)
        target_image = image_output_dir / Path(str(image_info["file_name"])).name
        shutil.copy2(source_image, target_image)

        label_lines = [
            format_label_line(annotation, int(image_info["width"]), int(image_info["height"]))
            for annotation in annotations_by_image.get(int(image_id), [])
        ]
        target_label = label_output_dir / f"{target_image.stem}.txt"
        target_label.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        written_images += 1

    return written_images


def validate_output(output_dir: Path, num_keypoints: int) -> None:
    labels_root = output_dir / "labels"
    all_errors: List[str] = []
    label_files = list(iter_label_files(labels_root))
    for label_path in label_files:
        all_errors.extend(validate_label_file(label_path, num_keypoints))

    if all_errors:
        print("label validation failed:")
        for error in all_errors:
            print(error)
        raise SystemExit(1)

    print(f"validated {len(label_files)} label files successfully")


def main() -> None:
    parser = argparse.ArgumentParser(description="Import BamaPig2D COCO annotations into YOLO Pose format")
    parser.add_argument("--source-dir", type=str, required=True, help="Unzipped BamaPig2D root directory")
    parser.add_argument("--output-dir", type=str, default="data", help="YOLO Pose dataset output directory")
    parser.add_argument("--train-annotation", type=str, default=DEFAULT_TRAIN_ANNOTATION, help="Training annotation file name")
    parser.add_argument("--val-annotation", type=str, default=DEFAULT_VAL_ANNOTATION, help="Validation annotation file name")
    parser.add_argument(
        "--keypoint-names",
        nargs="*",
        default=None,
        help="Optional override for keypoint names. Defaults to category keypoints in the COCO JSON.",
    )
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    images_root = source_dir / "images"
    annotations_root = source_dir / "annotations"
    train_annotation_path = annotations_root / args.train_annotation
    val_annotation_path = annotations_root / args.val_annotation
    output_dir = Path(args.output_dir)

    if not images_root.exists():
        raise FileNotFoundError(f"images directory not found: {images_root}")
    if not train_annotation_path.exists():
        raise FileNotFoundError(f"training annotation not found: {train_annotation_path}")
    if not val_annotation_path.exists():
        raise FileNotFoundError(f"validation annotation not found: {val_annotation_path}")

    train_dataset = load_coco_annotations(train_annotation_path)
    sample_annotation = next(iter(train_dataset["annotations"]), None)
    if sample_annotation is None:
        raise ValueError("training annotation file contains no instances")

    num_keypoints = len(sample_annotation["keypoints"]) // 3
    keypoint_names = list(args.keypoint_names) if args.keypoint_names else infer_keypoint_names(train_dataset, num_keypoints)
    if len(keypoint_names) != num_keypoints:
        raise ValueError(f"expected {num_keypoints} keypoint names, got {len(keypoint_names)}")

    for relative_dir in (
        "images/train",
        "images/val",
        "images/test",
        "labels/train",
        "labels/val",
        "labels/test",
    ):
        ensure_dir(output_dir / relative_dir)

    image_lookup = build_image_lookup(images_root)
    train_count = convert_split("train", train_annotation_path, images_root, output_dir, image_lookup)
    val_count = convert_split("val", val_annotation_path, images_root, output_dir, image_lookup)
    yaml_path = write_dataset_yaml(output_dir, keypoint_names)

    print(f"dataset yaml written to: {yaml_path}")
    print(f"train images imported: {train_count}")
    print(f"val images imported: {val_count}")
    print("test split left empty because BamaPig2D provides train/eval only")

    validate_output(output_dir, num_keypoints)


if __name__ == "__main__":
    main()
