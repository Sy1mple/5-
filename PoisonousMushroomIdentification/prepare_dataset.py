import argparse
import random
import shutil
from pathlib import Path
from typing import Dict, List

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def list_images(path: Path) -> List[Path]:
    return sorted(
        file for file in path.rglob("*")
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )


def copy_images(files: List[Path], target_dir: Path) -> None:
    ensure_dir(target_dir)
    for file in files:
        shutil.copy2(file, target_dir / file.name)


def detect_dataset_mode(source_dir: Path) -> str:
    split_dirs = [source_dir / split for split in ("train", "val", "test")]
    if all(path.exists() and path.is_dir() for path in split_dirs):
        return "split"
    return "flat"


def collect_flat_classes(source_dir: Path) -> Dict[str, List[Path]]:
    classes: Dict[str, List[Path]] = {}
    for class_dir in sorted(path for path in source_dir.iterdir() if path.is_dir()):
        images = list_images(class_dir)
        if images:
            classes[class_dir.name] = images
    if not classes:
        raise ValueError(f"No class folders with images found under {source_dir}")
    return classes


def split_files(
    files: List[Path],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[Path]]:
    if len(files) < 3:
        raise ValueError("Each class needs at least 3 images to split into train/val/test")

    shuffled = files[:]
    random.Random(seed).shuffle(shuffled)

    train_end = max(1, int(len(shuffled) * train_ratio))
    val_end = train_end + max(1, int(len(shuffled) * val_ratio))

    if val_end >= len(shuffled):
        val_end = len(shuffled) - 1
    if train_end >= val_end:
        train_end = max(1, val_end - 1)

    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def prepare_from_flat(
    source_dir: Path,
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> List[str]:
    classes = collect_flat_classes(source_dir)
    class_names = sorted(classes)
    for class_name in class_names:
        split_result = split_files(classes[class_name], train_ratio, val_ratio, seed)
        for split, files in split_result.items():
            copy_images(files, output_dir / split / class_name)
    return class_names


def collect_split_classes(source_dir: Path) -> List[str]:
    class_names = set()
    for split in ("train", "val", "test"):
        split_dir = source_dir / split
        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            if list_images(class_dir):
                class_names.add(class_dir.name)
    if not class_names:
        raise ValueError(f"No split class folders with images found under {source_dir}")
    return sorted(class_names)


def prepare_from_split(source_dir: Path, output_dir: Path) -> List[str]:
    class_names = collect_split_classes(source_dir)
    for split in ("train", "val", "test"):
        for class_name in class_names:
            src_class_dir = source_dir / split / class_name
            dst_class_dir = output_dir / split / class_name
            ensure_dir(dst_class_dir)
            if src_class_dir.exists():
                copy_images(list_images(src_class_dir), dst_class_dir)
    return class_names


def write_labels_file(output_dir: Path, class_names: List[str]) -> Path:
    labels_path = output_dir / "labels.txt"
    labels_path.write_text("\n".join(class_names) + "\n", encoding="utf-8")
    return labels_path


def write_dataset_yaml(output_dir: Path, class_names: List[str]) -> Path:
    dataset_yaml = output_dir / "dataset.yaml"
    payload = {
        "path": str(output_dir.resolve()),
        "train": "train",
        "val": "val",
        "test": "test",
        "labels_file": "labels.txt",
        "task_type": "classification",
        "names": {index: name for index, name in enumerate(class_names)},
    }
    with dataset_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, allow_unicode=True, sort_keys=False)
    return dataset_yaml


def write_project_yaml(output_dir: Path, class_names: List[str]) -> Path:
    project_yaml = PROJECT_ROOT / "configs" / "poisonous_mushroom_project.yaml"
    ensure_dir(project_yaml.parent)
    payload = {
        "dataset_root": str(output_dir.resolve()),
        "train_dir": "train",
        "val_dir": "val",
        "test_dir": "test",
        "labels_file": "labels.txt",
        "task_type": "classification",
        "framework": "PaddlePaddle",
        "recommended_model_family": "MobileNetV3",
        "class_names": class_names,
    }
    with project_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, allow_unicode=True, sort_keys=False)
    return project_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare an image classification dataset for poisonous mushroom identification"
    )
    parser.add_argument(
        "--source_dir",
        type=str,
        required=True,
        help="Source dataset directory with class folders or train/val/test/class folders",
    )
    parser.add_argument("--output_dir", type=str, default="data", help="Prepared dataset directory")
    parser.add_argument("--train_ratio", type=float, default=0.7, help="Train split ratio for flat dataset")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation split ratio for flat dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for flat dataset split")
    parser.add_argument("--clear_output", action="store_true", help="Clear output dataset directory before writing")
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be > 0 and their sum must be < 1")

    source_dir = Path(args.source_dir).resolve()
    if not source_dir.exists():
        raise FileNotFoundError(f"source directory not found: {source_dir}")

    output_dir = Path(args.output_dir).resolve()
    if args.clear_output:
        clear_dir(output_dir)
    ensure_dir(output_dir)

    mode = detect_dataset_mode(source_dir)
    if mode == "split":
        class_names = prepare_from_split(source_dir, output_dir)
    else:
        class_names = prepare_from_flat(
            source_dir,
            output_dir,
            args.train_ratio,
            args.val_ratio,
            args.seed,
        )

    labels_path = write_labels_file(output_dir, class_names)
    dataset_yaml = write_dataset_yaml(output_dir, class_names)
    project_yaml = write_project_yaml(output_dir, class_names)

    print(f"source dataset: {source_dir}")
    print(f"prepared dataset: {output_dir}")
    print(f"dataset mode: {mode}")
    print(f"class count: {len(class_names)}")
    print(f"labels file: {labels_path}")
    print(f"dataset yaml: {dataset_yaml}")
    print(f"project config: {project_yaml}")
    print("dataset preparation finished")


if __name__ == "__main__":
    main()
