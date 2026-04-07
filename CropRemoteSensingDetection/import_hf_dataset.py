import argparse
import json
import shutil
from pathlib import Path

import yaml
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = "timm/eurosat-rgb"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def write_labels_file(output_dir: Path, class_names: list[str]) -> None:
    (output_dir / "labels.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")


def write_dataset_yaml(output_dir: Path, class_names: list[str]) -> None:
    payload = {
        "path": str(output_dir.resolve()),
        "train": "train",
        "val": "val",
        "test": "test",
        "labels_file": "labels.txt",
        "task_type": "classification",
        "names": {index: name for index, name in enumerate(class_names)},
    }
    with (output_dir / "dataset.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, allow_unicode=True, sort_keys=False)


def write_project_yaml(output_dir: Path, class_names: list[str], dataset_name: str) -> None:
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
        "source_dataset": dataset_name,
    }
    with (PROJECT_ROOT / "configs" / "crop_remote_sensing_project.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, allow_unicode=True, sort_keys=False)


def normalize_split_name(split_name: str) -> str:
    if split_name == "validation":
        return "val"
    return split_name


def read_class_names(dataset) -> list[str]:
    features = dataset["train"].features
    if "label" in features and getattr(features["label"], "names", None):
        return list(features["label"].names)
    raise ValueError("Dataset label names not found")


def export_dataset(dataset_name: str, output_dir: Path) -> None:
    dataset = load_dataset(dataset_name)
    class_names = read_class_names(dataset)

    for split_name in ("train", "validation", "test"):
        normalized = normalize_split_name(split_name)
        clear_dir(output_dir / normalized)
        for index, item in enumerate(dataset[split_name]):
            class_name = class_names[int(item["label"])]
            class_dir = output_dir / normalized / class_name
            ensure_dir(class_dir)
            image = item["image"]
            target = class_dir / f"{index:05d}.png"
            image.save(target)

    write_labels_file(output_dir, class_names)
    write_dataset_yaml(output_dir, class_names)
    write_project_yaml(output_dir, class_names, dataset_name)
    (output_dir / "source_dataset.json").write_text(
        json.dumps(
            {
                "dataset_name": dataset_name,
                "class_count": len(class_names),
                "split_sizes": {
                    "train": len(dataset["train"]),
                    "val": len(dataset["validation"]),
                    "test": len(dataset["test"]),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and export a remote sensing image classification dataset")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET, help="Hugging Face dataset name")
    parser.add_argument("--output-dir", type=str, default="data", help="Local output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)
    export_dataset(args.dataset, output_dir)
    print(f"dataset imported to: {output_dir}")
