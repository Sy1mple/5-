import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List

import yaml
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def split_indices(count: int, train_ratio: float, val_ratio: float, seed: int) -> Dict[str, List[int]]:
    indices = list(range(count))
    random.Random(seed).shuffle(indices)

    train_end = max(1, int(count * train_ratio))
    val_end = train_end + max(1, int(count * val_ratio))

    if val_end >= count:
        val_end = count - 1
    if train_end >= val_end:
        train_end = max(1, val_end - 1)

    return {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:],
    }


def write_labels_file(output_dir: Path, class_names: List[str]) -> None:
    (output_dir / "labels.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")


def write_dataset_yaml(output_dir: Path, class_names: List[str]) -> None:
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


def write_project_yaml(output_dir: Path, class_names: List[str]) -> None:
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
        "source_dataset": "Racso777/Mushroom_Dataset",
    }
    with (PROJECT_ROOT / "configs" / "poisonous_mushroom_project.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, allow_unicode=True, sort_keys=False)


def export_dataset(dataset_name: str, output_dir: Path, train_ratio: float, val_ratio: float, seed: int) -> None:
    dataset = load_dataset(dataset_name)
    split = dataset["train"]
    labels_feature = split.features["label"]
    class_names = list(labels_feature.names)

    class_items: Dict[int, List[dict]] = {}
    for item in split:
        class_items.setdefault(int(item["label"]), []).append(item)

    clear_dir(output_dir / "train")
    clear_dir(output_dir / "val")
    clear_dir(output_dir / "test")

    export_manifest = []
    for class_index, items in class_items.items():
        class_name = class_names[class_index]
        split_map = split_indices(len(items), train_ratio, val_ratio, seed)
        for split_name, item_indices in split_map.items():
            class_dir = output_dir / split_name / class_name
            ensure_dir(class_dir)
            for local_index, item_index in enumerate(item_indices):
                record = items[item_index]
                image = record["image"]
                target_path = class_dir / f"{local_index:04d}.png"
                image.save(target_path)
                export_manifest.append(
                    {
                        "split": split_name,
                        "class_name": class_name,
                        "path": str(target_path),
                    }
                )

    write_labels_file(output_dir, class_names)
    write_dataset_yaml(output_dir, class_names)
    write_project_yaml(output_dir, class_names)
    (output_dir / "source_dataset.json").write_text(
        json.dumps(
            {
                "dataset_name": dataset_name,
                "class_count": len(class_names),
                "item_count": len(split),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "manifest.json").write_text(json.dumps(export_manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and export a Hugging Face mushroom image dataset")
    parser.add_argument("--dataset", type=str, default="Racso777/Mushroom_Dataset", help="Hugging Face dataset name")
    parser.add_argument("--output-dir", type=str, default="data", help="Local output directory")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)
    export_dataset(args.dataset, output_dir, args.train_ratio, args.val_ratio, args.seed)
    print(f"dataset imported to: {output_dir}")


if __name__ == "__main__":
    main()
