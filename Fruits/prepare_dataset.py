import argparse
import os
import random
import shutil
from collections import defaultdict
from typing import Dict, List, Tuple

from datasets import concatenate_datasets, load_dataset


LABEL_MAP = {
    "Raw_Banana": "banana_unripe",
    "Ripe_Banana": "banana_ripe",
    "Raw_Mango": "mango_unripe",
    "Ripe_Mango": "mango_ripe",
}


def reset_directory(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def stratified_split(
    items: List[Tuple[int, object, str]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[int, object, str]], List[Tuple[int, object, str]]]:
    rng = random.Random(seed)
    grouped: Dict[str, List[Tuple[int, object, str]]] = defaultdict(list)
    for item in items:
        grouped[item[2]].append(item)

    train_items: List[Tuple[int, object, str]] = []
    val_items: List[Tuple[int, object, str]] = []
    for label_name, group_items in grouped.items():
        rng.shuffle(group_items)
        val_count = max(1, int(len(group_items) * val_ratio))
        val_items.extend(group_items[:val_count])
        train_items.extend(group_items[val_count:])
        print(f"{label_name}: train={len(group_items) - val_count}, val={val_count}")

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def export_split(items: List[Tuple[int, object, str]], target_root: str) -> None:
    for class_dir in LABEL_MAP.values():
        os.makedirs(os.path.join(target_root, class_dir), exist_ok=True)

    counters: Dict[str, int] = defaultdict(int)
    for _, image, label_name in items:
        class_dir = LABEL_MAP[label_name]
        save_dir = os.path.join(target_root, class_dir)
        file_id = counters[class_dir]
        counters[class_dir] += 1
        image.save(os.path.join(save_dir, f"{file_id:04d}.jpg"), format="JPEG", quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载并重建真实果实成熟度数据集")
    parser.add_argument("--output_dir", type=str, default="data", help="导出目录")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    dataset = load_dataset("darthraider/fruit-ripeness-detection-dataset")
    merged = concatenate_datasets([dataset["train"], dataset["test"]])
    label_names = dataset["train"].features["label"].names

    items: List[Tuple[int, object, str]] = []
    for idx, sample in enumerate(merged):
        label_name = label_names[sample["label"]]
        items.append((idx, sample["image"].convert("RGB"), label_name))

    train_items, val_items = stratified_split(items, args.val_ratio, args.seed)

    train_root = os.path.join(args.output_dir, "train")
    val_root = os.path.join(args.output_dir, "val")

    reset_directory(train_root)
    reset_directory(val_root)

    export_split(train_items, train_root)
    export_split(val_items, val_root)

    print(f"导出完成: {train_root}")
    print(f"导出完成: {val_root}")
    print(f"训练样本数: {len(train_items)}")
    print(f"验证样本数: {len(val_items)}")


if __name__ == "__main__":
    main()
