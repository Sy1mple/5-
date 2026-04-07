import os
from typing import Dict, List, Tuple

from PIL import Image
from paddle.io import Dataset


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image_file(filename: str) -> bool:
    return os.path.splitext(filename.lower())[1] in IMG_EXTENSIONS


def discover_samples(root_dir: str) -> Tuple[List[Tuple[str, int]], Dict[int, str], Dict[str, int]]:
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"数据目录不存在: {root_dir}")

    candidate_dirs = [
        name for name in sorted(os.listdir(root_dir))
        if os.path.isdir(os.path.join(root_dir, name))
    ]
    if not candidate_dirs:
        raise ValueError(f"未在 {root_dir} 下找到类别子目录。")

    class_names: List[str] = []
    class_to_files: Dict[str, List[str]] = {}
    for class_name in candidate_dirs:
        class_dir = os.path.join(root_dir, class_name)
        image_paths: List[str] = []
        for current_root, _, filenames in os.walk(class_dir):
            for filename in sorted(filenames):
                if is_image_file(filename):
                    image_paths.append(os.path.join(current_root, filename))
        if image_paths:
            class_names.append(class_name)
            class_to_files[class_name] = image_paths

    if not class_names:
        raise ValueError(f"未在 {root_dir} 中找到任何图片文件。")

    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}

    samples: List[Tuple[str, int]] = []
    for class_name in class_names:
        for image_path in class_to_files[class_name]:
            samples.append((image_path, class_to_idx[class_name]))

    return samples, idx_to_class, class_to_idx


class FruitVegDataset(Dataset):
    def __init__(self, root_dir: str, transform=None):
        super().__init__()
        self.samples, self.idx_to_class, self.class_to_idx = discover_samples(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label
