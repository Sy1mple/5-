from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    print("Poisonous Mushroom Identification")
    print(f"project_root: {PROJECT_ROOT}")
    print("quick start:")
    print("  1. Prepare image classification dataset folders")
    print("  2. Run: python prepare_dataset.py --source_dir <your_dataset_dir>")
    print("  3. Run: python train.py")
    print("  4. Run: python predict.py --weights runs/classification/best_model.pdparams --image demo.jpg")


if __name__ == "__main__":
    main()
