from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    print("Agricultural Pest Disease Identification")
    print(f"project_root: {PROJECT_ROOT}")
    print("quick start:")
    print("  1. Run: python import_hf_dataset.py")
    print("  2. Run: python train.py")
    print("  3. Run: python predict.py --weights runs/classification/best_model.pdparams --image demo.jpg")


if __name__ == "__main__":
    main()
