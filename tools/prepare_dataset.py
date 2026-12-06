import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.dataset_ops import run_prepare_dataset


def main():
    sources = [
        "dataset/raw_session/ct_only",
        "dataset/raw_session/t_only",
        "dataset/raw_session/mixed",
    ]
    train_n, val_n, yaml_path = run_prepare_dataset(sources, out_dataset_dir="dataset")
    print(f"Готово! train: {train_n}, val: {val_n}. Конфиг: {yaml_path}")


if __name__ == "__main__":
    main()