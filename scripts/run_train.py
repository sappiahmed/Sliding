import os
import sys
import argparse

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from microcone.config import TrainConfig
from microcone.train import train_and_eval


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--dataset-path", type=str, default="microcone_segments_dataset.csv")
    p.add_argument("--model-name", type=str, default="cnn_tuned")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-epochs", type=int, default=25)
    p.add_argument("--raw-root-dir", type=str, default=None)

    # FLAGS (only define each once!)
    p.add_argument("--normalize", action="store_true",
                   help="Apply per-segment normalization")
    p.add_argument("--augment", action="store_true",
                   help="Apply noise augmentation during training")
    p.add_argument("--weight-decay", type=float, default=1e-4,
                   help="Weight decay (L2 regularization) factor")

    return p.parse_args()


if __name__ == "__main__":
    print(">>> run_train.py starting...")

    args = parse_args()

    # If raw_root_dir not given, fall back to the default path
    raw_root = args.raw_root_dir or r"D:\Mirror\Robiul Vai\KIST\Sliding\Sliding\Microcone\2"

    cfg = TrainConfig(
        raw_root_dir=raw_root,
        dataset_path=args.dataset_path,
        model_name=args.model_name,
        batch_size=args.batch_size,
        lr=args.lr,
        num_epochs=args.num_epochs,
        normalize=args.normalize,
        augment=args.augment,
        weight_decay=args.weight_decay,
    )

    print(">>> Config:", cfg)

    model, metrics = train_and_eval(cfg)

    print(">>> Training finished.")
