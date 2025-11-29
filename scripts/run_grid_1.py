# Without automatic scheduling

import os
import sys
import itertools
import pandas as pd

# ------------------------------------------------------------
# Makes sure we can import microcone.
# ------------------------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from microcone.config import TrainConfig
from microcone.train import train_and_eval


def main():
    # -------- Define the search space here --------
    model_names    = ["resnet1d", "cnn_tuned"]
    batch_sizes    = [32, 64, 128, 256]
    lrs            = [1e-3, 5e-4]
    normalize_opts = [False, True]
    augment_opts   = [False, True]

    raw_root_dir = r"D:\Mirror\Robiul Vai\KIST\Sliding\Sliding\Microcone\2"
    dataset_path = "microcone_segments_dataset.csv"

    # -------- Compute all combinations --------
    combos = list(itertools.product(
        model_names, batch_sizes, lrs, normalize_opts, augment_opts
    ))
    total_combos = len(combos)

    print(f"\nTotal combinations = {total_combos}\n")

    results = []

    # -------- Loop through combinations --------
    for idx, (model_name, batch_size, lr, normalize, augment) in enumerate(combos, start=1):

        print("\n====================================================")
        print(f"Trial {idx}/{total_combos}")
        print(f"model={model_name}, batch={batch_size}, lr={lr}, "
              f"normalize={normalize}, augment={augment}")
        print("====================================================")

        cfg = TrainConfig(
            raw_root_dir=raw_root_dir,
            dataset_path=dataset_path,
            model_name=model_name,
            batch_size=batch_size,
            lr=lr,
            num_epochs=40,
            normalize=normalize,
            augment=augment,
        )

        model, metrics = train_and_eval(cfg)

        acc = metrics["accuracy"]
        print(f"Trial finished. Test accuracy = {acc*100:.2f}%")

        results.append({
            "trial": idx,
            "model": model_name,
            "batch_size": batch_size,
            "lr": lr,
            "normalize": normalize,
            "augment": augment,
            "test_accuracy": acc * 100,
        })

    # -------- Save results to CSV inside results/ --------
    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "grid_search_results.csv")

    df_results = pd.DataFrame(results)
    df_results.to_csv(out_path, index=False)

    print("\nAll trial results:")
    print(df_results)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
