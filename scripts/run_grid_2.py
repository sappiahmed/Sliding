# With automatic scheduling 


import os
import sys
import itertools
import pandas as pd

# ------------------------------------------------------------
# Make sure we can import microcone.
# ------------------------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from microcone.config import TrainConfig
from microcone.train import train_and_eval


def main():
    # --------------------------------------------------------
    # Defines search space
    # --------------------------------------------------------
    model_names    = ["resnet1d", "inceptiontime", "cnn_lstm", "ts_transformer"]
    batch_sizes    = [32, 64, 128]
    lrs            = [1e-3, 5e-4]
    normalize_opts = [False, True]
    augment_opts   = [False, True]

    raw_root_dir = r"D:\Mirror\Robiul Vai\KIST\Sliding\Sliding\Microcone\2"
    dataset_path = "microcone_segments_dataset.csv"

    # --------------------------------------------------------
    # Scheduler settings
    # --------------------------------------------------------
    SHORT_EPOCHS = 8     # quick, cheap exploration
    LONG_EPOCHS  = 40    # full training for best configs
    TOP_K        = 5     # how many best configs to re-train long

    # --------------------------------------------------------
    # PHASE 1 – short runs for ALL combinations
    # --------------------------------------------------------
    phase1_results = []

    combos = list(itertools.product(
        model_names,
        batch_sizes,
        lrs,
        normalize_opts,
        augment_opts,
    ))
    print(f"Total combinations: {len(combos)}")

    for i, (model_name, batch_size, lr, normalize, augment) in enumerate(combos, start=1):
        print("\n====================================================")
        print(f"[PHASE 1] Trial {i}/{len(combos)}")
        print(f"model={model_name}, batch={batch_size}, lr={lr}, "
              f"normalize={normalize}, augment={augment}, epochs={SHORT_EPOCHS}")
        print("====================================================")

        cfg = TrainConfig(
            raw_root_dir=raw_root_dir,
            dataset_path=dataset_path,
            model_name=model_name,
            batch_size=batch_size,
            lr=lr,
            num_epochs=SHORT_EPOCHS,
            normalize=normalize,
            augment=augment,
        )

        model, metrics = train_and_eval(cfg, out_dir="results/short_runs")

        acc = metrics["accuracy"]

        phase1_results.append({
            "phase": "short",
            "model": model_name,
            "batch_size": batch_size,
            "lr": lr,
            "normalize": normalize,
            "augment": augment,
            "num_epochs": SHORT_EPOCHS,
            "test_accuracy": acc*100,
        })

    df_phase1 = pd.DataFrame(phase1_results)
    df_phase1_sorted = df_phase1.sort_values("test_accuracy", ascending=False)
    print("\n=== PHASE 1 – Top configs (short runs) ===")
    print(df_phase1_sorted.head(TOP_K))

    # --------------------------------------------------------
    # Select TOP_K configs for long runs
    # --------------------------------------------------------
    top_configs = df_phase1_sorted.head(TOP_K).to_dict(orient="records")

    # --------------------------------------------------------
    # PHASE 2 – long runs on TOP_K configs
    # --------------------------------------------------------
    phase2_results = []

    for i, cfg_row in enumerate(top_configs, start=1):
        model_name = cfg_row["model"]
        batch_size = cfg_row["batch_size"]
        lr         = cfg_row["lr"]
        normalize  = cfg_row["normalize"]
        augment    = cfg_row["augment"]

        print("\n####################################################")
        print(f"[PHASE 2] Long run {i}/{len(top_configs)}")
        print(f"model={model_name}, batch={batch_size}, lr={lr}, "
              f"normalize={normalize}, augment={augment}, epochs={LONG_EPOCHS}")
        print("####################################################")

        cfg = TrainConfig(
            raw_root_dir=raw_root_dir,
            dataset_path=dataset_path,
            model_name=model_name,
            batch_size=batch_size,
            lr=lr,
            num_epochs=LONG_EPOCHS,
            normalize=normalize,
            augment=augment,
        )

        model, metrics = train_and_eval(cfg, out_dir="results/long_runs")

        acc = metrics["accuracy"]

        phase2_results.append({
            "phase": "long",
            "model": model_name,
            "batch_size": batch_size,
            "lr": lr,
            "normalize": normalize,
            "augment": augment,
            "num_epochs": LONG_EPOCHS,
            "test_accuracy": acc*100,
        })

    df_phase2 = pd.DataFrame(phase2_results)

    # --------------------------------------------------------
    # Combines and saves all results
    # --------------------------------------------------------
    df_all = pd.concat([df_phase1, df_phase2], ignore_index=True)
    print("\n=== ALL RESULTS (short + long) ===")
    print(df_all)
    # Ensures results directory exist
    os.makedirs("results", exist_ok=True)

    out_csv = os.path.join("results", "grid_search_results_with_scheduler.csv")
    df_all.to_csv(out_csv, index=False)

    print(f"\nSaved results table to {out_csv}")


if __name__ == "__main__":
    main()
