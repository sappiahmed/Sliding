from dataclasses import dataclass

@dataclass
class TrainConfig:
    # raw CSVs root
    raw_root_dir: str = r"D:\Mirror\Robiul Vai\KIST\Sliding\Sliding\Microcone"

    # preprocessed dataset (segments) CSV
    dataset_path: str = "microcone_segments_dataset.csv"

    batch_size: int = 64
    num_workers: int = 4

    num_epochs: int = 25
    lr: float = 1e-3
    weight_decay: float = 1e-4
    model_name: str = "cnn_tuned"
    device: str = "cuda"

    normalize: bool = True
    augment: bool = True
    noise_std: float = 0.02

    step_size: int = 5
    gamma: float = 0.5

    seed: int = 42
