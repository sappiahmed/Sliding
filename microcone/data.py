import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from scipy.signal import find_peaks


def process_one_file(filepath):
    df = pd.read_csv(filepath, skiprows=5)
    time = df.iloc[:, 0].values
    voltage = df.iloc[:, 1].values

    main_peaks, _ = find_peaks(voltage, prominence=0.1, distance=500)
    if len(main_peaks) == 0:
        return [], [], []

    dt = time[1] - time[0]
    before_sec = 0.3
    after_sec  = 0.7
    before_samples = int(before_sec / dt)
    after_samples  = int(after_sec / dt)

    segments, users, labels = [], [], []

    path_parts = filepath.split(os.sep)
    user_folder = path_parts[-2]
    try:
        user = int(user_folder)
    except ValueError:
        user = -1

    filename = os.path.basename(filepath)
    parts = filename.split("--")
    ms_part = parts[1]          # e.g. "MS1"
    label = int(ms_part.replace("MS", ""))

    for p in main_peaks:
        search_samples = int(0.5 / dt)
        search_start = max(p - search_samples, 0)
        search_end = p

        local_voltage = voltage[search_start:search_end]
        local_peaks, _ = find_peaks(local_voltage, prominence=0.05)

        if len(local_peaks) > 0:
            anchor = search_start + local_peaks[-1]
        else:
            anchor = p

        start = max(anchor - before_samples, 0)
        end   = min(anchor + after_samples, len(voltage) - 1)

        seg_v = voltage[start:end]
        if len(seg_v) < 10:
            continue

        segments.append(seg_v)
        users.append(user)
        labels.append(label)

    return segments, users, labels


def build_dataset_from_raw(root_dir: str, out_csv_path: str | None = None) -> pd.DataFrame:
    """
    Walk through `root_dir`, find all CSVs, extract segments,
    build a single dataset DataFrame. Optionally save to CSV.
    """
    all_segments, all_users, all_labels = [], [], []

    for folder, subfolders, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".csv"):
                filepath = os.path.join(folder, file)
                print("Processing:", filepath)
                segs, users, labels = process_one_file(filepath)
                all_segments.extend(segs)
                all_users.extend(users)
                all_labels.extend(labels)

    if not all_segments:
        raise RuntimeError("No segments extracted – check raw_root_dir or peak settings.")

    max_len = max(len(seg) for seg in all_segments)
    padded_segments = [
        np.pad(seg, (0, max_len - len(seg)), mode="constant", constant_values=np.nan)
        for seg in all_segments
    ]

    dataset = pd.DataFrame(padded_segments)
    dataset["user"] = all_users
    dataset["label"] = all_labels

    if out_csv_path is not None:
        dataset.to_csv(out_csv_path, index=False)
        print(f"Saved dataset to {out_csv_path}")

    return dataset


class SegmentDataset(Dataset):
    def __init__(self, X, y, normalize=False, augment=False, noise_std=0.02):
        X = np.nan_to_num(X, nan=0.0)
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

        self.normalize = normalize
        self.augment = augment
        self.noise_std = noise_std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        y = self.y[idx]

        if self.normalize:
            mean = x.mean()
            std = x.std()
            if std > 0:
                x = (x - mean) / std
            else:
                x = x - mean

        if self.augment:
            x = x + torch.randn_like(x) * self.noise_std

        x = x.unsqueeze(0)
        return x, y


def load_microcone_dataset(csv_path):
    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c not in ["user", "label"]]
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(int) - 1  # MS1–8 → 0–7

    X = np.nan_to_num(X, nan=0.0)
    return X, y

def make_dataloaders(cfg):
    X, y = load_microcone_dataset(cfg.dataset_path)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=cfg.seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=cfg.seed
    )

    seq_len = X.shape[1]
    num_classes = len(np.unique(y))
    train_ds = SegmentDataset(X_train, y_train,
                          normalize=cfg.normalize,
                          augment=cfg.augment)

    val_ds = SegmentDataset(X_val, y_val,
                        normalize=cfg.normalize,
                        augment=False)

    test_ds = SegmentDataset(X_test, y_test,
                         normalize=cfg.normalize,
                         augment=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, seq_len, num_classes



def load_microcone_dataset(cfg):
    # If preprocessed CSV doesn't exist, build it from raw folder
    if not os.path.exists(cfg.dataset_path):
        print(f"{cfg.dataset_path} not found. Building from raw data in {cfg.raw_root_dir} ...")
        build_dataset_from_raw(cfg.raw_root_dir, cfg.dataset_path)

    df = pd.read_csv(cfg.dataset_path)
    feature_cols = [c for c in df.columns if c not in ["user", "label"]]
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(int) - 1
    X = np.nan_to_num(X, nan=0.0)
    return X, y


def make_dataloaders(cfg):
    X, y = load_microcone_dataset(cfg)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=cfg.seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=cfg.seed
    )

    seq_len = X.shape[1]
    num_classes = len(np.unique(y))

    train_ds = SegmentDataset(X_train, y_train, cfg.normalize, cfg.augment, cfg.noise_std)
    val_ds   = SegmentDataset(X_val,   y_val,   cfg.normalize, False,        cfg.noise_std)
    test_ds  = SegmentDataset(X_test,  y_test,  cfg.normalize, False,        cfg.noise_std)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, seq_len, num_classes
