import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

import os
from datetime import datetime


def save_summary_figure_2x2(
    y_true,
    y_pred,
    cfg,
    metrics,
    train_losses,
    val_losses,
    train_accs,
    val_accs,
    class_names=None,
    out_dir="results",
    filename=None,
):
    """
    2x2 figure:
      [0,0] Train/Val loss (left y-axis) + Train/Val accuracy (right y-axis)
      [0,1] Text info: model, batch size, lr, normalize, augment, test acc
      [1,0] Confusion matrix (counts)
      [1,1] Normalized confusion matrix

    Saves PNG to out_dir and returns the file path.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    os.makedirs(out_dir, exist_ok=True)

    cm = metrics["confusion_matrix"]
    cm_norm = metrics["confusion_matrix_normalized"]

    num_classes = cm.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    # Default filename if not provided
    if filename is None:
        tag = (
            f"{cfg.model_name}_bs{cfg.batch_size}_lr{cfg.lr}"
            f"_norm{int(cfg.normalize)}_aug{int(cfg.augment)}"
        )
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = f"{tag}_{ts}.png"

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax_curve, ax_info, ax_cm, ax_cm_norm = (
        axes[0, 0],
        axes[0, 1],
        axes[1, 0],
        axes[1, 1],
    )

    # ---------- [0,0] Loss + Accuracy ----------
    epochs = np.arange(1, len(train_losses) + 1)

    ax_curve.plot(epochs, train_losses, marker="o", label="Train loss")
    ax_curve.plot(epochs, val_losses, marker="s", label="Val loss")
    ax_curve.set_xlabel("Epoch")
    ax_curve.set_ylabel("Loss")
    ax_curve.set_title("Training / Validation Loss & Accuracy")
    ax_curve.grid(True, alpha=0.3)

    ax_acc = ax_curve.twinx()
    ax_acc.plot(epochs, train_accs, marker="^", linestyle="--", label="Train acc")
    ax_acc.plot(epochs, val_accs, marker="v", linestyle="--", label="Val acc")
    ax_acc.set_ylabel("Accuracy")

    handles1, labels1 = ax_curve.get_legend_handles_labels()
    handles2, labels2 = ax_acc.get_legend_handles_labels()
    ax_curve.legend(handles1 + handles2, labels1 + labels2, loc="best")

    # ---------- [0,1] Text info ----------
    text_lines = [
        f"Model      : {cfg.model_name}",
        f"Batch size : {cfg.batch_size}",
        f"Init LR    : {cfg.lr}",
        f"Normalize  : {cfg.normalize}",
        f"Augment    : {cfg.augment}",
        f"Num epochs : {cfg.num_epochs}",
        f"Test Acc   : {metrics['accuracy']*100:.2f} %",
        f"Dataset    : {cfg.dataset_path}",
    ]
    ax_info.axis("off")
    ax_info.text(
        0.01,
        0.95,
        "\n".join(text_lines),
        va="top",
        ha="left",
        fontsize=11,
    )

    # ---------- [1,0] Confusion matrix (counts) ----------
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax_cm,
    )
    ax_cm.set_title("Confusion Matrix (Counts)")
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("True")

    # ---------- [1,1] Confusion matrix (normalized) ----------
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax_cm_norm,
    )
    ax_cm_norm.set_title("Confusion Matrix (Row-normalized)")
    ax_cm_norm.set_xlabel("Predicted")
    ax_cm_norm.set_ylabel("True")

    fig.tight_layout()

    out_path = os.path.join(out_dir, filename)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"Saved evaluation figure to: {out_path}")
    return out_path


def compute_metrics(y_true, y_pred, class_names=None):
    """
    Compute overall accuracy, per-class metrics (precision, recall, f1, support),
    confusion matrix, and per-class accuracy.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth labels (0..num_classes-1).
    y_pred : array-like of shape (n_samples,)
        Predicted labels (0..num_classes-1).
    class_names : list of str, optional
        Names of classes, e.g. ["MS1", "MS2", ..., "MS8"].
        If None, indices are used.

    Returns
    -------
    metrics : dict
        {
          "accuracy": float,
          "per_class": {
              class_name or idx: {
                  "precision": float,
                  "recall": float,
                  "f1": float,
                  "support": int,
                  "accuracy": float,   # TP / (TP+FN) for that class
              },
              ...
          },
          "confusion_matrix": np.ndarray of shape (C, C),
          "confusion_matrix_normalized": np.ndarray of shape (C, C),
        }
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    overall_acc = accuracy_score(y_true, y_pred)

    # classification_report with dict output
    # keys: "0", "1", ..., "macro avg", "weighted avg", "accuracy"
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    num_classes = cm.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    per_class = {}
    for i in range(num_classes):
        key = str(i)
        name = class_names[i] if i < len(class_names) else key

        # per-class "accuracy" here = TP / (TP + FN) = recall, but also keeps it explicit
        tp = cm[i, i]
        total_true = cm[i, :].sum()
        class_acc = float(tp) / total_true if total_true > 0 else 0.0

        per_class[name] = {
            "precision": report[key]["precision"],
            "recall": report[key]["recall"],
            "f1": report[key]["f1-score"],
            "support": int(report[key]["support"]),
            "accuracy": class_acc,
        }

    metrics = {
        "accuracy": overall_acc,
        "per_class": per_class,
        "confusion_matrix": cm,
        "confusion_matrix_normalized": cm_norm,
    }
    return metrics


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names=None,
    normalize=False,
    title=None,
    cmap="Blues",
    figsize=(8, 6),
    save_path=None,
    show=True,
):
    """
    Plot confusion matrix as a heatmap.

    Parameters
    ----------
    y_true : array-like
        Ground truth labels.
    y_pred : array-like
        Predicted labels.
    class_names : list of str, optional
        List of class names for axes.
        If None, will use '0', '1', ..., 'C-1'.
    normalize : bool, default False
        If True, rows are normalized to sum to 1 (per-class rates).
    title : str, optional
        Plot title.
    cmap : str, default "Blues"
        Matplotlib colormap name.
    figsize : tuple, default (8, 6)
        Figure size.
    save_path : str or None
        If provided, save the figure to this path.
    show : bool, default True
        If True, call plt.show().
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
    else:
        cm_display = cm
        fmt = "d"

    num_classes = cm.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    if title is None:
        title = "Normalized Confusion Matrix" if normalize else "Confusion Matrix"

    plt.figure(figsize=figsize)
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(title)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300)

    if show:
        plt.show()
    else:
        plt.close()
