import os
import pandas as pd

import torch
import torch.nn as nn
from .models import create_model
from .data import make_dataloaders
from .config import TrainConfig
from . import utils
from . import evaluate   # metrics & confusion matrix

def train_and_eval(cfg: TrainConfig, out_dir: str = "results"):
    utils.set_seed(cfg.seed)

    (
        train_loader,
        val_loader,
        test_loader,
        seq_len,
        num_classes,
    ) = make_dataloaders(cfg)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    model = create_model(cfg.model_name, seq_len, num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=cfg.step_size,
        gamma=cfg.gamma,
    )

    # histories
    hist_train_loss = []
    hist_val_loss = []
    hist_train_acc = []
    hist_val_acc = []

    # -------- TRAINING LOOP --------
    for epoch in range(cfg.num_epochs):
        train_loss, train_acc = utils.run_one_epoch(
            model, train_loader, optimizer, criterion, device, train=True
        )

        val_loss, val_acc = utils.run_one_epoch(
            model, val_loader, optimizer, criterion, device, train=False
        )

        hist_train_loss.append(train_loss)
        hist_val_loss.append(val_loss)
        hist_train_acc.append(train_acc)
        hist_val_acc.append(val_acc)

        scheduler.step()

        print(
            f"Epoch {epoch+1:02d}/{cfg.num_epochs} | "
            f"Train Acc={train_acc*100:.2f}% | "
            f"Val Acc={val_acc*100:.2f}% | "
            f"LR={scheduler.get_last_lr()[0]:.5e}"
        )

    # -------- FINAL TEST --------
    test_loss, test_acc, all_true, all_pred = utils.evaluate_full(
        model, test_loader, criterion, device
    )

    print(f"\nFinal Test Accuracy: {test_acc*100:.2f}%\n")

    class_names = [f"MS{i+1}" for i in range(num_classes)]

    metrics = evaluate.compute_metrics(
        y_true=all_true,
        y_pred=all_pred,
        class_names=class_names,
    )

    print("Overall accuracy:", metrics["accuracy"])
    print("Per-class metrics:")
    for cls, vals in metrics["per_class"].items():
        print(cls, vals)

    # -------- CREATE SUBDIR (short_runs / long_runs) IS HANDLED BY CALLER VIA out_dir --------
    os.makedirs(out_dir, exist_ok=True)

    # -------- Save 2x2 summary figure, get its path --------
    png_path = evaluate.save_summary_figure_2x2(
        y_true=all_true,
        y_pred=all_pred,
        cfg=cfg,
        metrics=metrics,
        train_losses=hist_train_loss,
        val_losses=hist_val_loss,
        train_accs=hist_train_acc,
        val_accs=hist_val_acc,
        class_names=class_names,
        out_dir=out_dir,
        filename=None,
    )

    # -------- Save CSV history (loss & accuracy per epoch) --------
    base_name = os.path.splitext(os.path.basename(png_path))[0]
    csv_path = os.path.join(out_dir, base_name + "_history.csv")

    history_df = pd.DataFrame({
        "epoch": list(range(1, len(hist_train_loss) + 1)),
        "train_loss": hist_train_loss,
        "val_loss": hist_val_loss,
        "train_acc": hist_train_acc,
        "val_acc": hist_val_acc,
    })
    history_df.to_csv(csv_path, index=False)
    print(f"Saved training history to: {csv_path}")

    return model, metrics
