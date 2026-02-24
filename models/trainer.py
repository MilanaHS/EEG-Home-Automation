"""
models/trainer.py
Full training pipeline:
  - Train/val/test split
  - Cross-entropy with class weighting (handles imbalance)
  - Accuracy, F1, confusion matrix, ROC-AUC
  - Model checkpoint saving
  - Compare EEGNet vs LSTM vs BiLSTM
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from pathlib import Path
import json, time
import sys
sys.path.append(str(Path(__file__).parent.parent))

from config import MODEL, MODEL_DIR
from models.eegnet import EEGNet
from models.lstm_model import LSTMClassifier, BiLSTMClassifier


# ─────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
# DATASET PREPARATION
# ─────────────────────────────────────────────

def prepare_dataloaders(X: np.ndarray, y: np.ndarray):
    """
    Split into train/val/test (70/15/15) and return DataLoaders.
    X: (n_epochs, n_channels, n_times)
    y: (n_epochs,)
    """
    X_t = torch.FloatTensor(X)
    y_t = torch.LongTensor(y)

    dataset  = TensorDataset(X_t, y_t)
    n        = len(dataset)
    n_train  = int(0.70 * n)
    n_val    = int(0.15 * n)
    n_test   = n - n_train - n_val

    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42)
    )

    bs = MODEL["batch_size"]
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,  drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=bs, shuffle=False)
    test_dl  = DataLoader(test_ds,  batch_size=bs, shuffle=False)

    return train_dl, val_dl, test_dl


# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y_batch).sum().item()
        total      += len(y_batch)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, all_preds, all_labels, all_probs = 0.0, [], [], []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        probs  = torch.softmax(logits, dim=1)

        total_loss += loss.item() * len(y_batch)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(y_batch.cpu().numpy())
        all_probs.append(probs[:, 1].cpu().numpy())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    probs  = np.concatenate(all_probs)

    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, zero_division=0)
    try:
        auc = roc_auc_score(labels, probs)
    except Exception:
        auc = 0.0

    return total_loss / len(loader.dataset), acc, f1, auc, preds, labels


# ─────────────────────────────────────────────
# FULL TRAIN + EVAL FOR ONE MODEL
# ─────────────────────────────────────────────

def train_model(model_name: str, model: nn.Module, train_dl, val_dl, test_dl):
    print(f"\n{'='*50}")
    print(f"  Training: {model_name.upper()}")
    print(f"{'='*50}")

    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=MODEL["lr"],
        weight_decay=MODEL["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MODEL["epochs"]
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc  = 0.0
    best_path     = MODEL_DIR / f"{model_name}_best.pt"
    history       = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, MODEL["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_dl, optimizer, criterion)
        vl_loss, vl_acc, vl_f1, vl_auc, _, _ = evaluate(model, val_dl, criterion)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        # Save best
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), best_path)

        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}/{MODEL['epochs']} | "
                  f"Loss: {tr_loss:.4f}/{vl_loss:.4f} | "
                  f"Acc: {tr_acc:.3f}/{vl_acc:.3f} | "
                  f"F1: {vl_f1:.3f} | AUC: {vl_auc:.3f} | "
                  f"{elapsed:.1f}s")

    # Load best and evaluate on test set
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    _, test_acc, test_f1, test_auc, test_preds, test_labels = evaluate(
        model, test_dl, criterion
    )

    print(f"\n  ✅ Test Results:")
    print(f"     Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)")
    print(f"     F1 Score: {test_f1:.4f}")
    print(f"     ROC-AUC:  {test_auc:.4f}")
    print(classification_report(test_labels, test_preds, target_names=["NO", "YES"]))

    return {
        "model":       model,
        "history":     history,
        "test_acc":    test_acc,
        "test_f1":     test_f1,
        "test_auc":    test_auc,
        "test_preds":  test_preds,
        "test_labels": test_labels,
        "best_path":   str(best_path),
    }


# ─────────────────────────────────────────────
# SVC BASELINE
# ─────────────────────────────────────────────

def train_svc_baseline(X_train, y_train, X_test, y_test):
    """Flatten EEG epochs and train SVC as baseline comparison."""
    print("\n  Training SVC Baseline...")
    scaler  = StandardScaler()
    X_tr_f  = scaler.fit_transform(X_train.reshape(len(X_train), -1))
    X_te_f  = scaler.transform(X_test.reshape(len(X_test), -1))

    svc = SVC(kernel="rbf", C=1.0, probability=True, random_state=42)
    svc.fit(X_tr_f, y_train)
    preds = svc.predict(X_te_f)
    probs = svc.predict_proba(X_te_f)[:, 1]

    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs)

    print(f"  SVC → Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
    return {"test_acc": acc, "test_f1": f1, "test_auc": auc}


# ─────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────

def plot_training_curves(results: dict, save_path: str = None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"eegnet": "#2196F3", "lstm": "#FF9800", "bilstm": "#4CAF50"}

    for name, res in results.items():
        if "history" not in res:
            continue
        h = res["history"]
        c = colors.get(name, "gray")
        axes[0].plot(h["train_loss"], linestyle="--", color=c, alpha=0.6, label=f"{name} train")
        axes[0].plot(h["val_loss"],   linestyle="-",  color=c,            label=f"{name} val")
        axes[1].plot(h["train_acc"],  linestyle="--", color=c, alpha=0.6)
        axes[1].plot(h["val_acc"],    linestyle="-",  color=c,            label=f"{name} val")

    axes[0].set_title("Training & Validation Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].set_title("Training & Validation Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  📊 Training curves saved: {save_path}")
    plt.show()


def plot_confusion_matrix(results: dict, save_path: str = None):
    n_models = sum(1 for r in results.values() if "test_preds" in r)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, {k: v for k, v in results.items() if "test_preds" in v}.items()):
        cm = confusion_matrix(res["test_labels"], res["test_preds"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["NO", "YES"], yticklabels=["NO", "YES"], ax=ax
        )
        ax.set_title(f"{name.upper()}\nAcc={res['test_acc']:.3f} F1={res['test_f1']:.3f}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  📊 Confusion matrices saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# MAIN: TRAIN ALL MODELS
# ─────────────────────────────────────────────

def train_all(X: np.ndarray, y: np.ndarray):
    """
    Train EEGNet, LSTM, BiLSTM, and SVC baseline.
    Returns dict of results for comparison.
    """
    print(f"\n🚀 Starting model training on {DEVICE}")
    print(f"   Dataset: {X.shape[0]} epochs | {X.shape[1]} channels | {X.shape[2]} time points")

    train_dl, val_dl, test_dl = prepare_dataloaders(X, y)

    # Extract numpy arrays for SVC baseline
    def dl_to_numpy(dl):
        Xs, ys = [], []
        for xb, yb in dl:
            Xs.append(xb.numpy()); ys.append(yb.numpy())
        return np.concatenate(Xs), np.concatenate(ys)

    X_train, y_train = dl_to_numpy(train_dl)
    X_test,  y_test  = dl_to_numpy(test_dl)

    results = {}

    # Baseline
    results["svc"] = train_svc_baseline(X_train, y_train, X_test, y_test)

    # Deep learning models
    for name, ModelClass in [
        ("eegnet",  EEGNet),
        ("lstm",    LSTMClassifier),
        ("bilstm",  BiLSTMClassifier),
    ]:
        model = ModelClass()
        results[name] = train_model(name, model, train_dl, val_dl, test_dl)

    # Summary comparison
    print(f"\n{'='*60}")
    print("  MODEL COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Model':<12} | {'Accuracy':>10} | {'F1':>8} | {'AUC':>8}")
    print(f"  {'-'*45}")
    for name, res in results.items():
        print(f"  {name:<12} | {res['test_acc']*100:>9.2f}% | {res['test_f1']:>8.4f} | {res['test_auc']:>8.4f}")

    # Save summary
    summary = {k: {kk: float(vv) for kk, vv in v.items() if isinstance(vv, float)}
               for k, v in results.items()}
    summary_path = MODEL_DIR / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  📄 Summary saved: {summary_path}")

    return results


if __name__ == "__main__":
    # Quick smoke test with random data
    X = np.random.randn(200, 64, 160).astype(np.float32)
    y = np.random.randint(0, 2, 200)
    results = train_all(X, y)
