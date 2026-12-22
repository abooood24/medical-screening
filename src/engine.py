"""Training loop with early stopping, plus evaluation (confusion matrix, per-class metrics)."""
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, loss_fn, opt=None, dev=None):
    train = opt is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / max(total, 1), correct / max(total, 1)


def fit(model, loaders, epochs=10, lr=1e-3, class_weights=None, patience=4, log=print):
    dev = device()
    model.to(dev)
    w = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best, best_acc, bad, history = copy.deepcopy(model.state_dict()), -1, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], loss_fn, opt, dev)
        va_loss, va_acc = run_epoch(model, loaders["val"], loss_fn, None, dev)
        sched.step()
        history.append({"epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc})
        log(f"epoch {ep:2d}  train {tr_loss:.3f}/{tr_acc:.3f}  val {va_loss:.3f}/{va_acc:.3f}  ({time.time() - t0:.0f}s)")
        if va_acc > best_acc:
            best_acc, best, bad = va_acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                log("early stopping")
                break
    model.load_state_dict(best)
    return model, history


@torch.no_grad()
def predict(model, loader):
    dev = device()
    model.to(dev).eval()
    ys, probs = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(dev)), 1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def report(y, probs, classes, out_dir=None, title="model"):
    pred = probs.argmax(1)
    labels = list(range(len(classes)))
    cm = confusion_matrix(y, pred, labels=labels)
    rep = classification_report(y, pred, labels=labels, target_names=classes, output_dict=True, zero_division=0)
    res = {"model": title, "accuracy": float((pred == y).mean()), "macro_f1": rep["macro avg"]["f1-score"],
           "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in classes},
           "confusion_matrix": cm.tolist()}
    if len(classes) == 2 and len(np.unique(y)) == 2:
        res["roc_auc"] = float(roc_auc_score(y, probs[:, 1]))
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"metrics_{title}.json").write_text(json.dumps(res, indent=1))
        plot_confusion(cm, classes, out / f"confusion_{title}.png", title)
    return res


def plot_confusion(cm, classes, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(classes)
    fig, ax = plt.subplots(figsize=(1.2 + 0.55 * n, 1.0 + 0.5 * n))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n), classes, fontsize=8)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
