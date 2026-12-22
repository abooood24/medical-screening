"""Train and evaluate a normal-vs-abnormal screening classifier (transfer learning).

Folder datasets (e.g. Kaggle chest_xray/train|val|test/NORMAL|PNEUMONIA):
    python train.py --folder data/chest_xray --backbone resnet18 --epochs 8
CSV datasets with severity grades (e.g. APTOS 2019: train.csv + train_images/):
    python train.py --csv data/aptos/train.csv --images data/aptos/train_images --backbone efficientnet_b0
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import load_splits, make_loaders, build_transforms, targets_of
from src.csvdata import CSVImageDataset, split_csv
from src.engine import fit, predict, report
from src.models import build_model, unfreeze_last
from src.screening import pick_threshold, screening_metrics, recall_by_grade


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--folder")
    src.add_argument("--csv")
    ap.add_argument("--images", help="image folder for --csv")
    ap.add_argument("--ext", default=".png")
    ap.add_argument("--backbone", default="resnet18", choices=["mobilenet_v3", "resnet18", "resnet50", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--finetune-epochs", type=int, default=4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--imbalance", choices=["weights", "sampler", "none"], default="weights")
    ap.add_argument("--target-sensitivity", type=float, default=0.95)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--output", default="results")
    args = ap.parse_args()
    torch.manual_seed(0)
    grades_test = None
    if args.folder:
        sets, classes = load_splits(args.folder, args.size, grayscale=True)
        # Kaggle chest_xray has only 16 val images: carve a proper val set from train if so
        if len(sets["val"]) < 100 and hasattr(sets["train"], "samples"):
            from torch.utils.data import Subset
            from src.data import stratified_split
            full = sets["train"]
            idx = stratified_split(full.targets, val_frac=0.12, test_frac=0.0)
            ev = load_splits(args.folder, args.size, grayscale=True)[0]["train"]
            ev.transform = build_transforms(args.size, False, True)
            sets["train"], sets["val"] = Subset(full, idx["train"]), Subset(ev, idx["val"])
    else:
        parts = split_csv(args.csv)
        tr, evt = build_transforms(args.size, True), build_transforms(args.size, False)
        sets = {k: CSVImageDataset(v, args.images, tr if k == "train" else evt, ext=args.ext) for k, v in parts.items()}
        classes = ["normal", "abnormal"]
        grades_test = sets["test"].grades
    pos = classes.index("abnormal") if "abnormal" in classes else len(classes) - 1
    y_tr = targets_of(sets["train"]) if not hasattr(sets["train"], "grades") else np.array(sets["train"].targets)
    counts = np.bincount(y_tr, minlength=len(classes))
    print(f"classes {classes}, train counts {counts.tolist()} (imbalance {counts.max() / max(counts.min(), 1):.1f}:1)")
    loaders = make_loaders(sets, 32, balanced=args.imbalance == "sampler", workers=args.workers)
    cw = (len(y_tr) / (len(classes) * np.maximum(counts, 1))) if args.imbalance == "weights" else None
    model = build_model(args.backbone, len(classes), pretrained=not args.no_pretrained, freeze=not args.no_pretrained)
    model, hist = fit(model, loaders, args.epochs, args.lr, class_weights=cw)
    if args.finetune_epochs and not args.no_pretrained:
        unfreeze_last(model, 2)
        model, h2 = fit(model, loaders, args.finetune_epochs, args.lr / 10, class_weights=cw)
        hist += h2
    out = Path(args.output)
    yv, pv = predict(model, loaders["val"])
    thr = pick_threshold(yv, pv[:, pos], args.target_sensitivity)
    yt, pt = predict(model, loaders["test"])
    res = report(yt, pt, classes, out, args.backbone)
    res["screening@0.5"] = screening_metrics(yt, pt[:, pos], 0.5)
    res[f"screening@sens{args.target_sensitivity}"] = screening_metrics(yt, pt[:, pos], thr)
    if grades_test is not None:
        res["flag_rate_by_grade"] = recall_by_grade(grades_test, pt[:, pos], thr)
    (out / f"metrics_{args.backbone}.json").write_text(json.dumps(res, indent=1))
    torch.save({"state_dict": model.state_dict(), "classes": classes, "backbone": args.backbone,
                "size": args.size, "threshold": thr}, out / f"screening_{args.backbone}.pt")
    for name in ("screening@0.5", f"screening@sens{args.target_sensitivity}"):
        m = res[name]
        print(f"{name:18s} thr {m['threshold']:.3f}  sensitivity {m['sensitivity']:.3f}  specificity {m['specificity']:.3f}  "
              f"precision {m['precision']:.3f}  AUC {m['auc']:.3f}  {m['confusion']}")
    if grades_test is not None:
        print("share flagged per severity grade:", {g: round(v["flagged"], 2) for g, v in res["flag_rate_by_grade"].items()})


if __name__ == "__main__":
    main()
