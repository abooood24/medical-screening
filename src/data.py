"""Dataset loading: an ImageFolder tree (data/<split>/<class>/*.jpg) or one folder auto-split."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_transforms(size=224, train=True, grayscale=False):
    t = []
    if grayscale:
        t.append(transforms.Grayscale(num_output_channels=3))
    if train:
        t += [transforms.RandomResizedCrop(size, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
              transforms.ColorJitter(0.2, 0.2, 0.2)]
    else:
        t += [transforms.Resize(int(size * 1.14)), transforms.CenterCrop(size)]
    t += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(t)


def stratified_split(targets, val_frac=0.15, test_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    idx = {"train": [], "val": [], "test": []}
    for c in np.unique(targets):
        ids = rng.permutation(np.where(targets == c)[0])
        n_te, n_va = int(round(len(ids) * test_frac)), int(round(len(ids) * val_frac))
        idx["test"] += ids[:n_te].tolist()
        idx["val"] += ids[n_te:n_te + n_va].tolist()
        idx["train"] += ids[n_te + n_va:].tolist()
    return idx


def load_splits(root, size=224, grayscale=False, seed=0, train_tf=None, eval_tf=None):
    """Returns dict split -> dataset, and the class names.

    Accepts root/train, root/val, root/test folders, or a single root/<class>/ tree that is
    split 70/15/15 per class (stratified, reproducible).
    """
    root = Path(root)
    train_tf = train_tf or build_transforms(size, True, grayscale)
    eval_tf = eval_tf or build_transforms(size, False, grayscale)
    if (root / "train").is_dir():
        sets = {"train": datasets.ImageFolder(root / "train", train_tf)}
        for s in ("val", "test"):
            if (root / s).is_dir():
                sets[s] = datasets.ImageFolder(root / s, eval_tf)
        if "val" not in sets:
            sets["val"] = sets.get("test")
        if "test" not in sets:
            sets["test"] = sets["val"]
        return sets, sets["train"].classes
    full_tr = datasets.ImageFolder(root, train_tf)
    full_ev = datasets.ImageFolder(root, eval_tf)
    idx = stratified_split(full_tr.targets, seed=seed)
    sets = {"train": Subset(full_tr, idx["train"]), "val": Subset(full_ev, idx["val"]),
            "test": Subset(full_ev, idx["test"])}
    return sets, full_tr.classes


def targets_of(ds):
    if isinstance(ds, Subset):
        t = np.asarray(ds.dataset.targets)
        return t[ds.indices]
    return np.asarray(ds.targets)


def make_loaders(sets, batch_size=32, balanced=False, workers=2):
    """balanced=True oversamples rare classes (useful for imbalanced medical data)."""
    sampler = None
    if balanced:
        t = targets_of(sets["train"])
        w = 1.0 / np.bincount(t)[t]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(t), replacement=True)
    return {s: DataLoader(d, batch_size=batch_size, shuffle=(s == "train" and sampler is None),
                          sampler=sampler if s == "train" else None, num_workers=workers)
            for s, d in sets.items()}
