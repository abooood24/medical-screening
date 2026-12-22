"""CSV-labelled datasets such as APTOS 2019 (id_code, diagnosis 0-4): binary normal/abnormal
labels for training, while keeping the original severity grade for stratified reporting."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class CSVImageDataset(Dataset):
    def __init__(self, df, img_dir, transform, id_col="id_code", grade_col="diagnosis", ext=".png", abnormal_from=1):
        self.df, self.dir, self.tf, self.ext = df.reset_index(drop=True), Path(img_dir), transform, ext
        self.id_col, self.grade_col = id_col, grade_col
        self.grades = self.df[grade_col].to_numpy()
        self.targets = (self.grades >= abnormal_from).astype(int).tolist()
        self.classes = ["normal", "abnormal"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.dir / f"{self.df.loc[i, self.id_col]}{self.ext}").convert("RGB")
        return self.tf(img), self.targets[i]


def split_csv(csv_path, seed=0, val=0.15, test=0.15, grade_col="diagnosis"):
    """Stratified by the *grade*, so every severity level appears in every split."""
    df = pd.read_csv(csv_path)
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for g, sub in df.groupby(grade_col):
        idx = rng.permutation(sub.index.to_numpy())
        n_te, n_va = int(round(len(idx) * test)), int(round(len(idx) * val))
        parts["test"] += idx[:n_te].tolist()
        parts["val"] += idx[n_te:n_te + n_va].tolist()
        parts["train"] += idx[n_te + n_va:].tolist()
    return {k: df.loc[v] for k, v in parts.items()}
