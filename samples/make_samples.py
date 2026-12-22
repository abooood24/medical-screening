"""Synthetic chest-X-ray-like images for offline smoke tests (NOT medical data):
  xray/{train,test}/{NORMAL,PNEUMONIA}  imbalanced ~1:3 like the Kaggle set, and
  grades/ + grades.csv with a 0-4 'severity' column like APTOS.
"""
from pathlib import Path
import numpy as np
import cv2
import pandas as pd

OUT = Path(__file__).parent
rng = np.random.default_rng(18)
S = 160


def chest(severity):
    img = np.full((S, S), 20, np.float32)
    cv2.ellipse(img, (S // 2, S // 2 + 10), (62, 72), 0, 0, 360, 90, -1)       # body
    for sx in (-1, 1):                                                         # lungs (dark)
        cv2.ellipse(img, (S // 2 + sx * 28, S // 2), (22, 48), sx * 8, 0, 360, 35, -1)
    for k in range(6):                                                          # ribs
        cv2.ellipse(img, (S // 2, S // 2 - 40 + 15 * k), (55, 10), 0, 180, 360, 120, 2)
    cv2.rectangle(img, (S // 2 - 6, 20), (S // 2 + 6, S - 20), 150, -1)        # spine
    for _ in range(severity * 2):                                               # opacities
        cx = S // 2 + rng.choice([-1, 1]) * int(rng.integers(15, 40))
        cy = S // 2 + int(rng.integers(-35, 40))
        blob = np.zeros_like(img)
        cv2.circle(blob, (cx, cy), int(rng.integers(6, 14)), 60, -1)
        img += cv2.GaussianBlur(blob, (0, 0), 6)
    img = cv2.GaussianBlur(img, (0, 0), 1.2) + rng.normal(0, 6, img.shape)
    img = np.clip(img * rng.uniform(0.85, 1.15), 0, 255).astype(np.uint8)
    cv2.putText(img, "R", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 230, 1)       # side marker
    return img


if __name__ == "__main__":
    for split, n_norm, n_pneu in (("train", 70, 210), ("test", 30, 60)):
        for cls, n in (("NORMAL", n_norm), ("PNEUMONIA", n_pneu)):
            d = OUT / "xray" / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                cv2.imwrite(str(d / f"{cls.lower()}_{i:03d}.png"), chest(0 if cls == "NORMAL" else int(rng.integers(1, 5))))
    gd = OUT / "grades"
    gd.mkdir(exist_ok=True)
    rows = []
    for i in range(400):
        g = int(rng.choice(5, p=[0.45, 0.15, 0.2, 0.1, 0.1]))
        cv2.imwrite(str(gd / f"img{i:04d}.png"), chest(g))
        rows.append({"id_code": f"img{i:04d}", "diagnosis": g})
    pd.DataFrame(rows).to_csv(OUT / "grades.csv", index=False)
    print("wrote samples/xray (folder format) and samples/grades + grades.csv (APTOS-style)")
