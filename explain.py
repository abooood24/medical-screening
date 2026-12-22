"""Occlusion-sensitivity and Grad-CAM maps for test images (sanity check: is the model looking
at the lungs / retina, or at text markers and borders?).

    python explain.py --images img1.png img2.png --checkpoint results/screening_resnet18.pt
"""
import argparse
import cv2
import numpy as np
import torch
from PIL import Image

from src.data import build_transforms
from src.models import build_model, target_layer
from src.interpret import GradCAM, occlusion_map, overlay, denormalise

ap = argparse.ArgumentParser()
ap.add_argument("--images", nargs="+", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--output", default="results/explain.jpg")
a = ap.parse_args()
ck = torch.load(a.checkpoint, map_location="cpu")
model = build_model(ck["backbone"], len(ck["classes"]), pretrained=False, freeze=False)
model.load_state_dict(ck["state_dict"])
model.eval()
tf = build_transforms(ck["size"], train=False)
cam = GradCAM(model, target_layer(model))
pos = len(ck["classes"]) - 1
rows = []
for path in a.images:
    x = tf(Image.open(path).convert("RGB")).unsqueeze(0)
    p = torch.softmax(model(x), 1)[0, pos].item()
    heat, _ = cam(x, pos)
    occ = occlusion_map(model, x, pos, patch=ck["size"] // 7, stride=ck["size"] // 14)
    img = denormalise(x[0])
    row = np.hstack([img, overlay(img, heat), overlay(img, occ)])[..., ::-1].copy()
    cv2.putText(row, f"p(abnormal)={p:.2f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    rows.append(row)
cv2.imwrite(a.output, np.vstack(rows))
print("columns: image | Grad-CAM | occlusion ->", a.output)
