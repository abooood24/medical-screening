# Medical Imaging Screening Classifier

Classifies medical images as normal or abnormal (pneumonia on chest X-rays, or diabetic retinopathy on retinal photos) with a transfer-learned CNN. Because this is *screening*, it is evaluated the way a clinician would ask: how many sick patients are missed (sensitivity), how many healthy ones are referred (specificity), with the decision threshold chosen for high sensitivity, and how detection varies with disease severity.

> Educational project only. It is not a medical device and must not be used for diagnosis.

![demo](results/demo.jpg)

*Smoke test on synthetic X-ray-like images. Columns: image, Grad-CAM, occlusion map. The occlusion maps light up on the simulated opacities, not on the "R" marker or the image border.*

## Results
| Dataset | AUC | Sensitivity | Specificity | Notes |
|---|---|---|---|---|
| Synthetic chest images (folder format, 1:3 imbalance, 90 test) | 1.000 | 98.3% | 100% | pipeline smoke test |
| Synthetic graded images (APTOS-style CSV, 59 test) | 1.000 | 97.0% | 100% | grade 1 flagged 90%, grades 2–4 100% |
| Kaggle Chest X-Ray Pneumonia, ResNet18 | _run `train.py`_ | | | |
| APTOS 2019 (normal = grade 0), EfficientNet-B0 | _run `train.py`_ | | | per-grade table |

The synthetic sets are easy by design; the real rows are what the project is about. Expect mild cases (grade 1) to be the most often missed, which the per-grade report makes visible.

## Pipeline
1. **Data**: folder datasets (`train/val/test/<class>/`) or CSV datasets with a 0–4 severity column. Grades are binarised (0 = normal, ≥1 = abnormal) for training but kept for reporting. Splits are stratified by grade. The Kaggle X-ray set's 16-image validation folder is replaced by a proper 12% split of the training set.
2. **Class imbalance** (near-certain in medical data): class-weighted cross-entropy (default) or a balanced sampler (`--imbalance sampler`).
3. **Transfer learning** (Week 12): ImageNet backbone frozen, new head trained, then the last blocks fine-tuned at a 10× lower learning rate.
4. **Evaluation** (Week 11): confusion matrix, precision/recall/F1, ROC-AUC, plus **sensitivity and specificity** at 0.5 and at a threshold tuned on validation data to reach 95% sensitivity (`--target-sensitivity`).
5. Stretch goal: **results stratified by severity grade**: the share of each grade that gets flagged.
6. **Interpretability**: Grad-CAM and occlusion maps (`explain.py`) to check the model looks at the anatomy, not at hospital text markers (a known shortcut in X-ray datasets).

## How to run
```bash
git clone https://github.com/<username>/medical-screening
cd medical-screening
pip install -r requirements.txt

# offline smoke tests
python samples/make_samples.py
python train.py --folder samples/xray --backbone resnet18 --epochs 8 --size 128 --lr 3e-4 --no-pretrained --output results/smoke
python train.py --csv samples/grades.csv --images samples/grades --epochs 8 --size 128 --lr 3e-4 --no-pretrained --output results/smoke_grades

# real data (GPU recommended)
python train.py --folder data/chest_xray --backbone resnet18 --epochs 8 --finetune-epochs 4
python train.py --csv data/aptos/train.csv --images data/aptos/train_images --backbone efficientnet_b0 --size 384
python explain.py --images data/chest_xray/test/PNEUMONIA/person1_virus_6.jpeg --checkpoint results/screening_resnet18.pt
```
All metrics are written to `results/metrics_<backbone>.json`, with a confusion-matrix PNG.

## Project structure
```
train.py             training + screening evaluation (threshold tuning, per-grade report)
explain.py           Grad-CAM + occlusion panel
src/csvdata.py       CSV datasets with severity grades, grade-stratified split
src/screening.py     sensitivity/specificity, threshold choice, per-grade flag rate
src/models.py        backbones        src/engine.py   training, metrics, confusion matrix
src/data.py          folder datasets, balanced sampling       src/interpret.py   Grad-CAM, occlusion
```

## Data notes
- **Chest X-Ray Images (Pneumonia)** on Kaggle: paediatric images from one hospital, about 3:1 pneumonia:normal. Results do not transfer to adult or other-hospital images without re-validation.
- **APTOS 2019 Blindness Detection**: retinal photos graded 0–4; images vary a lot in size and lighting, so resize to 384–512 px.
- Never commit patient images to GitHub, even public dataset ones; link the dataset page instead.

## Built with
Python · PyTorch · torchvision · scikit-learn · OpenCV — CSE381 Computer Vision, MSA University
