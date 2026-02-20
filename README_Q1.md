# Assignment 1 - Question 1 (Face LBP + KNN/SVM + Detection)

This folder contains a complete implementation for Question 1:

1. LBP from scratch + CSV generation (`train.csv`, `val.csv`, `test.csv`)
2. KNN (from scratch) and OvR-SVM (tuned on validation) for face dataset classification
3. Binary face vs non-face SVM training
4. Sliding-window face detection using trained binary SVM
5. PCA and t-SNE scatter plots for LBP features

## 1) Install dependencies

```bash
cd /Users/hardiksharma/Downloads/ass2_acv
python3 -m pip install -r requirements.txt
```

## 2) Dataset formats

### A) Face multiclass dataset (for parts I, II, V)

Use any face dataset split in this structure:

```text
data/q1_face/
  train/
    class_1/*.jpg
    class_2/*.jpg
    ...
  val/
    class_1/*.jpg
    class_2/*.jpg
    ...
  test/
    class_1/*.jpg
    class_2/*.jpg
    ...
```

### B) Face vs non-face dataset (for parts III, IV)

```text
data/q1_binary/
  train/
    face/*.jpg
    non_face/*.jpg
  val/
    face/*.jpg
    non_face/*.jpg
  test/
    face/*.jpg
    non_face/*.jpg
```

Keep face and non-face counts similar (or use `--balance-train` in command below).

## 3) Run Part I: Generate LBP CSVs

```bash
python3 -m q1.run_q1_pipeline extract_csv \
  --dataset-root data/q1_face \
  --output-dir outputs/q1/features \
  --image-size 64 64
```

This creates:
- `outputs/q1/features/train.csv`
- `outputs/q1/features/val.csv`
- `outputs/q1/features/test.csv`

## 4) Run Part II: KNN + OvR-SVM and report test accuracy

```bash
python3 -m q1.run_q1_pipeline classify_multiclass \
  --train-csv outputs/q1/features/train.csv \
  --val-csv outputs/q1/features/val.csv \
  --test-csv outputs/q1/features/test.csv \
  --output-dir outputs/q1/multiclass
```

Outputs:
- best validation hyperparameters and test accuracy in terminal
- `outputs/q1/multiclass/multiclass_results.json`
- saved models in `outputs/q1/multiclass/`

## 5) Run Part III: Train binary face vs non-face SVM

```bash
python3 -m q1.run_q1_pipeline train_binary \
  --dataset-root data/q1_binary \
  --face-label face \
  --nonface-label non_face \
  --image-size 64 64 \
  --balance-train \
  --output-dir outputs/q1/binary
```

Outputs:
- `outputs/q1/binary/binary_face_nonface_svm.joblib`
- `outputs/q1/binary/binary_results.json`

## 6) Run Part IV: Sliding-window detection on multi-face images

```bash
python3 -m q1.run_q1_pipeline detect \
  --model-path outputs/q1/binary/binary_face_nonface_svm.joblib \
  --input data/q1_detect_images \
  --output-dir outputs/q1/detections \
  --step 8 \
  --pyramid-scale 1.25 \
  --threshold 0.0 \
  --nms-iou 0.3
```

Input can be a single image path or a folder of images.
Detected output images are saved in `outputs/q1/detections/`.

## 7) Run Part V: PCA + t-SNE scatter

```bash
python3 -m q1.run_q1_pipeline plot \
  --csv-path outputs/q1/features/train.csv \
  --output-dir outputs/q1/plots \
  --prefix train_lbp
```

Outputs:
- `outputs/q1/plots/train_lbp_pca.png`
- `outputs/q1/plots/train_lbp_tsne.png`

