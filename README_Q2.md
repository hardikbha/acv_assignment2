# Assignment 1 - Question 2 (Human Detection with HOG)

Implements all Q2 parts:

1. HOG descriptor from scratch + Train/Val/Test CSV creation
2. KNN (from scratch) and OvR-SVM tuning/evaluation
3. Binary SVM for human vs non-human
4. Sliding-window person detection
5. PCA and t-SNE scatter plots

## Dataset structure

### A) Multiclass person dataset (for Part I, II, V)

```text
data/q2_person/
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

### B) Binary human vs non-human dataset (for Part III, IV)

```text
data/q2_binary/
  train/
    human/*.jpg
    non_human/*.jpg
  val/
    human/*.jpg
    non_human/*.jpg
  test/
    human/*.jpg
    non_human/*.jpg
```

## Run commands

### Part I: HOG CSV generation

```bash
python3 -m q2.run_q2_pipeline extract_csv \
  --dataset-root data/q2_person \
  --output-dir outputs/q2/features \
  --image-size 64 128 \
  --cell-size 8 \
  --block-size 2 \
  --num-bins 9
```

### Part II: KNN and OvR-SVM classification

```bash
python3 -m q2.run_q2_pipeline classify_multiclass \
  --train-csv outputs/q2/features/train.csv \
  --val-csv outputs/q2/features/val.csv \
  --test-csv outputs/q2/features/test.csv \
  --output-dir outputs/q2/multiclass
```

### Part III: Binary human vs non-human SVM

```bash
python3 -m q2.run_q2_pipeline train_binary \
  --dataset-root data/q2_binary \
  --human-label human \
  --nonhuman-label non_human \
  --image-size 64 128 \
  --cell-size 8 \
  --block-size 2 \
  --num-bins 9 \
  --balance-train \
  --output-dir outputs/q2/binary
```

### Part IV: Sliding-window person detection

```bash
python3 -m q2.run_q2_pipeline detect \
  --model-path outputs/q2/binary/binary_human_nonhuman_svm.joblib \
  --input data/q2_detect_images \
  --output-dir outputs/q2/detections \
  --step 8 \
  --pyramid-scale 1.2 \
  --threshold 0.0 \
  --nms-iou 0.3
```

### Part V: PCA + t-SNE plots

```bash
python3 -m q2.run_q2_pipeline plot \
  --csv-path outputs/q2/features/train.csv \
  --output-dir outputs/q2/plots \
  --prefix train_hog
```

