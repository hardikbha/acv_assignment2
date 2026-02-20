# Assignment 1 - Question 5 (CIFAR10)

Implemented in `q5/run_q5_pipeline.py`.

## Coverage

1. 3-CONV + 1-FC CNN in PyTorch (with tunable filters, activation, pooling, BN, augmentation, optimization)
2. AlexNet, VGG16, GoogLeNet, ResNet152, EfficientNet-b1 from scratch on CIFAR10
3. Hyperparameter tuning support for both custom CNN and model zoo
4. Train/val curve generation and overfitting-aware best model selection report
5. Comparison figures for train metrics and validation metrics

## Run full Q5 pipeline

```bash
python3 -m q5.run_q5_pipeline full_pipeline \
  --data-root data/cifar10 \
  --output-root outputs/q5 \
  --augment \
  --batch-size 128 \
  --val-size 5000
```

## Run only Part I (custom 3-CONV model)

### Single config training

```bash
python3 -m q5.run_q5_pipeline train_smallcnn \
  --data-root data/cifar10 \
  --output-dir outputs/q5/part1_smallcnn \
  --augment \
  --batch-norm \
  --activation relu \
  --pooling max \
  --epochs 30
```

### Hyperparameter tuning

```bash
python3 -m q5.run_q5_pipeline tune_smallcnn \
  --data-root data/cifar10 \
  --output-dir outputs/q5/part1_smallcnn_tuning \
  --augment \
  --lr-list 0.05,0.01 \
  --weight-decay-list 0.0005,0.0001 \
  --activation-list relu,gelu \
  --pooling-list max,avg \
  --batch-norm-list true,false \
  --dropout-list 0.3,0.5 \
  --epochs 20 \
  --max-trials 8
```

## Run Part II + IX (model zoo training + comparison)

```bash
python3 -m q5.run_q5_pipeline train_model_zoo \
  --data-root data/cifar10 \
  --output-dir outputs/q5/part2_model_zoo \
  --augment \
  --models alexnet,vgg16,googlenet,resnet152,efficientnet_b1 \
  --lr-list 0.05,0.01 \
  --weight-decay-list 0.0005,0.0001 \
  --epochs 20 \
  --max-trials 4
```

## Key outputs

- `outputs/q5/*/history.json`: per-model metrics and best epochs
- `outputs/q5/*/curves.png`: per-model train loss + val loss + val acc figure
- `outputs/q5/part2_model_zoo/comparison/comparison_train.png`: train metric comparison
- `outputs/q5/part2_model_zoo/comparison/comparison_val.png`: validation metric comparison
- `outputs/q5/part2_model_zoo/comparison/best_model_selection.json`: final best model choice

