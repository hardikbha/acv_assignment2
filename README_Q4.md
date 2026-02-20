# Assignment 1 - Question 4 (MNIST)

Implemented parts I to VIII in `q4/run_q4_pipeline.py`.

## What is covered

1. NumPy 1-hidden MLP with sigmoid + MSE + SGD + manual gradients
2. PyTorch 1-hidden autoencoder (tanh hidden, linear output)
3. PyTorch 3-layer sigmoid MLP with MSE + SGD + autograd
4. Stacked autoencoder pretraining for first 2 layers + fine-tuning
5. LeNet implementation
6. Curves with train loss, validation loss, validation accuracy
7. Best weight selection based on curves (saved as JSON)
8. Automatic justification when val-loss minimum epoch differs from val-acc maximum epoch

## Run full Q4 pipeline

```bash
python3 -m q4.run_q4_pipeline full_pipeline \
  --data-root data/mnist \
  --output-root outputs/q4 \
  --batch-size 128 \
  --val-size 5000 \
  --seed 42
```

## Run parts independently

### Part I

```bash
python3 -m q4.run_q4_pipeline train_numpy_mlp \
  --data-root data/mnist \
  --output-dir outputs/q4/part1_numpy
```

### Part II

```bash
python3 -m q4.run_q4_pipeline train_autoencoder \
  --data-root data/mnist \
  --output-dir outputs/q4/part2_autoencoder
```

### Part III

```bash
python3 -m q4.run_q4_pipeline train_mlp_baseline \
  --data-root data/mnist \
  --output-dir outputs/q4/part3_baseline_mlp
```

### Part IV

```bash
python3 -m q4.run_q4_pipeline train_mlp_pretrained \
  --data-root data/mnist \
  --output-dir outputs/q4/part4_pretrained_mlp \
  --baseline-history-json outputs/q4/part3_baseline_mlp/history.json
```

### Part V

```bash
python3 -m q4.run_q4_pipeline train_lenet \
  --data-root data/mnist \
  --output-dir outputs/q4/part5_lenet
```

### Part VI/VII/VIII compare + select best

```bash
python3 -m q4.run_q4_pipeline compare_models \
  --baseline-history-json outputs/q4/part3_baseline_mlp/history.json \
  --pretrained-history-json outputs/q4/part4_pretrained_mlp/history.json \
  --lenet-history-json outputs/q4/part5_lenet/history.json \
  --output-dir outputs/q4/comparison
```

## Important outputs

- `outputs/q4/*/curves.png`: required curve figures
- `outputs/q4/*/history.json`: metrics and best epochs
- `outputs/q4/*/weight_selection.json`: loss-vs-accuracy weight choice analysis
- `outputs/q4/comparison/best_model_selection.json`: best overall model selection

