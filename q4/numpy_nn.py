from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from q4.mnist_data import one_hot_numpy


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class NumpyMLPConfig:
    input_dim: int = 784
    hidden_dim: int = 128
    output_dim: int = 10
    learning_rate: float = 0.1
    epochs: int = 20
    batch_size: int = 64
    seed: int = 42


class NumpyMLP1Hidden:
    """
    1-hidden layer MLP with sigmoid activations.
    Trained with MSE and SGD; gradients are computed manually.
    """

    def __init__(self, cfg: NumpyMLPConfig) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)

        self.w1 = (rng.normal(0.0, 1.0, size=(cfg.input_dim, cfg.hidden_dim)).astype(np.float32)
                   * np.sqrt(1.0 / cfg.input_dim))
        self.b1 = np.zeros((1, cfg.hidden_dim), dtype=np.float32)
        self.w2 = (rng.normal(0.0, 1.0, size=(cfg.hidden_dim, cfg.output_dim)).astype(np.float32)
                   * np.sqrt(1.0 / cfg.hidden_dim))
        self.b2 = np.zeros((1, cfg.output_dim), dtype=np.float32)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z1 = x @ self.w1 + self.b1
        a1 = sigmoid(z1)
        z2 = a1 @ self.w2 + self.b2
        y_hat = sigmoid(z2)
        return a1, y_hat

    @staticmethod
    def mse(y_hat: np.ndarray, y_true: np.ndarray) -> float:
        return float(np.mean((y_hat - y_true) ** 2))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        _, y_hat = self.forward(x)
        return y_hat

    def predict(self, x: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(x)
        return np.argmax(proba, axis=1)

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        pred = self.predict(x)
        return float(np.mean(pred == y))

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, list[float]]:
        lr = self.cfg.learning_rate
        batch_size = self.cfg.batch_size
        n = x_train.shape[0]
        y_train_oh = one_hot_numpy(y_train, num_classes=self.cfg.output_dim)
        y_val_oh = one_hot_numpy(y_val, num_classes=self.cfg.output_dim)

        rng = np.random.default_rng(self.cfg.seed)
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        for epoch in range(1, self.cfg.epochs + 1):
            perm = rng.permutation(n)
            x_train_shuffled = x_train[perm]
            y_train_shuffled = y_train_oh[perm]

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                x_b = x_train_shuffled[start:end]
                y_b = y_train_shuffled[start:end]
                m = x_b.shape[0]

                # Forward
                a1, y_hat = self.forward(x_b)

                # dLoss/dy_hat for MSE mean over all elements.
                d_y_hat = (2.0 / (m * self.cfg.output_dim)) * (y_hat - y_b)
                d_z2 = d_y_hat * (y_hat * (1.0 - y_hat))

                grad_w2 = a1.T @ d_z2
                grad_b2 = np.sum(d_z2, axis=0, keepdims=True)

                d_a1 = d_z2 @ self.w2.T
                d_z1 = d_a1 * (a1 * (1.0 - a1))
                grad_w1 = x_b.T @ d_z1
                grad_b1 = np.sum(d_z1, axis=0, keepdims=True)

                # SGD update
                self.w2 -= lr * grad_w2.astype(np.float32)
                self.b2 -= lr * grad_b2.astype(np.float32)
                self.w1 -= lr * grad_w1.astype(np.float32)
                self.b1 -= lr * grad_b1.astype(np.float32)

            # Epoch metrics
            train_pred = self.predict_proba(x_train)
            val_pred = self.predict_proba(x_val)
            train_loss = self.mse(train_pred, y_train_oh)
            val_loss = self.mse(val_pred, y_val_oh)
            train_acc = self.accuracy(x_train, y_train)
            val_acc = self.accuracy(x_val, y_val)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            print(
                f"[NumPy-MLP][Epoch {epoch:03d}] "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}"
            )

        return history

    def save_npz(self, out_path: str) -> None:
        np.savez(
            out_path,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            cfg=np.array(
                [
                    self.cfg.input_dim,
                    self.cfg.hidden_dim,
                    self.cfg.output_dim,
                    self.cfg.learning_rate,
                    self.cfg.epochs,
                    self.cfg.batch_size,
                    self.cfg.seed,
                ],
                dtype=np.float32,
            ),
        )

