from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def one_hot_torch(y: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    return F.one_hot(y, num_classes=num_classes).float()


class Autoencoder1Hidden(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.encoder(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        # Linear output (no activation), as requested in the assignment.
        out = self.decoder(z)
        return out


class MLP3LayerSigmoid(nn.Module):
    """
    3-layer MLP: input->h1->h2->output with sigmoid in all layers.
    """

    def __init__(self, input_dim: int = 784, h1: int = 256, h2: int = 128, output_dim: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, output_dim)
        # Xavier initialisation to prevent sigmoid saturation.
        for m in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.sigmoid(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x


class LeNetMNISTSigmoid(nn.Module):
    """
    LeNet-style model adapted for MNIST, using sigmoid at each stage.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        # Xavier initialisation to prevent sigmoid saturation.
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.sigmoid(self.conv1(x))
        x = self.pool(x)
        x = torch.sigmoid(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = torch.sigmoid(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x


def evaluate_autoencoder(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    flatten_input: bool = True,
) -> float:
    criterion = nn.MSELoss()
    model.eval()
    running_loss = 0.0
    count = 0

    with torch.no_grad():
        for x, _ in data_loader:
            x = x.to(device)
            if flatten_input:
                x = x.view(x.size(0), -1)
            recon = model(x)
            loss = criterion(recon, x)
            running_loss += float(loss.item()) * x.size(0)
            count += x.size(0)
    return running_loss / max(1, count)


def train_autoencoder(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    flatten_input: bool = True,
    momentum: float = 0.0,
    checkpoint_path: str | Path | None = None,
) -> dict[str, list[float]]:
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        count = 0

        for x, _ in train_loader:
            x = x.to(device)
            if flatten_input:
                x = x.view(x.size(0), -1)

            optimizer.zero_grad()
            recon = model(x)
            loss = criterion(recon, x)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * x.size(0)
            count += x.size(0)

        train_loss = running_loss / max(1, count)
        val_loss = evaluate_autoencoder(
            model=model,
            data_loader=val_loader,
            device=device,
            flatten_input=flatten_input,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"[AutoEncoder][Epoch {epoch:03d}] train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            if checkpoint_path is not None:
                path = Path(checkpoint_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), path)

    return history


def evaluate_classifier_mse(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    flatten_input: bool = True,
) -> tuple[float, float]:
    criterion = nn.MSELoss()
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            if flatten_input:
                x = x.view(x.size(0), -1)

            out = model(x)
            y_oh = one_hot_torch(y, num_classes=10).to(device)
            loss = criterion(out, y_oh)

            total_loss += float(loss.item()) * x.size(0)
            total += x.size(0)
            correct += int((out.argmax(dim=1) == y).sum().item())

    avg_loss = total_loss / max(1, total)
    acc = correct / max(1, total)
    return avg_loss, acc


def train_classifier_mse(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    flatten_input: bool = True,
    momentum: float = 0.0,
    checkpoint_dir: str | Path | None = None,
    tag: str = "model",
) -> dict[str, Any]:
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_epoch_val_loss = 1
    best_epoch_val_acc = 1

    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        correct = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            if flatten_input:
                x = x.view(x.size(0), -1)

            optimizer.zero_grad()
            out = model(x)
            y_oh = one_hot_torch(y, num_classes=10).to(device)
            loss = criterion(out, y_oh)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * x.size(0)
            total += x.size(0)
            correct += int((out.argmax(dim=1) == y).sum().item())

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        val_loss, val_acc = evaluate_classifier_mse(
            model=model,
            data_loader=val_loader,
            device=device,
            flatten_input=flatten_input,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"[{tag}][Epoch {epoch:03d}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch_val_loss = epoch
            if ckpt_dir is not None:
                torch.save(model.state_dict(), ckpt_dir / f"{tag}_best_val_loss.pt")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch_val_acc = epoch
            if ckpt_dir is not None:
                torch.save(model.state_dict(), ckpt_dir / f"{tag}_best_val_acc.pt")

    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "best_epoch_val_loss": best_epoch_val_loss,
        "best_epoch_val_acc": best_epoch_val_acc,
    }


def encode_loader_features(
    encoder_model: Autoencoder1Hidden,
    data_loader: DataLoader,
    device: torch.device,
    flatten_input: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoder_model.eval()
    feats: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            if flatten_input:
                x = x.view(x.size(0), -1)
            z = encoder_model.encode(x)
            feats.append(z.cpu())
            labels.append(y.cpu())

    x_feat = torch.cat(feats, dim=0)
    y_all = torch.cat(labels, dim=0)
    return x_feat, y_all


def build_feature_loader(
    x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool
) -> DataLoader:
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def pretrain_stacked_autoencoders(
    train_loader: DataLoader,
    val_loader: DataLoader,
    h1: int,
    h2: int,
    epochs_each: int,
    lr: float,
    device: torch.device,
    momentum: float = 0.0,
    checkpoint_dir: str | Path | None = None,
) -> dict[str, Any]:
    # AE-1: 784 -> h1 -> 784
    ae1 = Autoencoder1Hidden(input_dim=784, hidden_dim=h1).to(device)
    hist_ae1 = train_autoencoder(
        model=ae1,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs_each,
        lr=lr,
        device=device,
        flatten_input=True,
        momentum=momentum,
        checkpoint_path=(Path(checkpoint_dir) / "ae1_best.pt" if checkpoint_dir else None),
    )

    # Build encoded features from AE-1 and train AE-2: h1 -> h2 -> h1
    x_train_h1, y_train = encode_loader_features(ae1, train_loader, device=device, flatten_input=True)
    x_val_h1, y_val = encode_loader_features(ae1, val_loader, device=device, flatten_input=True)
    train_h1_loader = build_feature_loader(x_train_h1, y_train, batch_size=train_loader.batch_size, shuffle=True)
    val_h1_loader = build_feature_loader(x_val_h1, y_val, batch_size=val_loader.batch_size, shuffle=False)

    ae2 = Autoencoder1Hidden(input_dim=h1, hidden_dim=h2).to(device)
    hist_ae2 = train_autoencoder(
        model=ae2,
        train_loader=train_h1_loader,
        val_loader=val_h1_loader,
        epochs=epochs_each,
        lr=lr,
        device=device,
        flatten_input=False,
        momentum=momentum,
        checkpoint_path=(Path(checkpoint_dir) / "ae2_best.pt" if checkpoint_dir else None),
    )

    return {"ae1": ae1, "ae2": ae2, "hist_ae1": hist_ae1, "hist_ae2": hist_ae2}

