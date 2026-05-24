"""Training loop with early stopping, AdamW, and cosine scheduling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.losses import total_geoais_loss
from src.utils.io import save_csv
from src.utils.seed import seed_everything


class Trainer:
    """Fit a GeoAIS-style PyTorch model."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        cfg: dict[str, Any],
        checkpoint_path: str | Path,
        log_path: str | Path,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.cfg = cfg
        self.checkpoint_path = Path(checkpoint_path)
        self.log_path = Path(log_path)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(cfg.get("learning_rate", 1e-3)),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, int(cfg.get("epochs", 3))))
        self.logs: list[dict[str, float]] = []

    def train_one_epoch(self) -> float:
        """Train for one epoch and return mean loss."""
        self.model.train()
        losses: list[float] = []
        loss_cfg = self.cfg.get("loss", {})
        for batch in self.train_loader:
            tensor_batch = {k: v.to(self.device) for k, v in batch.items() if torch.is_tensor(v)}
            pred = self.model(tensor_batch)
            loss = total_geoais_loss(
                pred,
                tensor_batch["target"],
                self.model,
                lambda_dir=float(loss_cfg.get("lambda_dir", 0.05)),
                lambda_l2=float(loss_cfg.get("lambda_l2", 1e-5)),
                use_gaussian=bool(self.cfg.get("model", {}).get("output_log_var", False)),
            )
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            losses.append(float(loss.detach().cpu()))
        return float(sum(losses) / max(1, len(losses)))

    @torch.no_grad()
    def validate(self) -> float:
        """Validate and return mean loss."""
        self.model.eval()
        losses: list[float] = []
        loss_cfg = self.cfg.get("loss", {})
        for batch in self.val_loader:
            tensor_batch = {k: v.to(self.device) for k, v in batch.items() if torch.is_tensor(v)}
            pred = self.model(tensor_batch)
            loss = total_geoais_loss(
                pred,
                tensor_batch["target"],
                self.model,
                lambda_dir=float(loss_cfg.get("lambda_dir", 0.05)),
                lambda_l2=float(loss_cfg.get("lambda_l2", 1e-5)),
                use_gaussian=bool(self.cfg.get("model", {}).get("output_log_var", False)),
            )
            losses.append(float(loss.detach().cpu()))
        return float(sum(losses) / max(1, len(losses)))

    def fit(self, epochs: int | None = None, patience: int = 8, show_progress: bool = True) -> pd.DataFrame:
        """Train until completion or early stopping and save the best checkpoint."""
        seed_everything(int(self.cfg.get("seed", 2026)))
        epochs = int(epochs or self.cfg.get("epochs", 3))
        best_val = float("inf")
        bad_epochs = 0
        iterator = range(1, epochs + 1)
        if show_progress:
            iterator = tqdm(iterator, desc="training", leave=False)
        for epoch in iterator:
            train_loss = self.train_one_epoch()
            val_loss = self.validate()
            self.scheduler.step()
            lr = float(self.optimizer.param_groups[0]["lr"])
            self.logs.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss, "lr": lr})
            if val_loss < best_val:
                best_val = val_loss
                bad_epochs = 0
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": self.model.state_dict(), "cfg": self.cfg, "val_loss": best_val}, self.checkpoint_path)
            else:
                bad_epochs += 1
            if bad_epochs >= patience:
                break
        log_df = pd.DataFrame(self.logs)
        save_csv(log_df, self.log_path)
        if self.checkpoint_path.exists():
            state = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(state["model"])
        return log_df
