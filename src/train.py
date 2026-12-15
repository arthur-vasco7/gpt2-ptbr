import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.model import build_model


class GPTDataset(Dataset):
    def __init__(self, token_ids: np.ndarray, max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int):
        return self.input_ids[idx], self.target_ids[idx]


def calc_loss_batch(input_batch, target_batch, model, device, use_amp: bool):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        logits = model(input_batch)
        loss = F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss


@torch.no_grad()
def evaluate_model(model, train_loader, val_loader, device, eval_iter: int, use_amp: bool):
    model.eval()
    losses = {}
    for split, loader in [("train", train_loader), ("val", val_loader)]:
        total_loss = 0.0
        num_batches = min(eval_iter, len(loader))
        for i, (x, y) in enumerate(loader):
            if i >= num_batches:
                break
            total_loss += calc_loss_batch(x, y, model, device, use_amp).item()
        losses[split] = total_loss / max(num_batches, 1)
    model.train()
    return losses["train"], losses["val"]


def train(cfg: dict):
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and cfg["training"].get("mixed_precision") == "fp16"

    train_ids = np.load(cfg["data"]["train_tokens_file"])
    val_ids = np.load(cfg["data"]["val_tokens_file"])

    ctx_len = cfg["model"]["context_length"]
    stride = cfg["data"]["stride"]
    batch_size = cfg["training"]["batch_size"]

    train_loader = DataLoader(
        GPTDataset(train_ids, ctx_len, stride),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        GPTDataset(val_ids, ctx_len, stride),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = build_model(cfg["model"]).to(device)
    t_cfg = cfg["training"]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t_cfg["peak_lr"],
        weight_decay=t_cfg["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_steps = len(train_loader) * t_cfg["n_epochs"]
    warmup_steps = int(total_steps * t_cfg["warmup_ratio"])
    peak_lr = t_cfg["peak_lr"]
    min_lr = t_cfg["min_lr"]
    initial_lr = t_cfg["initial_lr"]

    global_step = 0
    tokens_seen = 0
    start_time = time.time()

    for epoch in range(t_cfg["n_epochs"]):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad(set_to_none=True)

            # Warmup linear + Cosine Decay
            if global_step < warmup_steps:
                lr = initial_lr + (peak_lr - initial_lr) * (global_step / max(warmup_steps, 1))
            else:
                progress = (global_step - warmup_steps) / max(total_steps - warmup_steps, 1)
                lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            loss = calc_loss_batch(input_batch, target_batch, model, device, use_amp)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=t_cfg["grad_clip_max_norm"])
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            tokens_seen += input_batch.numel()

            if global_step % t_cfg["eval_freq"] == 0 or global_step == total_steps:
                tr_loss, va_loss = evaluate_model(
                    model, train_loader, val_loader, device, t_cfg["eval_iter"], use_amp
                )
                elapsed = time.time() - start_time
                tok_s = tokens_seen / max(elapsed, 1e-6)
                print(
                    f"Ep {epoch+1} | Step {global_step:04d}/{total_steps} | "
                    f"Train Loss {tr_loss:.4f} | Val Loss {va_loss:.4f} | "
                    f"PPL {math.exp(va_loss):.2f} | {tok_s:,.0f} tok/s"
                )

    ckpt_path = Path(t_cfg["checkpoint_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg,
            "global_step": global_step,
            "tokens_seen": tokens_seen,
        },
        ckpt_path,
    )
    print(f"Checkpoint salvo em: {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treinamento GPT-2 PT-BR (FP16/FP32)")
    parser.add_argument("--config", type=str, required=True, help="Caminho para configs/*.json")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    train(config)