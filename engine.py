"""Training / prediction loops and the optimizer."""
from __future__ import annotations

from torch.amp import autocast
from torch.optim import AdamW
from tqdm import tqdm
import torch

# Train / evaluate

def to_dev(batch, device):
    return (batch["image"].to(device, non_blocking=True),
            batch["input_ids"].to(device, non_blocking=True),
            batch["attention_mask"].to(device, non_blocking=True),
            batch["grounding"].to(device, non_blocking=True),
            batch["label"].to(device, non_blocking=True))


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp, accum, desc):
    model.train()
    total, n = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    bar = tqdm(loader, desc=desc)
    for step, batch in enumerate(bar):
        img, ids, mask, grd, y = to_dev(batch, device)
        with autocast(device_type="cuda", enabled=use_amp):
            loss = criterion(model(img, ids, mask, grd).float(), y) / accum
        scaler.scale(loss).backward()
        if (step + 1) % accum == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total += loss.item() * accum
        n += 1
        bar.set_postfix(loss=f"{total / n:.4f}")
    return total / max(n, 1)


@torch.no_grad()
def predict(model, loader, criterion, device, use_amp, desc):
    model.eval()
    probs, labels, idxs, total = [], [], [], 0.0
    for batch in tqdm(loader, desc=desc):
        img, ids, mask, grd, y = to_dev(batch, device)
        with autocast(device_type="cuda", enabled=use_amp):
            logits = model(img, ids, mask, grd).float()
        total += criterion(logits, y).item()
        probs.append(torch.sigmoid(logits).cpu())
        labels.append(y.cpu())
        idxs.append(batch["idx"])
    return (total / max(len(loader), 1), torch.cat(probs).numpy(), torch.cat(labels).numpy(),
            torch.cat(idxs).numpy())


def make_optimizer(model, args, bert_trainable):
    enc = {id(p) for name in ("image_encoder", "text_encoder") if hasattr(model, name)
           for p in getattr(model, name).parameters()}
    groups = [{"params": [p for p in model.parameters() if id(p) not in enc], "lr": args.lr_head}]
    if hasattr(model, "image_encoder"):
        groups.append({"params": list(model.image_encoder.parameters()), "lr": args.lr_image})
    if bert_trainable:
        groups.append({"params": list(model.text_encoder.parameters()), "lr": args.lr_bert})
    return AdamW(groups, weight_decay=0.01)


