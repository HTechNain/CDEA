"""
CDEA-V: sentence-level image verifier with counterfactual twins.
Run via main.py:  python main.py --mode cdeav ...

Per report:
  1. split into sentences; each side/grade sentence also gets a flipped twin
     (left<->right, small<->large)
  2. BioViL-T image encoder -> 14x14 region tokens; BioViL-T text encoder
     (CXR-BERT) -> sentence tokens; 2 cross-attention layers: sentence -> regions
  3. per sentence: support score (does the image back it?)
     laterality / severity logit from [written, twin, difference, support gap]
     ("consistency distance"); fabrication logit from [written, support]
  4. report = smooth max over sentences for those three; missing comes from an
     omission head: image-predicted CheXpert findings vs findings the report claims
Losses: report BCE (+ product of experts with the frozen text-only model when
--bias_ckpt is given), sentence BCE on the edited sentence, margin ranking
written-vs-twin support, CheXpert BCE on the image findings.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

import main as M
from cdeav_text import FINDINGS, claimed, edited_indices, grade_twin, side_twin, split_sentences

TYPE_CODE = {"laterality": 1, "severity": 2, "fabrication": 3}     # sentence label codes; 0 = clean, -1 = unknown


def load_chexpert(path):
    """{study_id: (labels[13], mask[13])}; uncertain (-1) is masked out."""
    if not path or not Path(path).exists():
        print(f"  WARNING: no CheXpert file at {path}; omission head trains without image labels")
        return {}
    df = pd.read_csv(path)
    sid = df["study_id"].astype(str).str.strip()
    df["sid"] = sid.where(sid.str.startswith("s"), "s" + sid)
    out = {}
    for row in df[["sid"] + FINDINGS].itertuples(index=False):
        vals = np.array(row[1:], dtype=float)
        out[row[0]] = ((vals == 1).astype(np.float32), (vals != -1).astype(np.float32))
    return out


class VDataset(Dataset):
    def __init__(self, csv_path, image_index, chex, max_sents=24, limit=None, name=None):
        self.df = pd.read_csv(csv_path)
        if limit:   # same sampling as main.CDEADataset so bias logits line up
            self.df = self.df.sample(n=min(limit, len(self.df)), random_state=0).reset_index(drop=True)
        self.df["image_id"] = self.df["image_id"].astype(str)
        self.name = name or Path(csv_path).name
        self.load_ids = self.df.image_id.tolist()          # replaced by --shuffle_test_images
        missing = [i for i in set(self.load_ids) if i not in image_index]
        if missing:
            raise FileNotFoundError(f"{len(missing):,} image_ids in {csv_path} have no image, e.g. {missing[:3]}")
        self.image_index, self.chex = image_index, chex
        self.bias = None
        full = pd.read_csv(csv_path)                       # originals from the whole file, not the sample
        orig = {str(i): t for i, t, c in zip(full.image_id, full.text, full.consistent) if c == 1}
        self.items, known = [], 0
        for r in self.df.itertuples(index=False):
            sents = split_sentences(r.text, max_sents)
            label = next(c for c in M.ALL_LABELS if getattr(r, c) == 1)
            codes = [0] * len(sents)
            if label in TYPE_CODE:
                o = orig.get(r.image_id)
                if o is None:
                    codes = [-1] * len(sents)
                else:
                    known += 1
                    for i in edited_indices(sents, split_sentences(o, max_sents)):
                        codes[i] = TYPE_CODE[label]
            lab, msk = chex.get(r.image_id, (np.zeros(13, np.float32), np.zeros(13, np.float32)))
            self.items.append(dict(sents=sents, side=[side_twin(s) for s in sents],
                                   grade=[grade_twin(s) for s in sents], codes=codes,
                                   y=[float(getattr(r, c)) for c in M.ERRORS], chex=lab, chex_mask=msk,
                                   claimed=claimed(r.text)))
        n_err = sum(1 for it in self.items if any(c != 0 for c in it["codes"]) or it["y"][3] == 1)
        print(f"  {self.name}: {len(self.df):,} rows, {sum(len(i['sents']) for i in self.items):,} sentences; "
              f"edited sentence located for {known:,} lat/sev/fab rows; {n_err:,} error rows")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = dict(self.items[i])
        it["image"] = M.BIOVIL_TF(Image.open(self.image_index[self.load_ids[i]]).convert("L"))
        it["bias"] = self.bias[i] if self.bias is not None else np.zeros(4, np.float32)
        it["idx"] = i
        return it


def make_collate(tok, sent_len):
    def collate(batch):
        flat, rep, codes, n_side, n_grade = [], [], [], [], []
        for b, it in enumerate(batch):
            flat += it["sents"]
            rep += [b] * len(it["sents"])
            codes += it["codes"]
        side_ix, grade_ix = [-1] * len(flat), [-1] * len(flat)
        k = 0
        for b, it in enumerate(batch):
            for s, g in zip(it["side"], it["grade"]):
                if s is not None:
                    side_ix[k] = len(flat)
                    flat.append(s)
                    rep.append(b)
                if g is not None:
                    grade_ix[k] = len(flat)
                    flat.append(g)
                    rep.append(b)
                k += 1
        enc = tok(flat, padding="longest", truncation=True, max_length=sent_len, return_tensors="pt")
        t = lambda key: torch.tensor(np.stack([it[key] for it in batch]), dtype=torch.float32)  # noqa: E731
        return dict(image=torch.stack([it["image"] for it in batch]), input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"], rep=torch.tensor(rep),
                    n_written=torch.tensor(len(codes)), codes=torch.tensor(codes),
                    side_ix=torch.tensor(side_ix), grade_ix=torch.tensor(grade_ix),
                    y=t("y"), chex=t("chex"), chex_mask=t("chex_mask"), claimed=t("claimed"),
                    bias=t("bias"), idx=torch.tensor([it["idx"] for it in batch]))
    return collate


class CDEAV(nn.Module):
    def __init__(self, text_encoder, dropout=0.3):
        super().__init__()
        from health_multimodal.image.model.pretrained import get_biovil_t_image_encoder
        self.text_encoder = text_encoder
        self.image_encoder = get_biovil_t_image_encoder()
        h = text_encoder.config.hidden_size
        self.image_projection = nn.Linear(self.image_encoder.feature_size, h)
        self.patch_pos = nn.Parameter(torch.randn(1, 196, h) * 0.02)
        self.fusion = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(h, 8, 4 * h, dropout=0.1, batch_first=True), num_layers=2)
        mlp = lambda i: nn.Sequential(nn.Linear(i, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 1))  # noqa: E731
        self.support_head = mlp(h)
        self.lat_head, self.sev_head = mlp(3 * h + 1), mlp(3 * h + 1)
        self.fab_head = mlp(h + 1)
        self.find_head = nn.Linear(h, len(FINDINGS))
        self.miss_head = nn.Sequential(nn.Linear(3 * len(FINDINGS), 64), nn.GELU(), nn.Linear(64, 1))
        self.use_image = True

    def train(self, mode=True):
        super().train(mode)
        for m in self.image_encoder.modules():      # batch of 4: keep pretrained BatchNorm statistics
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self

    def unfreeze_bert(self):
        for p in self.text_encoder.parameters():
            p.requires_grad = True

    def forward(self, b):
        patches = self.image_encoder(b["image"]).patch_embeddings              # (B, C, 14, 14)
        patches = self.image_projection(patches.flatten(2).transpose(1, 2))
        patches = patches + self.patch_pos[:, :patches.shape[1]]
        # .bert = the encoder inside CXR-BERT; skips its 30k-word MLM head (same last hidden state)
        tokens = self.text_encoder.bert(input_ids=b["input_ids"],
                                        attention_mask=b["attention_mask"]).last_hidden_state
        fused = self.fusion(tokens, patches.index_select(0, b["rep"]),
                            tgt_key_padding_mask=b["attention_mask"] == 0)
        z = fused[:, 0]
        sup = self.support_head(z).squeeze(-1)
        n = int(b["n_written"])
        zw, sw = z[:n], sup[:n]

        def pair(head, tix):
            has = tix >= 0
            t = tix.clamp(min=0)
            zt, st = z[t], sup[t]
            logit = head(torch.cat([zw, zt, zw - zt, (sw - st)[:, None]], 1)).squeeze(-1)
            return torch.where(has, logit, torch.full_like(logit, -20.0)), has, st

        lat, has_side, st_side = pair(self.lat_head, b["side_ix"])
        sev, has_grade, st_grade = pair(self.sev_head, b["grade_ix"])
        fab = self.fab_head(torch.cat([zw, sw[:, None]], 1)).squeeze(-1)
        sent = torch.stack([lat, sev, fab], 1)                                  # (n, 3)
        rep = b["rep"][:n]
        agg = torch.stack([torch.logsumexp(sent[rep == i], 0) for i in range(patches.shape[0])])
        find = self.find_head(patches.mean(1))
        p = torch.sigmoid(find)
        miss = self.miss_head(torch.cat([p, b["claimed"], p * (1 - b["claimed"])], 1))
        return dict(report=torch.cat([agg, miss], 1), sent=sent, sw=sw, has_side=has_side, has_grade=has_grade,
                    st_side=st_side, st_grade=st_grade, find=find)


def losses(out, b, args):
    rep = out["report"].float()
    l_rep = F.binary_cross_entropy_with_logits(rep + b["bias"], b["y"])          # product of experts (bias=0 if none)
    codes = b["codes"]
    valid = codes >= 0
    tgt = torch.stack([codes == 1, codes == 2, codes == 3], 1).float()
    mask = torch.stack([valid & out["has_side"], valid & out["has_grade"], valid], 1).float()
    l_sent = (F.binary_cross_entropy_with_logits(out["sent"].float(), tgt, reduction="none") * mask).sum() \
        / mask.sum().clamp(min=1)
    l_rank = rep.new_zeros(())
    for has, st, code in ((out["has_side"], out["st_side"], 1), (out["has_grade"], out["st_grade"], 2)):
        m = has & valid
        if m.any():
            sign = torch.where(codes[m] == code, -1.0, 1.0)      # edited sentence should LOSE to its twin
            l_rank = l_rank + F.margin_ranking_loss(out["sw"][m].float(), st[m].float(), sign, margin=args.margin)
    l_find = (F.binary_cross_entropy_with_logits(out["find"].float(), b["chex"], reduction="none")
              * b["chex_mask"]).sum() / b["chex_mask"].sum().clamp(min=1)
    total = l_rep + args.w_sent * l_sent + args.w_rank * l_rank + args.w_find * l_find
    return total, dict(rep=l_rep.item(), sent=l_sent.item(), rank=float(l_rank), find=l_find.item())


def to_dev(b, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


@torch.no_grad()
def predict(model, loader, device, use_amp, desc):
    model.eval()
    probs, labels, idxs = [], [], []
    hit = {t: [0, 0] for t in TYPE_CODE}                 # attribution: edited sentence ranked first
    for b in tqdm(loader, desc=desc):
        b = to_dev(b, device)
        with autocast(device_type="cuda", enabled=use_amp):
            out = model(b)
        probs.append(torch.sigmoid(out["report"].float()).cpu())
        labels.append(b["y"].cpu())
        idxs.append(b["idx"].cpu())
        n = int(b["n_written"])
        rep, codes, sent = b["rep"][:n], b["codes"], out["sent"].float()
        for i in range(b["y"].shape[0]):
            for t, code in TYPE_CODE.items():
                col = code - 1
                if b["y"][i, col] == 1 and (codes[rep == i] == code).any():
                    top = sent[rep == i, col].argmax()
                    hit[t][0] += int(codes[rep == i][top] == code)
                    hit[t][1] += 1
    attribution = {t: (h / n if n else float("nan")) for t, (h, n) in hit.items()}
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), torch.cat(idxs).numpy(), attribution


def compute_bias(args, path, limit, device):
    """Logits of the frozen text-only model on the training rows (product of experts)."""
    ck = torch.load(args.bias_ckpt, map_location=device, weights_only=False)
    tok = AutoTokenizer.from_pretrained(M.BIOBERT_NAME)
    ds = M.CDEADataset(path, tok, None, None, 512, False, limit, "train (bias)")
    model = M.CDEAModel("text", 0, False, M.BIOBERT_NAME, freeze_bert=False).to(device)
    model.load_state_dict(ck["model_state_dict"])
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=args.workers)
    _, p, _, idx = M.predict(model, dl, nn.BCEWithLogitsLoss(), device, device == "cuda", "Text-only bias")
    p = np.clip(p, 1e-4, 1 - 1e-4)
    out = np.zeros_like(p)
    out[idx] = np.log(p / (1 - p))
    del model
    torch.cuda.empty_cache()
    return out.astype(np.float32)


def run(args, out_dir, tests, device, use_amp):
    from health_multimodal.text.utils import get_biovil_t_bert
    limit = 64 if args.smoke else None
    image_index = M.build_image_index(args.images_dir, args.metadata)
    chex = load_chexpert(args.chexpert)
    tok, text_encoder = get_biovil_t_bert()
    model = CDEAV(text_encoder, args.dropout).to(device)
    for p in model.text_encoder.parameters():
        p.requires_grad = args.bert_unfreeze_epoch == 0

    ds = lambda path, name: VDataset(path, image_index, chex, args.max_sents, limit, name)  # noqa: E731
    train_ds, val_ds = ds(f"{args.data_dir}/train.csv", "train"), ds(f"{args.data_dir}/val.csv", "val")
    test_ds = {tag: ds(path, tag) for tag, path in tests.items()}
    if args.shuffle_test_images:
        rng = np.random.RandomState(0)
        for d in test_ds.values():
            d.load_ids = list(rng.permutation(d.load_ids))
    if args.bias_ckpt and not args.eval_only:
        train_ds.bias = compute_bias(args, f"{args.data_dir}/train.csv", limit, device)
    collate = make_collate(tok, args.sent_len)
    loader = lambda d, sh: DataLoader(d, batch_size=args.batch_size, shuffle=sh, num_workers=args.workers,  # noqa: E731
                                      collate_fn=collate, pin_memory=device == "cuda",
                                      persistent_workers=args.workers > 0)
    ckpt_path = out_dir / "best.pt"

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        thresholds = ck["thresholds"]
    else:
        train_dl, val_dl = loader(train_ds, True), loader(val_ds, False)
        scaler = GradScaler(enabled=use_amp)
        optimizer = M.make_optimizer(model, args, args.bert_unfreeze_epoch == 0)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
        best, history = -1.0, []
        for ep in range(args.epochs):
            if ep == args.bert_unfreeze_epoch and ep > 0:
                print(f"\n  Unfreezing the text encoder at epoch {ep + 1} (lr {args.lr_bert})")
                model.unfreeze_bert()
                optimizer = M.make_optimizer(model, args, True)
                scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs - ep, 1))
            model.train()
            optimizer.zero_grad(set_to_none=True)
            run_l, bar = {}, tqdm(train_dl, desc=f"Epoch {ep + 1}/{args.epochs} [train]")
            for step, b in enumerate(bar):
                b = to_dev(b, device)
                with autocast(device_type="cuda", enabled=use_amp):
                    out = model(b)
                loss, parts = losses(out, b, args)
                scaler.scale(loss / args.grad_accum).backward()
                if (step + 1) % args.grad_accum == 0 or step + 1 == len(train_dl):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                for k, v in parts.items():
                    run_l[k] = 0.98 * run_l.get(k, v) + 0.02 * v
                bar.set_postfix({k: f"{v:.3f}" for k, v in run_l.items()})
            scheduler.step()
            vp, vy, _, vattr = predict(model, val_dl, device, use_amp, f"Epoch {ep + 1} [val]")
            vm = M.compute_metrics(vp, vy, [0.5] * 4)
            history.append({"epoch": ep + 1, **{f"loss_{k}": v for k, v in run_l.items()},
                            "val_macro_f1": vm["macro_f1"], **{f"val_f1_{n}": vm[n]["f1"] for n in M.ERRORS},
                            **{f"val_attr_{t}": a for t, a in vattr.items()}})
            M.print_metrics(f"Epoch {ep + 1} (thr 0.5)", vm)
            print("  attribution (edited sentence ranked first): "
                  + ", ".join(f"{t} {a:.3f}" for t, a in vattr.items()))
            if vm["macro_f1"] > best:
                best = vm["macro_f1"]
                torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "args": vars(args)}, ckpt_path)
                print(f"  -> best so far, saved {ckpt_path}")
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        vp, vy, _, _ = predict(model, val_dl, device, use_amp, "Val (best epoch)")
        thresholds = M.tune_thresholds(vp, vy)
        ck["thresholds"] = thresholds
        torch.save(ck, ckpt_path)
        M.print_metrics("Validation, best epoch, tuned thresholds", M.compute_metrics(vp, vy, thresholds))

    summary = {"run": out_dir.name, "mode": "cdeav", "thresholds": dict(zip(M.ERRORS, thresholds)),
               "shuffled_test_images": bool(args.shuffle_test_images)}
    for tag, d in {"val": val_ds, **test_ds}.items():   # val predictions too, for fitting a fusion
        tp, ty, ti, attr = predict(model, loader(d, False), device, use_amp, f"Test {tag}")
        m = M.compute_metrics(tp, ty, thresholds)
        m["attribution"] = attr
        M.print_metrics(f"TEST {tag}", m)
        print("  attribution: " + ", ".join(f"{t} {a:.3f}" for t, a in attr.items()))
        M.save_eval(out_dir, tag, d, tp, ty, ti, m, "CDEA-V")
        summary[tag] = {"macro_f1": m["macro_f1"], **{n: m[n]["f1"] for n in M.ERRORS},
                        "attribution": attr}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResults in {out_dir}\n{json.dumps(summary, indent=2)}")
