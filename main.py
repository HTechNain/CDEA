"""
CDEA training / evaluation (dataset v4).

Modes:
  cdeav       proposed model, code in cdeav.py (sentence-level check against
              BioViL-T regions, flipped-twin comparison, omission head,
              optional product of experts with the text-only model, --bias_ckpt)
  text        BioBERT only (text-shortcut baseline)
  image_text  DenseNet-121 + BioBERT (original CDEA)
  full        + precomputed BioViL-T grounding features
  xattn       BioViL-T regions + BioBERT tokens, cross-attention

Every mode is tested on test.csv plus the CSVs in --xgen_test (Mistral and Qwen
test sets by default). --shuffle_test_images gives each report another
patient's image as a sanity check.

Notes:
- v3 CSVs use study_id as image_id but images are named by dicom_id, so the
  index maps study_id -> the image the synthesizer used (PA > AP > LATERAL > LL).
- The HF repo microsoft/BiomedVLP-BioViL-T only has the text encoder. Grounding
  features come from precompute_grounding.py (hi-ml-multimodal), loaded from .npz.
- Thresholds tuned per error type on val (F1); best epoch = val macro-F1.
- torch.load(weights_only=False) because checkpoints store numpy floats.
- No horizontal flips: they swap left/right and break the laterality labels.

Usage:
  python main.py --mode text --run_name text_only
  python main.py --mode image_text --run_name image_text
  python precompute_grounding.py ...
  python main.py --mode full --grounding grounding_v3.npz --run_name full
  python main.py ... --smoke        # quick end-to-end check
"""
from __future__ import annotations

from pathlib import Path
from torch.amp import GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import argparse
import json
import numpy as np
import os
import pandas as pd
import time
import torch
import torch.nn as nn
import warnings
from config import ALL_LABELS, BIOBERT_NAME, DEFAULTS, ERRORS
from data import BIOVIL_TF, CDEADataset, GroundingTable, IMAGE_TF, build_image_index
from model import CDEAModel
from metrics import compute_metrics, print_metrics, save_eval, tune_thresholds
from engine import make_optimizer, predict, train_one_epoch

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
def main(argv=None):
    p = argparse.ArgumentParser(description="Train/evaluate CDEA")
    p.add_argument("--mode", choices=["text", "image_text", "full", "xattn", "cdeav"], default="cdeav")
    p.add_argument("--xgen_test", nargs="*",
                   default=[f"{DEFAULTS['data_dir']}/test_mistral_llm.csv", f"{DEFAULTS['data_dir']}/test_qwen_llm.csv"],
                   help="extra test CSVs (e.g. AI-written fabrication sets); tagged by file name")
    p.add_argument("--run_name", default=None)
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k}", default=v)
    p.add_argument("--grounding", default=None, help=".npz from precompute_grounding.py (mode full)")
    p.add_argument("--grounding_shared", action="store_true",
                   help="also feed grounding to the severity/fabrication/missing head")
    p.add_argument("--text_model", default=BIOBERT_NAME)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--bert_unfreeze_epoch", type=int, default=3, help="0-based; 3 = start of epoch 4")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr_head", type=float, default=1e-4)
    p.add_argument("--lr_image", type=float, default=1e-5)
    p.add_argument("--lr_bert", type=float, default=2e-5)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--pos_weight", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0],
                   help="BCE pos_weight for laterality severity fabrication missing")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_pretrained_image", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="tiny subsets, 1 epoch: checks the pipeline")
    p.add_argument("--eval_only", default=None, help="checkpoint to evaluate without training")
    p.add_argument("--bias_ckpt", default=None,
                   help="cdeav: best.pt of the text-only run, used as the frozen bias expert")
    p.add_argument("--max_sents", type=int, default=24, help="cdeav: sentences kept per report")
    p.add_argument("--sent_len", type=int, default=64, help="cdeav: tokens per sentence")
    p.add_argument("--w_sent", type=float, default=1.0, help="cdeav: sentence-level loss weight")
    p.add_argument("--w_rank", type=float, default=0.5, help="cdeav: written-vs-twin ranking loss weight")
    p.add_argument("--w_find", type=float, default=0.2, help="cdeav: image finding (CheXpert) loss weight")
    p.add_argument("--margin", type=float, default=0.2, help="cdeav: ranking margin")
    p.add_argument("--shuffle_test_images", action="store_true",
                   help="sanity check: give each test row a different patient's image; "
                        "if scores do not drop, the model ignores the image")
    args = p.parse_args(argv)

    if args.mode == "full" and not args.grounding:
        p.error("--mode full needs --grounding <file.npz> (run precompute_grounding.py first)")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and not args.no_amp
    if args.smoke:
        args.epochs, args.bert_unfreeze_epoch = 1, 0
    limit = 64 if args.smoke else None

    run = args.run_name or f"{args.mode}_{time.strftime('%Y%m%d_%H%M')}"
    out_dir = Path(args.out_dir) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"\n{'=' * 70}\nCDEA run '{run}'  mode={args.mode}  device={device}  amp={use_amp}\n"
          f"  data={args.data_dir}\n  extra tests={args.xgen_test}\n  output={out_dir}\n{'=' * 70}")
    test_paths = {"test_main": f"{args.data_dir}/test.csv"}
    for x in args.xgen_test or []:
        if Path(x).exists():
            test_paths["test_" + Path(x).stem.replace("test_", "")] = x
        else:
            print(f"  (skipping missing test file {x})")

    if args.mode == "cdeav":
        import cdeav
        return cdeav.run(args, out_dir, test_paths, device, use_amp)

    load_images = args.mode != "text"
    image_index = build_image_index(args.images_dir, args.metadata) if load_images else None
    grounding = GroundingTable(args.grounding) if args.mode == "full" else None
    tok = AutoTokenizer.from_pretrained(args.text_model)

    def ds(path, name):
        return CDEADataset(path, tok, image_index, grounding, args.max_len, load_images, limit, name,
                           BIOVIL_TF if args.mode == "xattn" else IMAGE_TF)

    train_ds = ds(f"{args.data_dir}/train.csv", "train")
    if grounding is not None:
        grounding.fit_normalizer(train_ds.keys)        # train statistics only
    val_ds = ds(f"{args.data_dir}/val.csv", "val")
    tests = {tag: ds(path, tag) for tag, path in test_paths.items()}
    if args.shuffle_test_images:
        for d in tests.values():
            ids = sorted(d.df.image_id.unique())
            perm = dict(zip(ids, np.random.RandomState(0).permutation(ids)))
            d.df["image_id"] = d.df.image_id.map(perm)   # grounding keys stay on the true text/image pair

    def loader(d, shuffle):
        return DataLoader(d, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
                          pin_memory=device == "cuda", persistent_workers=args.workers > 0)

    train_dl, val_dl = loader(train_ds, True), loader(val_ds, False)

    model = CDEAModel(args.mode, grounding.dim if grounding else 0, args.grounding_shared,
                      args.text_model, args.dropout, freeze_bert=args.bert_unfreeze_epoch > 0,
                      pretrained_image=not args.no_pretrained_image).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.pos_weight, device=device))
    ckpt_path = out_dir / "best.pt"

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        thresholds = ck["thresholds"]
    else:
        scaler = GradScaler(enabled=use_amp)
        bert_on = args.bert_unfreeze_epoch == 0
        optimizer = make_optimizer(model, args, bert_on)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
        best, history = -1.0, []
        for ep in range(args.epochs):
            if ep == args.bert_unfreeze_epoch and ep > 0:
                print(f"\n  Unfreezing BioBERT at epoch {ep + 1} (lr {args.lr_bert})")
                model.unfreeze_bert()
                optimizer = make_optimizer(model, args, True)
                scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs - ep, 1))
            tr = train_one_epoch(model, train_dl, criterion, optimizer, scaler, device, use_amp,
                                 args.grad_accum, f"Epoch {ep + 1}/{args.epochs} [train]")
            vl, vp, vy, _ = predict(model, val_dl, criterion, device, use_amp,
                                    f"Epoch {ep + 1}/{args.epochs} [val]")
            scheduler.step()
            vm = compute_metrics(vp, vy, [0.5] * 4)
            history.append({"epoch": ep + 1, "train_loss": tr, "val_loss": vl,
                            "val_macro_f1": vm["macro_f1"],
                            **{f"val_f1_{n}": vm[n]["f1"] for n in ERRORS}})
            print_metrics(f"Epoch {ep + 1}: train loss {tr:.4f}, val loss {vl:.4f} (thr 0.5)", vm)
            if vm["macro_f1"] > best:
                best = vm["macro_f1"]
                torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_metrics": vm,
                            "args": vars(args)}, ckpt_path)
                print(f"  -> best so far, saved {ckpt_path}")
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        _, vp, vy, _ = predict(model, val_dl, criterion, device, use_amp, "Val (best epoch)")
        thresholds = tune_thresholds(vp, vy)
        ck["thresholds"] = thresholds
        torch.save(ck, ckpt_path)
        print_metrics("Validation, best epoch, tuned thresholds", compute_metrics(vp, vy, thresholds))

    summary = {"run": run, "mode": args.mode, "thresholds": dict(zip(ERRORS, thresholds))}
    for tag, d in {"val": val_ds, **tests}.items():   # val predictions too, for fitting a fusion
        _, tp, ty, ti = predict(model, loader(d, False), criterion, device, use_amp, f"Test {tag}")
        m = compute_metrics(tp, ty, thresholds)
        print_metrics(f"TEST {tag}", m)
        save_eval(out_dir, tag, d, tp, ty, ti, m, f"CDEA[{args.mode}]")
        summary[tag] = {"macro_f1": m["macro_f1"], **{n: m[n]["f1"] for n in ERRORS}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResults in {out_dir}\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
