"""Image index, BioViL-T grounding table and the CDEA dataset."""
from __future__ import annotations

from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
import hashlib
import numpy as np
import pandas as pd
import re
import torch
from config import ALL_LABELS, ERRORS

# Image index: study_id (v3 CSVs) or dicom_id (old CSVs) -> file path

VIEW_PRIORITY = {"PA": 0, "AP": 1, "LATERAL": 2, "LL": 3}


def build_image_index(images_dir: str, metadata_csv: str | None) -> dict:
    """Map both dicom_id and study_id to an image path.

    For study_id the chosen image is exactly the one synthesizer.py used:
    among files present on disk, best view PA > AP > LATERAL > LL, ties broken
    by dicom_id."""
    files = {p.stem: str(p) for p in Path(images_dir).rglob("*")
             if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    index = dict(files)
    n_study = 0
    if metadata_csv and Path(metadata_csv).exists():
        md = pd.read_csv(metadata_csv, dtype=str)
        cols = {c.lower(): c for c in md.columns}
        dcol, scol = cols["dicom_id"], cols["study_id"]
        md[dcol] = md[dcol].str.strip()
        sid = md[scol].str.strip()
        md[scol] = sid.where(sid.str.startswith("s"), "s" + sid)
        md = md[md[dcol].isin(set(files))].copy()
        vcol = cols.get("viewposition")
        md["_rank"] = (md[vcol].astype(str).str.upper().str.strip().map(VIEW_PRIORITY).fillna(99)
                       if vcol else 99)
        md = md.sort_values([scol, "_rank", dcol]).drop_duplicates(scol, keep="first")
        for s, d in zip(md[scol], md[dcol]):
            index[s] = files[d]
        n_study = len(md)
    print(f"  Image index: {len(files):,} files, {n_study:,} studies mapped via metadata")
    return index


# Grounding features (precomputed by precompute_grounding.py)

def row_key(image_id: str, text: str) -> str:
    t = re.sub(r"\s+", " ", str(text).strip())
    return f"{image_id}|{hashlib.md5(t.encode()).hexdigest()}"


class GroundingTable:
    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self.keys = {k: i for i, k in enumerate(z["keys"].tolist())}
        self.feats = z["feats"].astype(np.float32)
        self.names = z["names"].tolist() if "names" in z else []
        self.dim = self.feats.shape[1]
        self.mean = np.zeros(self.dim, np.float32)
        self.std = np.ones(self.dim, np.float32)
        print(f"  Grounding table: {len(self.keys):,} rows x {self.dim} features  <- {path}")

    def fit_normalizer(self, keys):
        idx = [self.keys[k] for k in keys if k in self.keys]
        x = self.feats[idx]
        self.mean = x.mean(0)
        self.std = x.std(0) + 1e-6

    def get(self, key: str) -> np.ndarray:
        i = self.keys.get(key)
        if i is None:
            raise KeyError(f"No grounding features for {key}; rerun precompute_grounding.py "
                           "on this CSV.")
        return (self.feats[i] - self.mean) / self.std

# Dataset

BIOVIL_TF = transforms.Compose([transforms.Resize(512), transforms.CenterCrop(448),
                                transforms.Grayscale(num_output_channels=3), transforms.ToTensor()])
IMAGE_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class CDEADataset(Dataset):
    def __init__(self, csv_path, tokenizer, image_index=None, grounding=None,
                 max_len=512, load_images=True, limit=None, name=None, image_tf=None):
        self.df = pd.read_csv(csv_path)
        miss = [c for c in ["image_id", "text"] + ALL_LABELS if c not in self.df.columns]
        if miss:
            raise ValueError(f"{csv_path} is missing columns {miss}")
        if limit:
            self.df = self.df.sample(n=min(limit, len(self.df)), random_state=0).reset_index(drop=True)
        self.df["image_id"] = self.df["image_id"].astype(str)
        self.name = name or Path(csv_path).name
        self.tok, self.max_len = tokenizer, max_len
        self.image_index, self.grounding = image_index, grounding
        self.load_images = load_images
        self.image_tf = image_tf or IMAGE_TF
        self.keys = [row_key(i, t) for i, t in zip(self.df.image_id, self.df.text)]

        if load_images:
            absent = [i for i in self.df.image_id.unique() if i not in image_index]
            if absent:
                raise FileNotFoundError(
                    f"{len(absent):,} image_ids in {csv_path} have no image (e.g. {absent[:3]}). "
                    "Check --images_dir and --metadata.")
        if grounding is not None:
            absent = sum(k not in grounding.keys for k in self.keys)
            if absent:
                raise KeyError(f"{absent:,} rows of {csv_path} have no grounding features; "
                               "run precompute_grounding.py with this CSV.")

        n_tok = [len(x) for x in tokenizer(self.df.text.tolist(), add_special_tokens=True,
                                           truncation=False)["input_ids"]]
        n_long = sum(n > max_len for n in n_tok)
        total = max(len(self.df), 1)
        print(f"  {self.name}: {len(self.df):,} rows; "
              + ", ".join(f"{c} {100 * self.df[c].sum() / total:.1f}%" for c in ALL_LABELS)
              + f"; reports longer than {max_len} tokens: {n_long:,}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        enc = self.tok(str(r.text), max_length=self.max_len, padding="max_length",
                       truncation=True, return_tensors="pt")
        item = {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "label": torch.tensor([float(r[c]) for c in ERRORS]),
            "idx": i,
        }
        if self.load_images:
            item["image"] = self.image_tf(Image.open(self.image_index[r.image_id]).convert("L"))
        else:
            item["image"] = torch.zeros(1)
        if self.grounding is not None:
            item["grounding"] = torch.from_numpy(self.grounding.get(self.keys[i]))
        else:
            item["grounding"] = torch.zeros(1)
        return item

