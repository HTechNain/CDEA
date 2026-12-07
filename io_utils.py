"""Loading images, reports and CheXpert labels."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import re
import zipfile
from lexicon import ALL_FINDINGS

# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------

VIEW_PRIORITY = {"PA": 0, "AP": 1, "LATERAL": 2, "LL": 3}


def load_dicom_to_study_map(metadata_csv: str,
                            present_dicoms: set[str] | None = None) -> dict[str, str]:
    df = pd.read_csv(metadata_csv, dtype=str)
    cols_lower = {c.lower(): c for c in df.columns}
    if "dicom_id" not in cols_lower or "study_id" not in cols_lower:
        raise ValueError(f"--metadata CSV must have 'dicom_id' and 'study_id' "
                         f"columns; found: {list(df.columns)}")
    dicom_col, study_col = cols_lower["dicom_id"], cols_lower["study_id"]
    df[dicom_col] = df[dicom_col].astype(str).str.strip()
    sids = df[study_col].astype(str).str.strip()
    df[study_col] = sids.where(sids.str.startswith("s"), "s" + sids)

    if "viewposition" in cols_lower and present_dicoms is not None:
        view_col = cols_lower["viewposition"]
        df = df[df[dicom_col].isin(present_dicoms)].copy()
        df["_vp_rank"] = (df[view_col].astype(str).str.upper().str.strip()
                          .map(VIEW_PRIORITY).fillna(99))
        df = (df.sort_values([study_col, "_vp_rank", dicom_col])
                .drop_duplicates(subset=study_col, keep="first"))
        mapping = dict(zip(df[dicom_col], df[study_col]))
        views = df[view_col].value_counts().to_dict()
        print(f"  Metadata map (view-priority PA>AP>LATERAL>LL): {len(mapping):,} studies")
        print(f"  View breakdown: { {k: views.get(k, 0) for k in VIEW_PRIORITY} }")
    else:
        mapping = dict(zip(df[dicom_col], df[study_col]))
        print(f"  Metadata map: {len(mapping):,} dicom_id -> study_id entries")
    return mapping


def build_image_index(images_path: str, metadata_csv: str | None = None) -> set[str]:
    study_re = re.compile(r"^s\d{8,9}$")
    study_ids: set[str] = set()
    p = Path(images_path)
    if p.is_file() and images_path.lower().endswith(".zip"):
        with zipfile.ZipFile(images_path) as z:
            for name in z.namelist():
                for part in name.replace("\\", "/").split("/"):
                    if study_re.match(part):
                        study_ids.add(part)
                        break
        print(f"  Image index (zip): {len(study_ids):,} study_ids")
    elif p.is_dir():
        files = [q for q in p.rglob("*") if q.is_file()]
        for q in files:
            if study_re.match(q.parent.name):
                study_ids.add(q.parent.name)
            elif study_re.match(q.stem):
                study_ids.add(q.stem)
        if not study_ids:
            if not metadata_csv:
                print("  WARNING: filenames look like dicom_ids; pass --metadata.")
            else:
                d2s = load_dicom_to_study_map(metadata_csv, {q.stem for q in files})
                unmatched = 0
                for q in files:
                    sid = d2s.get(q.stem)
                    if sid:
                        study_ids.add(sid)
                    else:
                        unmatched += 1
                print(f"  Image index (via metadata): {len(study_ids):,} studies from "
                      f"{len(files):,} files ({unmatched:,} files not chosen/matched)")
        else:
            print(f"  Image index (folder): {len(study_ids):,} study_ids")
    else:
        raise ValueError(f"--images is neither a .zip nor a directory: {images_path}")
    return study_ids


def load_reports(reports_dir: str) -> dict[str, str]:
    reports = {}
    files = sorted(Path(reports_dir).rglob("*.txt"))
    print(f"  Found {len(files):,} .txt files under {reports_dir}")
    for f in files:
        if not f.stem.startswith("s"):
            continue
        try:
            text = f.read_text(encoding="utf-8").strip()
        except Exception:  # noqa: BLE001
            continue
        if len(text) > 50:
            reports[f.stem] = text
    print(f"  Loaded {len(reports):,} valid reports")
    return reports


def load_chexpert(chexpert_csv: str) -> pd.DataFrame:
    df = pd.read_csv(chexpert_csv)
    df["study_id"] = df["study_id"].astype(str).str.strip()
    df["study_id"] = df["study_id"].where(df["study_id"].str.startswith("s"),
                                          "s" + df["study_id"])
    return df.drop_duplicates("study_id").set_index("study_id")


def get_confirmed_present(row: pd.Series) -> list[str]:
    return [f for f in ALL_FINDINGS if f in row.index and row[f] == 1]


