"""Label names, text model and default paths."""
from __future__ import annotations


BIOBERT_NAME = "dmis-lab/biobert-v1.1"
ERRORS = ["laterality", "severity", "fabrication", "missing"]
ALL_LABELS = ["consistent"] + ERRORS

DEFAULTS = dict(
    data_dir="/home/hussnain/working/02-09-2026/cdea_v4",
    chexpert="/home/hussnain/working/New-Mimic/mimic-cxr-2.0.0-chexpert.csv",
    images_dir="/home/hussnain/working/New-Mimic/images_15k",
    metadata="/home/hussnain/working/New-Mimic/mimic-cxr-2.0.0-metadata.csv",
    out_dir="/home/hussnain/working/cdea/runs",
)

