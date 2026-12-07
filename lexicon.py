"""Constants and regex lexicon for findings, grades, negation and LLM-style filters."""
from __future__ import annotations

import re

OLLAMA_URL = "http://localhost:11434/api/generate"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
SEED = 42

TARGET_DISTRIBUTION = {
    "consistent":  0.35,
    "laterality":  0.20,
    "severity":    0.15,
    "fabrication": 0.15,
    "missing":     0.15,
}
assert abs(sum(TARGET_DISTRIBUTION.values()) - 1.0) < 1e-6

MIN_VIABLE_ROWS = 50
LABELS = ["consistent", "laterality", "severity", "fabrication", "missing"]
KEEP_COLS = ["image_id", "text"] + LABELS

ALL_FINDINGS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion",
    "Lung Opacity", "Pleural Effusion", "Pleural Other",
    "Pneumonia", "Pneumothorax", "Support Devices",
]
LATERALIZABLE = ["Pleural Effusion", "Pneumothorax", "Consolidation",
                 "Atelectasis", "Lung Opacity", "Pneumonia",
                 "Lung Lesion", "Fracture"]
SEVERITY_FINDINGS = ["Pleural Effusion", "Pneumothorax", "Edema",
                     "Consolidation", "Atelectasis", "Cardiomegaly",
                     "Lung Opacity", "Pneumonia"]
FABRICABLE = ["Atelectasis", "Pleural Effusion", "Consolidation",
              "Lung Opacity", "Edema", "Pneumothorax"]
REMOVABLE = ["Atelectasis", "Pleural Effusion", "Consolidation",
             "Lung Opacity", "Edema", "Cardiomegaly", "Pneumothorax"]
# Findings that overlap heavily on the image: never fabricate one of these
# when another is present/uncertain, since the "fabricated" finding may
# actually be visible.
PARENCHYMAL = ["Atelectasis", "Consolidation", "Lung Opacity",
               "Pneumonia", "Edema"]

# ----------------------------------------------------------------------------
# Lexicon
# ----------------------------------------------------------------------------

def _rx(*pats: str) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE)


FINDING_RX = {
    "Atelectasis":      _rx(r"\batelecta\w*", r"\bcollapsed?\b"),
    "Pleural Effusion": _rx(r"(?<!pericardial )\beffusions?\b",
                            r"\bblunt(?:ing|ed)\b", r"\bpleural\s+fluid\b"),
    "Consolidation":    _rx(r"\bconsolidat\w*"),
    "Lung Opacity":     _rx(r"\bopaci(?:ty|ties|fication|fications|fied)\b"),
    "Edema":            _rx(r"\bedema\b",
                            r"\b(?:pulmonary\s+)?vascular\s+(?:congestion|engorgement)\b",
                            r"\bpulmonary\s+congestion\b"),
    "Cardiomegaly":     _rx(r"\bcardiomegaly\b", r"\bcardiac\s+silhouette\b",
                            r"\bheart\s+size\b", r"\bcardiac\s+enlargement\b",
                            r"\benlarged\s+(?:heart|cardiac)\b",
                            r"\benlargement\s+of\s+the\s+(?:heart|cardiac)\b"),
    "Pneumothorax":     _rx(r"\bpneumothora(?:x|ces)\b"),
    "Pneumonia":        _rx(r"\bpneumonias?\b"),
    "Lung Lesion":      _rx(r"\bnodul(?:e|es|ar)\b", r"\bmass(?:es)?\b",
                            r"\blung\s+lesions?\b"),
    "Fracture":         _rx(r"\bfractur\w*"),
    "Enlarged Cardiomediastinum": _rx(r"\benlarged\s+cardiomediastinum\b",
                                      r"\bwiden(?:ed|ing)\s+(?:of\s+the\s+)?mediastin\w*",
                                      r"\bmediastinal\s+widening\b"),
    "Pleural Other":    _rx(r"\bpleural\s+thickening\b", r"\bfibrothorax\b"),
}
DEVICE_RX = _rx(r"\b(?:lines?|tubes?|catheters?|picc|pacer|pacemaker|leads?|"
                r"ports?|wires?|clips?|stents?|drains?|icd|defibrillator|"
                r"valves?|sternotomy|generator|cannula)\b")

SEV_RANK = {"trace": 0, "tiny": 0, "minimal": 0, "small": 1, "mild": 1,
            "moderate": 2, "large": 3, "severe": 3, "marked": 3,
            "extensive": 3, "massive": 4}
_SEV_ALT = "|".join(SEV_RANK)
SEV_WORD_RX = re.compile(rf"\b({_SEV_ALT})\b", re.IGNORECASE)
SEV_RANGE_BEFORE_RX = re.compile(rf"\b(?:{_SEV_ALT})(?:\s*(?:-|to|or|/|and/or)\s*)+$",
                                 re.IGNORECASE)
# Fallback grade vocab, used only when the corpus is too small to learn one.
DEFAULT_SEV_VOCAB = {
    "Pleural Effusion": ["trace", "small", "moderate", "large"],
    "Pneumothorax":     ["tiny", "small", "moderate", "large"],
    "Edema":            ["mild", "moderate", "severe"],
    "Cardiomegaly":     ["mild", "moderate", "severe"],
    "Atelectasis":      ["minimal", "mild", "moderate"],
    "Consolidation":    ["small", "large"],
    "Lung Opacity":     ["minimal", "mild", "moderate"],
    "Pneumonia":        ["mild", "extensive"],
}

# Negation / hedging around a mention.
RESET_RX = re.compile(r"[;:]|\b(?:but|however|although|though|while|whereas|"
                      r"except|which|with|there\s+(?:is|are|has\s+been|have\s+been))\b",
                      re.IGNORECASE)
NEG_FAR_RX = re.compile(r"\b(?:no|without|absent|absence\s+of|not|free\s+of|"
                        r"negative\s+for|rather\s+than|nor)\b", re.IGNORECASE)
NEG_NEAR_RX = re.compile(r"\b(?:resolved|resolution\s+of|cleared|clearing\s+of|"
                         r"removal\s+of)\b", re.IGNORECASE)
HYP_PRE_RX = re.compile(r"\b(?:can\s*not\s+(?:be\s+)?exclude[ds]?|exclude[ds]?|"
                        r"rule\s+out|r/o|evaluat\w*\s+for|eval\s+for|assess\s+for|"
                        r"question\s+of|concern\s+for|possib\w*|may|might|could|"
                        r"suspect\w*|versus|vs|differential)\b|\?", re.IGNORECASE)
POST_HYP_RX = re.compile(r"\b(?:not\s+(?:be\s+)?excluded|cannot\s+be\s+excluded|"
                         r"can\s+not\s+be\s+excluded|is\s+possible|questioned|"
                         r"suspected)\b", re.IGNORECASE)
POST_NEG_RX = re.compile(r"\b(?:not\s+(?:seen|identified|present|appreciated|"
                         r"visualized|evident|demonstrated|detected)|no\s+longer|"
                         r"normal|unremarkable|resolved|cleared|absent)\b",
                         re.IGNORECASE)
POST_CUT_RX = re.compile(r"[,.;:]|\b(?:and|but|with|while|which|however)\b",
                         re.IGNORECASE)

SIDE_RX = re.compile(r"\b(left|right)\b", re.IGNORECASE)
COMPARATIVE_RX = re.compile(r"\b(?:greater|more|less|larger|smaller|worse|"
                            r"better|predominan\w*|than|versus|vs)\b|[<>]",
                            re.IGNORECASE)
LAT_BLOCK_RX = re.compile(r"\bmiddle\s+lobe\b|\blingul\w*|\bminor\s+fissure\b|"
                          r"\bazygo\w*|\baort\w*", re.IGNORECASE)
NONFINDING_RX = re.compile(r"\b(?:discuss\w*|paged?|telephon\w*|phone|notif\w*|"
                           r"communicat\w*|called|conveyed|informed|dictat\w*|"
                           r"recommend\w*|advis\w*|follow-?up|correlat\w*|"
                           r"e-?mail\w*)\b|\bDr\.", re.IGNORECASE)

ARTIFACT_PATTERNS = [
    r"^\s*sure[,!.:]?\s*",
    r"^\s*here('| i)s.*?:\s*",
    r"^\s*(?:the\s+)?sentence(?:\s+is)?\s*:\s*",
    r"^\s*(?:findings?|impression)\s*:\s*",
    r"\(.*?\)",
    r"\[.*?\]",
    r"^[\"'*]+|[\"'*]+$",
]
FAB_BLOCK_RX = re.compile(r"___|\d|\b(?:unchanged|stable|again|persist\w*|"
                          r"previous\w*|prior|compared|comparison|interval|"
                          r"recommend\w*|suggest\w*|consider\w*|correlat\w*|"
                          r"follow-?up|no|not|without|cannot|patient|clinical\w*|"
                          r"improv\w*|worsen\w*|increas\w*|decreas\w*|resolv\w*|"
                          r"develop\w*|perceiv\w*)\b",
                          re.IGNORECASE)
# Statements that a fabricated finding would contradict.
GLOBAL_NORMAL_RX = re.compile(
    r"\bno\s+(?:radiographic\s+)?(?:evidence\s+of\s+)?(?:any\s+)?(?:an?\s+)?acute\s+"
    r"(?:(?:cardio)?pulmonary\s+|cardiopulmonary\s+|intra-?thoracic\s+|thoracic\s+|chest\s+|"
    r"lung\s+|cardiac\s+)?(?:process|abnormalit\w*|disease|pathology|findings?|changes?)\b|"
    r"\b(?:normal|unremarkable)\s+(?:chest|study|exam\w*|radiograph\w*|x-?ray)\b|"
    r"\bno\s+(?:radiographic\s+)?evidence\s+of\s+(?:active\s+)?(?:cardiopulmonary|"
    r"intrathoracic)\s+(?:disease|process|abnormalit\w*)", re.IGNORECASE)
_LUNGS_CLEAR = (r"\blungs?\b[^.;]{0,45}?\bclear\b|\bclear\s+lungs?\b|"
                r"\bclear\s+of\s+(?:[a-z-]+\s+){0,2}(?:abnormalit\w*|disease|process)|"
                r"\bno\s+(?:[a-z-]+\s+){0,2}(?:airspace|air-space|parenchymal)\s+"
                r"(?:disease|process|abnormalit\w*)")
_PLEURA_NORMAL = r"\bno\s+(?:[a-z-]+\s+){0,2}pleural\s+(?:abnormalit\w*|disease|process)"
FAB_CONTRA_RX = {
    "Atelectasis":      _rx(_LUNGS_CLEAR),
    "Consolidation":    _rx(_LUNGS_CLEAR),
    "Lung Opacity":     _rx(_LUNGS_CLEAR),
    "Edema":            _rx(_LUNGS_CLEAR,
                            r"\b(?:pulmonary\s+)?vascula\w*\s+(?:[a-z-]+\s+){0,3}normal\b",
                            r"\bno\s+(?:[a-z-]+\s+){0,2}(?:congestion|overload|chf)\b"),
    "Pleural Effusion": _rx(_PLEURA_NORMAL,
                            r"\bcostophrenic\s+(?:angles?|sulci|recess\w*)\s+(?:[a-z-]+\s+){0,3}"
                            r"(?:sharp\w*|clear|preserved|normal)\b"),
    "Pneumothorax":     _rx(_PLEURA_NORMAL),
}
# Phrasing that marks an LLM-inserted sentence rather than dictation.
FAB_STYLE_BLOCK_RX = re.compile(
    r"\b(?:additionally|notably|also|furthermore|moreover|in\s+addition|new|newly|"
    r"mentioned|(?:present|current|this)\s+(?:chest\s+)?(?:study|image|radiograph|x-?ray|exam\w*|film)|"
    r"views?|note\s*:|posterior-anterior|anteroposterior|"
    r"appearing\s+as|appears\s+as|characteri[sz]ed\s+by|indicative\s+of|"
    r"radiolucen\w*|(?:lateral|frontal|pa|ap)\s+view|discernible|observable)\b",
    re.IGNORECASE)
FAB_MAX_WORDS = 22

FAB_LOCATIONS = {
    "Pleural Effusion": ["left", "right", "bilateral"],
    "Pneumothorax":     ["left", "right"],
    "Atelectasis":      ["left basilar", "right basilar", "bibasilar",
                         "left lower lobe", "right lower lobe"],
    "Consolidation":    ["left lower lobe", "right lower lobe",
                         "right upper lobe", "left upper lobe"],
    "Lung Opacity":     ["left basilar", "right basilar", "left lower lobe",
                         "right lower lobe", "right upper lobe",
                         "left upper lobe"],
    "Edema":            [""],
}
FAB_NOUN = {"Pleural Effusion": "pleural effusion", "Pneumothorax": "pneumothorax",
            "Atelectasis": "atelectasis", "Consolidation": "consolidation",
            "Lung Opacity": "opacity", "Edema": "pulmonary edema"}


