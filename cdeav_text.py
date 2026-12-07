"""Text side of CDEA-V: sentences, flipped twins, edited-sentence labels, claimed findings.
Pure Python (no torch) so it can be unit-tested anywhere."""
import re

SPLIT_RX = re.compile(r"(?<=[.!?])\s+")
SIDE_RX = re.compile(r"\b(left|right)\b", re.IGNORECASE)
GRADE_RX = re.compile(r"\b(trace|tiny|minimal|small|mild|moderate|large|severe|massive|extensive|marked)\b",
                      re.IGNORECASE)
# opposite end of the scale; moderate goes down so every grade has a clear twin
GRADE_FLIP = {"trace": "large", "tiny": "large", "minimal": "moderate", "small": "large", "mild": "severe",
              "moderate": "small", "large": "small", "severe": "mild", "massive": "small",
              "extensive": "mild", "marked": "mild"}
NEG_RX = re.compile(r"\b(no|without|not|negative|free of|resolved|clear)\b", re.IGNORECASE)

# CheXpert's 13 findings (No Finding left out); order = the omission head's outputs
FINDINGS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum",
            "Fracture", "Lung Lesion", "Lung Opacity", "Pleural Effusion", "Pleural Other",
            "Pneumonia", "Pneumothorax", "Support Devices"]
CLAIM_RX = [re.compile(p, re.IGNORECASE) for p in [
    r"atelecta|collapse", r"cardiomegaly|enlarged (heart|cardiac)|cardiac enlargement", r"consolidat",
    r"edema|vascular congestion|pulmonary congestion", r"widen\w* (of the )?mediastin|enlarged cardiomediastin",
    r"fractur", r"nodul|mass\b|lung lesion", r"opacit", r"effusion|pleural fluid|blunting",
    r"pleural thickening|fibrothorax", r"pneumonia", r"pneumothora",
    r"\b(tube|line|catheter|picc|pacer|pacemaker|lead|port|wire|stent|drain|icd|clip)s?\b"]]


def _case(src, word):
    return word.capitalize() if src[:1].isupper() else word


def split_sentences(text, max_sents=24):
    sents = [s.strip() for s in SPLIT_RX.split(re.sub(r"\s+", " ", str(text)).strip()) if s.strip()]
    return sents[:max_sents] or [str(text)[:200]]


def side_twin(s):
    if not SIDE_RX.search(s):
        return None
    return SIDE_RX.sub(lambda m: _case(m.group(1), "right" if m.group(1).lower() == "left" else "left"), s)


def grade_twin(s):
    m = GRADE_RX.search(s)
    if not m:
        return None
    return s[:m.start()] + _case(m.group(1), GRADE_FLIP[m.group(1).lower()]) + s[m.end():]


def edited_indices(err_sents, orig_sents):
    """Sentences of the error report that do not appear in its original."""
    orig = set(orig_sents)
    return [i for i, s in enumerate(err_sents) if s not in orig]


def claimed(text):
    """1 per finding the report asserts in a non-negated sentence, else 0."""
    out = [0] * len(FINDINGS)
    for s in split_sentences(text, 999):
        if NEG_RX.search(s):
            continue
        for k, rx in enumerate(CLAIM_RX):
            if rx.search(s):
                out[k] = 1
    return out


if __name__ == "__main__":       # self-check
    assert side_twin("Small left pleural effusion.") == "Small right pleural effusion."
    assert side_twin("Bilateral atelectasis, left greater than right.") == \
        "Bilateral atelectasis, right greater than left."
    assert side_twin("No acute process.") is None
    assert grade_twin("Small left pleural effusion.") == "Large left pleural effusion."
    assert grade_twin("Moderate cardiomegaly is stable.") == "Small cardiomegaly is stable."
    o = split_sentences("FINDINGS: Heart normal. Small left effusion. IMPRESSION: Small left effusion.")
    e = split_sentences("FINDINGS: Heart normal. Small right effusion. IMPRESSION: Small right effusion.")
    assert edited_indices(e, o) == [1, 2], edited_indices(e, o)
    c = claimed("Small left pleural effusion. No pneumothorax. Right PICC line in place.")
    assert c[FINDINGS.index("Pleural Effusion")] == 1 and c[FINDINGS.index("Pneumothorax")] == 0
    assert c[FINDINGS.index("Support Devices")] == 1
    print("cdeav_text self-check passed")
