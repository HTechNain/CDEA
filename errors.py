"""The four error generators: laterality, severity, missing, fabrication."""
from __future__ import annotations

from collections import Counter
from collections import defaultdict
import pandas as pd
import random
import re
import requests
from lexicon import (
    ALL_FINDINGS, ARTIFACT_PATTERNS, COMPARATIVE_RX, DEFAULT_SEV_VOCAB, DEVICE_RX, FABRICABLE,
    FAB_BLOCK_RX, FAB_CONTRA_RX, FAB_LOCATIONS, FAB_MAX_WORDS, FAB_NOUN, FAB_STYLE_BLOCK_RX,
    FINDING_RX, GLOBAL_NORMAL_RX, LAT_BLOCK_RX, NONFINDING_RX, OLLAMA_URL, PARENCHYMAL, SEED,
    SEVERITY_FINDINGS, SEV_RANGE_BEFORE_RX, SEV_RANK, SEV_WORD_RX, SIDE_RX)
from report_text import (
    HEADER_RX, Sent, _match_case, clinical_spans, finding_absent_everywhere,
    finding_mentioned_anywhere, finding_non_negated_anywhere, is_meaningfully_different,
    mentions_in, normalize_text, other_findings, sentences, stable_key, stext)

# ----------------------------------------------------------------------------
# Laterality
# ----------------------------------------------------------------------------

def _swap_sides(text: str) -> str:
    return SIDE_RX.sub(lambda m: _match_case(
        m.group(1), "right" if m.group(1).lower() == "left" else "left"), text)


def make_laterality_error(report: str, candidates: list[str], rng: random.Random):
    """Returns (modified, finding, n_sentences) or (None, None, 0)."""
    sents = sentences(report)
    order = list(candidates)
    rng.shuffle(order)
    for f in order:
        hits, has_pos, ok = [], False, True
        for s in sents:
            t = stext(report, s)
            ms = mentions_in(t, f)
            if not ms or not SIDE_RX.search(t):
                continue
            if DEVICE_RX.search(t) or other_findings(t, f) or LAT_BLOCK_RX.search(t):
                ok = False
                break
            sides = {m.group(1).lower() for m in SIDE_RX.finditer(t)}
            if len(sides) == 2 and not COMPARATIVE_RX.search(t):
                ok = False
                break
            hits.append(s)
            has_pos = has_pos or any(st == "pos" for _, _, st in ms)
        if not ok or not hits or not has_pos:
            continue
        mod = report
        for s in sorted(hits, key=lambda x: x.start, reverse=True):
            mod = mod[:s.start] + _swap_sides(mod[s.start:s.end]) + mod[s.end:]
        if is_meaningfully_different(report, mod):
            return mod, f, len(hits)
    return None, None, 0


# ----------------------------------------------------------------------------
# Severity
# ----------------------------------------------------------------------------

def attached_grades(text: str, finding: str) -> list[tuple[int, int, str]]:
    """Grade words directly modifying a POSITIVE mention of `finding`."""
    out = set()
    for ms, me, st in mentions_in(text, finding):
        if st != "pos":
            continue
        pre = text[:ms]
        ws = list(SEV_WORD_RX.finditer(pre))
        if not ws:
            continue
        w = ws[-1]
        gap = pre[w.end():]
        if (re.search(r"[,.;:]", gap) or len(gap.split()) > 5
                or re.search(r"\b(?:and|or|to|versus|vs|but|with|no)\b", gap, re.IGNORECASE)
                or other_findings(gap, finding)):
            continue
        if SEV_RANGE_BEFORE_RX.search(pre[:w.start()]) or re.match(r"\s*(?:-|to\b|/)", pre[w.end():]):
            continue
        out.add((w.start(), w.end(), w.group(1)))
    return sorted(out)


def _fix_article(prefix: str, new_word: str) -> str:
    m = re.search(r"\b(an?)(\s+)$", prefix, re.IGNORECASE)
    if not m:
        return prefix
    art = "an" if new_word[:1].lower() in "aeiou" else "a"
    art = _match_case(m.group(1), art)
    return prefix[:m.start(1)] + art + m.group(2)


def make_severity_error(report: str, candidates: list[str],
                        vocab: dict[str, list[str]], rng: random.Random):
    """Returns (modified, finding, old, new, n_mentions) or None."""
    sents = sentences(report)
    groups = defaultdict(list)
    for f in candidates:
        for s in sents:
            for a, b, w in attached_grades(stext(report, s), f):
                groups[(f, w.lower())].append((s.start + a, s.start + b, w))
    keys = sorted(groups)
    rng.shuffle(keys)
    for f, old in keys:
        # Prefer a grade >=2 ordinal levels away; fall back to an adjacent
        # level (e.g. moderate -> mild) when the vocabulary has nothing further.
        pool = vocab.get(f, [])
        # Adjacent levels inside the low band (trace/tiny/minimal vs small/mild)
        # are not a clinically meaningful change, so they are never used.
        allowed = ([w for w in pool if abs(SEV_RANK[w] - SEV_RANK[old]) >= 2] or
                   [w for w in pool if abs(SEV_RANK[w] - SEV_RANK[old]) == 1
                    and {SEV_RANK[w], SEV_RANK[old]} != {0, 1}])
        if not allowed:
            continue
        new = rng.choice(allowed)
        mod = report
        for a, b, w in sorted(set(groups[(f, old)]), reverse=True):
            mod = _fix_article(mod[:a], new) + _match_case(w, new) + mod[b:]
        stale = False
        for s in sentences(mod):
            t = stext(mod, s)
            if (any(st == "pos" for _, _, st in mentions_in(t, f))
                    and re.search(rf"\b{old}\b", t, re.IGNORECASE)):
                stale = True
                break
        if stale or not is_meaningfully_different(report, mod):
            continue
        return mod, f, old, new, len(set(groups[(f, old)]))
    return None


def build_severity_vocab(texts) -> tuple[dict, dict]:
    counts = {f: Counter() for f in SEVERITY_FINDINGS}
    for r in texts:
        for s in sentences(r):
            t = stext(r, s)
            for f in SEVERITY_FINDINGS:
                if FINDING_RX[f].search(t):
                    for _, _, w in attached_grades(t, f):
                        counts[f][w.lower()] += 1
    vocab = {}
    for f, c in counts.items():
        tot = sum(c.values())
        if tot < 500:
            vocab[f] = list(DEFAULT_SEV_VOCAB.get(f, []))
        else:
            keep = [w for w, n in c.items() if n >= max(20, 0.02 * tot)]
            vocab[f] = sorted(keep, key=lambda w: (SEV_RANK[w], w))
    return vocab, {f: dict(c.most_common()) for f, c in counts.items()}


# ----------------------------------------------------------------------------
# Missing finding
# ----------------------------------------------------------------------------

def make_missing_error(report: str, finding: str):
    """Delete every sentence with a non-negated mention of `finding`.
    Returns (modified, n_sentences) or (None, reason)."""
    spans = clinical_spans(report)
    sents = sentences(report, spans)
    targets = []
    for s in sents:
        t = stext(report, s)
        ms = mentions_in(t, finding)
        if not ms or all(st == "neg" for _, _, st in ms):
            continue
        if other_findings(t, finding) or DEVICE_RX.search(t):
            return None, "compound_sentence"
        targets.append(s)
    if not targets:
        return None, "no_mention"
    tset = set(targets)
    header_at = {h.end(): h.start() for h in HEADER_RX.finditer(report)}
    cuts, emptied, survivors = [], [], 0
    for sp in spans:
        inside = [s for s in sents if sp.start <= s.start < sp.end]
        if not inside:
            continue
        if all(s in tset for s in inside):
            emptied.append(sp)
        else:
            survivors += 1
            cuts.extend((s.start, s.end) for s in inside if s in tset)
    if emptied and survivors == 0:
        return None, "would_empty_report"
    for sp in emptied:
        # Drop the whole section, header included, so no bare "IMPRESSION:"
        # is left behind. A report lacking one section is a normal pattern.
        if sp.kind != "body" and sp.start not in header_at:
            return None, "would_empty_section"
        cuts.append((header_at.get(sp.start, sp.start), sp.end))
    mod = report
    for a, b in sorted(cuts, reverse=True):
        mod = mod[:a] + mod[b:]
    if not finding_absent_everywhere(mod, finding):
        return None, "residual_mention"
    return mod, len(targets)


# ----------------------------------------------------------------------------
# Fabrication
# ----------------------------------------------------------------------------

def fabrication_candidates(label_row: pd.Series, report: str) -> list[str]:
    """Findings CheXpert leaves BLANK (not mentioned) and the report text
    never mentions. Explicitly negated findings (label 0) are excluded:
    adding them would contradict the report's own text."""
    present_or_unc = {f for f in ALL_FINDINGS
                      if f in label_row.index and label_row[f] in (1, -1)}
    parenchymal_busy = (any(g in present_or_unc for g in PARENCHYMAL) or
                        any(finding_non_negated_anywhere(report, g) for g in PARENCHYMAL))
    out = []
    for f in FABRICABLE:
        if f not in label_row.index or not pd.isna(label_row[f]):
            continue
        if finding_mentioned_anywhere(report, f):
            continue
        if f in PARENCHYMAL and parenchymal_busy:
            continue
        out.append(f)
    return out


def fabrication_spec(finding: str, vocab: dict, rng: random.Random) -> dict:
    loc = rng.choice(FAB_LOCATIONS[finding])
    grades = vocab.get(finding) or []
    grade = rng.choice(grades) if grades and rng.random() < 0.6 else ""
    desc = " ".join(x for x in [grade, loc, FAB_NOUN[finding]] if x)
    if loc == "bilateral" and finding == "Pleural Effusion":
        desc += "s"
    return {"location": loc, "grade": grade, "desc": desc}


FAB_STYLE_HINTS = [
    "Phrase it the way this radiologist phrases findings.",
    "Vary the sentence structure; avoid starting with the finding name.",
    "Use a descriptive phrasing, e.g. where it is and how it appears.",
    "Write it as a short, terse statement in this report's style.",
    "Use a 'There is ...' style construction if it fits this report.",
]


def report_context(report: str, limit: int = 1200) -> str:
    """The clinical (FINDINGS/IMPRESSION/body) text of the report, normalized."""
    t = " ".join(stext(report, s) for s in sentences(report))
    return normalize_text(t)[:limit]


def prompt_fab_sentence(desc: str, context: str = "", hint: str = "") -> str:
    ctx = (f"Here is the existing chest radiograph report text:\n\"{context}\"\n\n"
           if context else "")
    return (f"{ctx}You are the radiologist who wrote this report. Write exactly one "
            f"NEW sentence that could be added to its findings, stating that the "
            f"following finding is present: {desc}. {hint} "
            "Match the report's tone and wording conventions, but do not copy any "
            "existing sentence. Mention only this finding: no other findings, no "
            "devices or lines, no comparison with prior studies, no measurements or "
            "numbers, no recommendations. Output only the sentence.")


def call_llm(prompt: str, model: str, seed: int, timeout: int = 120) -> tuple[str, str | None]:
    payload = {
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": 0.9, "top_p": 0.95, "seed": seed, "num_ctx": 2048,
                    "num_predict": 80,
                    "stop": ["\n\n", "---", "###", "User:", "Human:"]},
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("response", "").strip(), None
    except requests.Timeout:
        return "", "timeout"
    except Exception as e:  # noqa: BLE001
        return "", f"error:{type(e).__name__}"


def extract_sentence(raw: str) -> str:
    text = raw.strip().split("\n")[0] if raw.strip() else ""
    for pat in ARTIFACT_PATTERNS:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    m = re.search(r"[.!?](?=\s|$)", text)
    if m:
        text = text[:m.end()]
    text = text.strip().strip("\"'*").strip()
    if not text:
        return ""
    if text[-1] not in ".!?":
        text += "."
    text = tidy_llm_sentence(text)
    return text[:1].upper() + text[1:] if text else ""


_LEAD_FILLER_RX = re.compile(
    r"^(?:note|notably|of\s+note|additionally|also|furthermore|moreover|in\s+addition|"
    r"importantly|however)\s*[:,]?\s+", re.IGNORECASE)
_TRAIL_FILLER_RX = re.compile(
    r"\s*,?\s*(?:on|in)\s+(?:the\s+|this\s+)?(?:current\s+|present\s+|today'?s\s+)?"
    r"(?:chest\s+)?(?:study|image|images|radiograph|x-?ray|exam\w*|film)"
    r"|\s*,?\s*in\s+addition\s+to\s+(?:the\s+)?(?:other\s+)?(?:findings?|those)"
    r"(?:\s+(?:mentioned|described|noted|above))*", re.IGNORECASE)


def tidy_llm_sentence(text: str) -> str:
    """Strip discourse fillers an LLM adds around a dictated finding
    ("Additionally, ...", "... on the current chest radiograph.") and fix a/an.
    What remains is still validated; anything else LLM-like is rejected."""
    body, end = text[:-1], text[-1]
    for _ in range(2):
        body = _LEAD_FILLER_RX.sub("", body).strip()
    body = re.sub(rf"(?:{_TRAIL_FILLER_RX.pattern})$", "", body, flags=re.IGNORECASE).strip(" ,")
    body = re.sub(r"\b([Aa])n?\s+(?=[aeiouAEIOU])", lambda m: m.group(1) + "n ", body)
    body = re.sub(r"\b([Aa])n\s+(?=[^aeiouAEIOU\s])", lambda m: m.group(1) + " ", body)
    if re.search(r"\b(?:is|are|was|were|be|been|of|the|a|an|with|in|on|and|or|to)$", body,
                 re.IGNORECASE):
        return ""                      # cleanup left a fragment; reject
    return (body + end) if body else ""


def validate_fab_sentence(sent: str, finding: str) -> str | None:
    """Return a rejection reason, or None if the sentence is acceptable."""
    n_words = len(sent.split())
    if n_words < 3 or n_words > FAB_MAX_WORDS:
        return "length"
    if FAB_STYLE_BLOCK_RX.search(sent):
        return "llm_style"
    ms = mentions_in(sent, finding)
    if not ms:
        return "target_missing"
    if not all(st == "pos" for _, _, st in ms):
        return "target_not_positive"
    if other_findings(sent, finding):
        return "other_finding"
    if DEVICE_RX.search(sent):
        return "device"
    if FAB_BLOCK_RX.search(sent):
        return "blocked_term"
    if NONFINDING_RX.search(sent):
        return "nonfinding_language"
    return None


def insertion_slots(report: str) -> list[Sent]:
    """Sentence ends where a new finding sentence can go: clinical text only,
    not in WET READ, and never at or after a notification / recommendation
    sentence within the same section."""
    slots = []
    spans = clinical_spans(report)
    for sp in spans:
        if sp.kind == "wetread":
            continue
        for s in sentences(report, [sp]):
            if NONFINDING_RX.search(stext(report, s)):
                break
            if s.term:
                slots.append(s)
    return slots


def build_donor_pools(reports_by_split: dict) -> dict:
    """{split: {finding: [sentence, ...]}} of real radiologist sentences that
    assert exactly one fabricable finding and pass the same checks an LLM
    sentence must pass. Used as fabrication text so its wording is genuine."""
    pools = {}
    for split, texts in reports_by_split.items():
        pool = defaultdict(set)
        for r in texts:
            for x in sentences(r):
                if not x.term:
                    continue
                t = normalize_text(stext(r, x))
                for f in FABRICABLE:
                    if FINDING_RX[f].search(t) and validate_fab_sentence(t, f) is None:
                        pool[f].add(t)
        pools[split] = {f: sorted(v) for f, v in pool.items()}
    return pools


def _place_sentence(report, sent, replace, slots, rng):
    if replace:
        # Keep list numbering such as "2) " so the impression list stays intact.
        prefix = re.match(r"\s*(?:\(?\d+[.)]|[-*\u2022])\s*", stext(report, replace))
        pre = prefix.group(0) if prefix else ""
        return report[:replace.start] + pre + sent + report[replace.end:], f"replaced_normal_{replace.kind}"
    slot = rng.choice(slots)
    return report[:slot.end] + " " + sent + report[slot.end:], slot.kind


def make_fabrication_error(report: str, finding: str, spec: dict, gen_model: str,
                           sid: str, rng: random.Random, retries: int, timeout: int,
                           donor: list | None = None):
    """Returns (modified, info, status). status is None on success."""
    if (finding_mentioned_anywhere(report, finding)
            or FAB_CONTRA_RX[finding].search(normalize_text(report))):
        return None, {}, "fab_contradiction"
    # A whole-report normal statement ("No acute cardiopulmonary process.")
    # is REPLACED by the fabricated sentence rather than left to contradict it.
    sents = sentences(report)
    normal = [x for x in sents if GLOBAL_NORMAL_RX.search(stext(report, x))]
    if any(len(stext(report, x).split()) > 12 for x in normal):
        return None, {}, "fab_contradiction"
    if GLOBAL_NORMAL_RX.search(normalize_text(report)) and not normal:
        return None, {}, "fab_contradiction"
    if len(normal) > 1 or any(
            any(st != "neg" for f in ALL_FINDINGS if f in FINDING_RX
                for _, _, st in mentions_in(stext(report, x), f))
            for x in normal):
        return None, {}, "fab_contradiction"
    replace = normal[0] if normal else None
    slots = [] if replace else insertion_slots(report)
    if not replace and not slots:
        return None, {}, "fab_no_insertion_point"
    if donor is not None:
        if not donor:
            return None, {}, "fab_no_donor"
        candidates = [d for d in donor if normalize_text(d) not in normalize_text(report)]
        sent = rng.choice(candidates or donor)
        mod, where = _place_sentence(report, sent, replace, slots, rng)
        return mod, {"sentence": sent, "raw": "", "attempts": 0, "insert_kind": where,
                     "rejects": []}, None
    prompt = prompt_fab_sentence(spec["desc"], report_context(report),
                                 rng.choice(FAB_STYLE_HINTS))
    status, rejects = "fab_validation_failed", []
    for attempt in range(retries + 1):
        raw, err = call_llm(prompt, gen_model,
                            seed=stable_key(SEED, sid, "fab", attempt) % (2 ** 31),
                            timeout=timeout)
        if err:
            status = "fab_llm_error"
            rejects.append(err)
            continue
        sent = extract_sentence(raw)
        reason = "empty" if not sent else validate_fab_sentence(sent, finding)
        if reason:
            status = "fab_validation_failed"
            rejects.append(reason)
            continue
        mod, where = _place_sentence(report, sent, replace, slots, rng)
        return mod, {"sentence": sent, "raw": raw, "attempts": attempt + 1,
                     "insert_kind": where, "rejects": rejects}, None
    return None, {"rejects": rejects}, status


