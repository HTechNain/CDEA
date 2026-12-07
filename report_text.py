"""Report sections, sentence splitting, mention polarity and basic checks."""
from __future__ import annotations

from typing import NamedTuple
import hashlib
import random
import re
from lexicon import (
    FINDING_RX, HYP_PRE_RX, NEG_FAR_RX, NEG_NEAR_RX, POST_CUT_RX, POST_HYP_RX, POST_NEG_RX,
    RESET_RX)

# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def stable_key(*parts) -> int:
    return int(hashlib.md5(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def rng_for(*parts) -> random.Random:
    return random.Random(stable_key(*parts))


def _match_case(src: str, repl: str) -> str:
    if src.isupper() and len(src) > 1:
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl.lower()


# ----------------------------------------------------------------------------
# Report structure: clinical spans and sentences (char offsets in RAW text)
# ----------------------------------------------------------------------------

HEADER_RX = re.compile(r"(?m)^[ \t]*([A-Z][A-Z /&()-]{1,40}?)[ \t]*:")
CAPS_LINE_RX = re.compile(r"(?m)^[^a-z\n]*[A-Z][^a-z\n]*$")
END_RX = re.compile(r"[.!?](?=\s|$)")
_ABBREV_NEVER_END = {"e.g", "i.e", "eg", "ie", "vs", "etc", "approx", "dr",
                     "mr", "mrs", "ms", "fig", "st", "no", "p.m", "a.m"}
_ABBREV_UNIT = {"cm", "mm", "ml", "cc", "min", "max", "hr", "pa", "ap", "lat"}


class Span(NamedTuple):
    start: int
    end: int
    kind: str      # findings | impression | wetread | body


class Sent(NamedTuple):
    start: int
    end: int
    term: bool     # ends in . ! ?
    kind: str


def _section_kind(name: str) -> str | None:
    n = re.sub(r"\s+", " ", name.strip().upper())
    if n.startswith("FINDING"):
        return "findings"
    if n.startswith(("IMPRESSION", "CONCLUSION")):
        return "impression"
    if n.startswith("WET READ"):
        return "wetread"
    return None


def clinical_spans(report: str) -> list[Span]:
    """Regions holding radiological statements. Administrative sections
    (INDICATION, HISTORY, COMPARISON, TECHNIQUE, NOTIFICATION, ...) are
    excluded up to their first blank line; any text after that blank line
    is treated as unlabeled report body."""
    hdrs = list(HEADER_RX.finditer(report))
    if not hdrs:
        return [Span(0, len(report), "body")]
    spans = []
    if hdrs[0].start() > 0:
        spans.append(Span(0, hdrs[0].start(), "body"))
    for i, h in enumerate(hdrs):
        end = hdrs[i + 1].start() if i + 1 < len(hdrs) else len(report)
        kind = _section_kind(h.group(1))
        if kind:
            spans.append(Span(h.end(), end, kind))
        else:
            gap = re.search(r"\n[ \t]*\n", report[h.end():end])
            if gap:
                spans.append(Span(h.end() + gap.end(), end, "body"))
    return [s for s in spans if s.end > s.start]


def _blocks(report: str, start: int, end: int):
    """Split [start, end) at all-caps lines (titles like FINAL REPORT)."""
    pos = start
    for m in CAPS_LINE_RX.finditer(report, start, end):
        if m.start() > pos:
            yield pos, m.start()
        pos = m.end()
    if end > pos:
        yield pos, end


def _is_real_end(report: str, m: re.Match, block_end: int) -> bool:
    if report[m.start()] != ".":
        return True
    tok = re.search(r"([A-Za-z][A-Za-z.]*)\.$", report[max(0, m.start() - 12):m.start() + 1])
    if not tok:
        return True
    t = tok.group(1).lower()
    if t in _ABBREV_NEVER_END or (len(t) == 1 and t.isalpha()):
        return False
    if t in _ABBREV_UNIT:
        nxt = re.search(r"\S", report[m.end():block_end])
        return bool(nxt and nxt.group(0).isupper())
    return True


def sentences(report: str, spans: list[Span] | None = None) -> list[Sent]:
    spans = clinical_spans(report) if spans is None else spans
    out = []
    for sp in spans:
        for bs, be in _blocks(report, sp.start, sp.end):
            pos = bs
            for m in END_RX.finditer(report, bs, be):
                if not _is_real_end(report, m, be):
                    continue
                seg = report[pos:m.end()]
                lead = len(seg) - len(seg.lstrip())
                if re.search(r"[A-Za-z]", seg):
                    out.append(Sent(pos + lead, m.end(), True, sp.kind))
                pos = m.end()
            tail = report[pos:be]
            if re.search(r"[A-Za-z]", tail):
                lead = len(tail) - len(tail.lstrip())
                out.append(Sent(pos + lead, pos + len(tail.rstrip()), False, sp.kind))
    return out


def stext(report: str, s: Sent) -> str:
    return report[s.start:s.end]


# ----------------------------------------------------------------------------
# Mention polarity
# ----------------------------------------------------------------------------

def mention_status(text: str, ms: int, me: int) -> str:
    """'pos' (asserted), 'neg' (negated) or 'hyp' (hedged / clinical question)
    for the mention text[ms:me] inside one sentence."""
    pre = text[:ms]
    resets = list(RESET_RX.finditer(pre))
    if resets:
        pre = pre[resets[-1].end():]
    pre = pre[-60:]
    near = pre.rsplit(",", 1)[-1][-30:]
    post = POST_CUT_RX.split(text[me:me + 45], maxsplit=1)[0]

    if POST_HYP_RX.search(post):
        return "hyp"
    neg_pos = max([m.end() for m in NEG_FAR_RX.finditer(pre)] +
                  [len(pre) - len(near) + m.end() for m in NEG_NEAR_RX.finditer(near)] +
                  [-1])
    hyp_pos = max([m.end() for m in HYP_PRE_RX.finditer(pre)] + [-1])
    if neg_pos >= 0 or hyp_pos >= 0:
        return "neg" if neg_pos > hyp_pos else "hyp"
    if POST_NEG_RX.search(post):
        return "neg"
    return "pos"


def mentions_in(text: str, finding: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), mention_status(text, m.start(), m.end()))
            for m in FINDING_RX[finding].finditer(text)]


def other_findings(text: str, finding: str) -> list[str]:
    return [f for f, rx in FINDING_RX.items() if f != finding and rx.search(text)]


def finding_absent_everywhere(report: str, finding: str) -> bool:
    for s in sentences(report):
        if any(st != "neg" for _, _, st in mentions_in(stext(report, s), finding)):
            return False
    return True


def finding_mentioned_anywhere(report: str, finding: str) -> bool:
    """Any mention, negated or not, anywhere in the report (all sections)."""
    return bool(FINDING_RX[finding].search(normalize_text(report)))


def finding_non_negated_anywhere(report: str, finding: str) -> bool:
    return not finding_absent_everywhere(report, finding)


# ----------------------------------------------------------------------------
# Generic validation
# ----------------------------------------------------------------------------

def is_meaningfully_different(original: str, modified: str) -> bool:
    return bool(modified) and normalize_text(original) != normalize_text(modified)


def deidentification_preserved(original: str, modified: str) -> bool:
    return original.count("___") == modified.count("___")


