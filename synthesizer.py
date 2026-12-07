#!/usr/bin/env python3
"""
CDEA synthetic error-injection pipeline (v3).

Each edited report gets one error: laterality, severity, fabrication or missing.

- Edits only touch FINDINGS / IMPRESSION / WET READ or unlabeled body text,
  never INDICATION, HISTORY, COMPARISON, TECHNIQUE etc. Edits work on char
  spans of the raw report; headers are never part of a sentence span.
- Laterality: swap left/right in every sentence that mentions a CheXpert-positive
  lateralizable finding, all at once, so "left greater than right" stays
  consistent. Skip sentences with devices, a second finding, or one-sided
  anatomy (middle lobe, lingula, aortic, azygos).
- Severity: the grade word has to modify a positive mention (same clause,
  <=5 words before, not a range). All mentions change together; new grades come
  from the corpus vocab for that finding; a/an is fixed.
- Fabrication: only findings CheXpert leaves blank (not negated ones). The
  sentence goes at a random boundary in the clinical text and is rejected if it
  has other findings/devices, negation, numbers, comparisons or ___ placeholders.
- Deterministic: RNGs keyed on (seed, study, type), Ollama seed set. Runs that
  differ only in --test_model differ only in test-split fabrication wording.
- Rebalancing is per split by stable hash, so a smaller selection is a subset.
- LLM failures are logged per model, transport errors vs validation failures.
"""
from __future__ import annotations

from collections import Counter
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
import argparse
import concurrent.futures
import json
import pandas as pd
import random
from lexicon import (
    KEEP_COLS, LABELS, LATERALIZABLE, MIN_VIABLE_ROWS, REMOVABLE, SEED, SEVERITY_FINDINGS,
    SEV_RANK, TARGET_DISTRIBUTION, TRAIN_FRAC, VAL_FRAC)
from errors import (
    build_donor_pools, build_severity_vocab, fabrication_candidates, fabrication_spec,
    make_fabrication_error, make_laterality_error, make_missing_error, make_severity_error,
    prompt_fab_sentence)
from io_utils import build_image_index, get_confirmed_present, load_chexpert, load_reports
from report_text import deidentification_preserved, normalize_text, rng_for, stable_key

# ----------------------------------------------------------------------------
# Rebalancing (per split, stable selection)
# ----------------------------------------------------------------------------

def rebalance_split(df: pd.DataFrame, target: dict[str, float]):
    counts = {c: int(df[c].sum()) for c in target}
    zero = [c for c in target if counts[c] == 0]
    implied = {c: counts[c] / target[c] for c in target if counts[c] > 0 and target[c] > 0}
    anchors = {c: v for c, v in implied.items() if counts[c] >= MIN_VIABLE_ROWS}
    limiting = anchors or implied
    feasible = int(min(limiting.values())) if limiting else 0
    lim_cat = min(limiting, key=limiting.get) if limiting else None

    keep, achieved, err_order = [], {}, []
    for c in sorted(target, key=lambda c: c == "consistent"):     # error classes first
        if c in zero:
            achieved[c] = 0
            continue
        n = int(round(target[c] * feasible))
        avail = df[df[c] == 1]
        if c == "consistent":
            # Paired design: the consistent rows are the unedited originals of
            # studies whose error rows were selected (types interleaved), so every
            # class comes from the same kind of report. Top up with other
            # studies only if there are not enough pairs.
            by_study = dict(zip(avail["image_id"], avail.index))
            chosen, used = [], set()
            for _, i in sorted(err_order):
                sid_ = df.at[i, "image_id"]
                if sid_ in by_study and sid_ not in used:
                    used.add(sid_)
                    chosen.append(by_study[sid_])
            paired = len(chosen[:n])
            rest = sorted((i for i in avail.index if df.at[i, "image_id"] not in used),
                          key=lambda i: stable_key(SEED, df.at[i, "image_id"], c))
            chosen = (chosen + rest)[:n]
            keep.extend(chosen)
            achieved[c] = len(chosen)
            achieved["consistent_paired"] = paired
            continue
        # Spread selection across groups: for fabrication a group is the
        # normalized sentence (first copies of every sentence are taken before
        # any repeats); for severity it is the edit direction (up/down are
        # interleaved). Other classes have a single group, i.e. plain hashing.
        h = {i: stable_key(SEED, df.at[i, "image_id"], c) for i in avail.index}
        rank, seen = {}, Counter()
        for i in sorted(avail.index, key=h.get):
            g = df.at[i, "_grp"] if "_grp" in df.columns else ""
            rank[i] = seen[g]
            seen[g] += 1
        order = sorted(avail.index, key=lambda i: (rank[i], h[i]))
        chosen = order[:n]
        keep.extend(chosen)
        achieved[c] = len(chosen)
        err_order.extend(((k, h[i]), i) for k, i in enumerate(chosen))
    out = df.loc[sorted(keep)]
    total = max(len(out), 1)
    report = {
        "feasible_total": feasible,
        "excluded_categories": zero,
        "limiting_factor": lim_cat,
        "consistent_paired": achieved.get("consistent_paired", 0),
        "categories": {c: {"available": counts[c], "target_pct": 100 * target[c],
                           "achieved_count": achieved[c],
                           "achieved_pct": 100 * achieved[c] / total}
                       for c in target},
    }
    return out, report


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------

SKIP_KEYS = [
    "lat_no_candidate", "lat_no_clean_target",
    "sev_no_candidate", "sev_no_clean_target",
    "fab_no_candidate", "fab_contradiction", "fab_no_insertion_point", "fab_no_donor", "fab_llm_error",
    "fab_validation_failed",
    "miss_no_candidate", "miss_compound_sentence", "miss_no_mention",
    "miss_would_empty_section", "miss_would_empty_report", "miss_residual_mention",
    "study_error",
]


def make_row(sid, text, split, label, grp=""):
    row = {"image_id": sid, "text": text, "split": split, "_grp": grp}
    row.update({c: int(c == label) for c in LABELS})
    return row


def process_study(sid, report, label_row, split, gen_model, vocab, args, donor_pools=None):
    rows, log, skipped = [], [], Counter()
    fab_info = None
    present = get_confirmed_present(label_row)
    rows.append(make_row(sid, report, split, "consistent"))
    base = {"sid": sid, "split": split, "orig_full": report}

    # Laterality
    lat_c = [f for f in present if f in LATERALIZABLE]
    if not lat_c:
        skipped["lat_no_candidate"] += 1
    else:
        mod, f, n = make_laterality_error(report, lat_c, rng_for(SEED, sid, "laterality"))
        if mod:
            rows.append(make_row(sid, mod, split, "laterality"))
            log.append({**base, "type": "laterality", "finding": f,
                        "n_sentences": n, "mod_full": mod})
        else:
            skipped["lat_no_clean_target"] += 1

    # Severity
    sev_c = [f for f in present if f in SEVERITY_FINDINGS]
    if not sev_c:
        skipped["sev_no_candidate"] += 1
    else:
        res = make_severity_error(report, sev_c, vocab, rng_for(SEED, sid, "severity"))
        if res:
            mod, f, old, new, n = res
            direction = "up" if SEV_RANK[new] > SEV_RANK[old] else "down"
            rows.append(make_row(sid, mod, split, "severity", direction))
            log.append({**base, "type": "severity", "finding": f, "old": old,
                        "new": new, "n_mentions": n, "mod_full": mod})
        else:
            skipped["sev_no_clean_target"] += 1

    # Fabrication
    fab_c = fabrication_candidates(label_row, report)
    if not fab_c:
        skipped["fab_no_candidate"] += 1
    else:
        rng = rng_for(SEED, sid, "fabrication")
        f = rng.choice(fab_c)
        spec = fabrication_spec(f, vocab, rng)
        source = args.test_fab_source if (split == "test" and args.test_fab_source) else args.fab_source
        donor = donor_pools[split].get(f, []) if source == "donor" else None
        if source == "donor":
            gen_model = "donor"
        mod, info, status = make_fabrication_error(
            report, f, spec, gen_model, sid, rng, args.fab_retries, args.llm_timeout, donor)
        fab_info = {"model": gen_model, "status": status or "ok",
                    "rejects": info.get("rejects", [])}
        if mod and deidentification_preserved(report, mod):
            rows.append(make_row(sid, mod, split, "fabrication",
                                 normalize_text(info["sentence"]).lower()))
            log.append({**base, "type": "fabrication", "finding": f,
                        "gen_model": gen_model, "spec": spec, **info, "mod_full": mod})
        else:
            skipped[status or "fab_validation_failed"] += 1

    # Missing
    miss_c = [f for f in present if f in REMOVABLE]
    if not miss_c:
        skipped["miss_no_candidate"] += 1
    else:
        rng = rng_for(SEED, sid, "missing")
        order = list(miss_c)
        rng.shuffle(order)
        reasons = []
        for f in order:
            mod, n = make_missing_error(report, f)
            if mod:
                rows.append(make_row(sid, mod, split, "missing"))
                log.append({**base, "type": "missing", "finding": f,
                            "n_sentences": n, "mod_full": mod})
                break
            reasons.append(n)
        else:
            skipped[f"miss_{reasons[0]}"] += 1

    return rows, log, skipped, fab_info


def build_dataset(args: argparse.Namespace):
    out_dir = Path(args.out)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    print("Building image index...")
    image_ids = build_image_index(args.images, metadata_csv=args.metadata)
    print("\nLoading reports...")
    reports = load_reports(args.reports)
    print("\nLoading CheXpert labels...")
    chex = load_chexpert(args.chexpert)

    common = sorted(sid for sid in reports if sid in chex.index and sid in image_ids)
    print(f"\nStudies with report + labels + image: {len(common):,}")
    if not common:
        return
    if args.n and args.n < len(common):
        common = sorted(random.Random(SEED).sample(common, args.n))
    print(f"Processing: {len(common):,} studies")

    # Subject-level split, deterministic regardless of PYTHONHASHSEED.
    if "subject_id" in chex.columns:
        subj = chex["subject_id"].dropna().astype(str).str.replace(r"\.0$", "", regex=True).to_dict()
    else:
        subj = {}
    subjects = sorted({subj.get(s, s) for s in common})
    random.Random(SEED).shuffle(subjects)
    n_tr, n_va = int(TRAIN_FRAC * len(subjects)), int(VAL_FRAC * len(subjects))
    split_of_subj = {s: "train" for s in subjects[:n_tr]}
    split_of_subj.update({s: "val" for s in subjects[n_tr:n_tr + n_va]})

    def get_split(sid):
        return split_of_subj.get(subj.get(sid, sid), "test")

    print("\nLearning per-finding severity vocabulary from the corpus...")
    vocab, vocab_counts = build_severity_vocab(reports[s] for s in common)
    by_split = defaultdict(list)
    for s_ in common:
        by_split[get_split(s_)].append(reports[s_])
    donor_pools = build_donor_pools(by_split)
    for sp, pool in sorted(donor_pools.items()):
        print(f"  donor sentences [{sp}]: " + ", ".join(f"{f} {len(v):,}" for f, v in sorted(pool.items())))
    for f in SEVERITY_FINDINGS:
        print(f"  {f:<17}: {vocab[f]}")

    rows, skipped = [], Counter()
    fab_by_model = defaultdict(Counter)
    fab_rejects = defaultdict(Counter)
    fab_sentences = defaultdict(Counter)
    sev_transitions, lat_findings, miss_findings = Counter(), Counter(), Counter()

    def work(sid):
        split = get_split(sid)
        gen_model = args.test_model if (split == "test" and args.test_model) else args.model
        try:
            return process_study(sid, reports[sid], chex.loc[sid], split, gen_model, vocab, args,
                                 donor_pools)
        except Exception as e:  # noqa: BLE001
            return [], [{"sid": sid, "type": "error", "message": repr(e)}], Counter(study_error=1), None

    log_path = out_dir / "logs" / "synthesis_log.jsonl"
    with open(log_path, "w", encoding="utf-8") as logf, \
         concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r, log, sk, fab in tqdm(ex.map(work, common), total=len(common),
                                    desc=f"Synthesizing ({args.workers} workers)"):
            rows.extend(r)
            skipped.update(sk)
            if fab:
                fab_by_model[fab["model"]][fab["status"]] += 1
                fab_rejects[fab["model"]].update(fab["rejects"])
            for e in log:
                logf.write(json.dumps(e) + "\n")
                t = e.get("type")
                if t == "fabrication":
                    fab_sentences[e["gen_model"]][normalize_text(e["sentence"]).lower()] += 1
                elif t == "severity":
                    sev_transitions[f'{e["finding"]}: {e["old"]}->{e["new"]}'] += 1
                elif t == "laterality":
                    lat_findings[e["finding"]] += 1
                elif t == "missing":
                    miss_findings[e["finding"]] += 1

    for r in rows:                      # uniform normalization, every row
        r["text"] = normalize_text(r["text"])
    rows.sort(key=lambda r: (r["image_id"], [r[c] for c in LABELS]))
    raw_df = pd.DataFrame(rows)
    raw_counts = {c: int(raw_df[c].sum()) for c in LABELS}

    parts, reb = [], {}
    for sp in ["train", "val", "test"]:
        part, rep = rebalance_split(raw_df[raw_df["split"] == sp].reset_index(drop=True),
                                    TARGET_DISTRIBUTION)
        parts.append(part)
        reb[sp] = rep
    bal = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)

    for sp in ["train", "val", "test"]:
        bal[bal["split"] == sp][KEEP_COLS].to_csv(out_dir / f"{sp}.csv", index=False)
    bal[KEEP_COLS + ["split"]].to_csv(out_dir / "full_dataset.csv", index=False)

    # -- Console summary ----------------------------------------------------
    print("\n" + "=" * 70)
    print(f"Raw rows: {len(raw_df):,}   Balanced rows: {len(bal):,}")
    print("Raw label counts:", raw_counts)
    for sp, rep in reb.items():
        cats = rep["categories"]
        print(f"\n[{sp}] feasible_total={rep['feasible_total']:,} "
              f"limiting={rep['limiting_factor']} excluded={rep['excluded_categories']} "
              f"consistent_paired={rep['consistent_paired']:,}")
        for c, i in cats.items():
            print(f"  {c:<12} avail {i['available']:>7,}  kept {i['achieved_count']:>6,} "
                  f"({i['achieved_pct']:.1f}% vs {i['target_pct']:.0f}%)")
    sel = {}
    for sp in ["train", "val", "test"]:
        b = bal[bal["split"] == sp]
        fb, sv = b[b["fabrication"] == 1], b[b["severity"] == 1]
        sel[sp] = {"fabrication_unique_sentences": int(fb["_grp"].nunique()),
                   "fabrication_rows": int(len(fb)),
                   "fabrication_top_sentence_share": float(fb["_grp"].value_counts(normalize=True).max()) if len(fb) else 0.0,
                   "severity_direction": {k: int(v) for k, v in sv["_grp"].value_counts().items()}}
        print(f"[{sp}] selected fabrication: {sel[sp]['fabrication_unique_sentences']:,} unique / "
              f"{sel[sp]['fabrication_rows']:,} rows; severity direction {sel[sp]['severity_direction']}")
    print("\nSkip reasons:")
    for k in SKIP_KEYS:
        if skipped.get(k):
            print(f"  {k:<26}: {skipped[k]:,}")
    print("\nFabrication outcome by generator:")
    for m, c in fab_by_model.items():
        tot = sum(c.values())
        uniq = len(fab_sentences[m])
        acc = sum(fab_sentences[m].values())
        print(f"  {m}: {dict(c)}  (success {c['ok'] / max(tot, 1):.1%}; "
              f"unique sentences {uniq:,}/{acc:,})")

    stats = {
        "script_version": "v4.0",
        "seed": SEED,
        "args": {k: v for k, v in vars(args).items()},
        "generation_methods": {
            "laterality": "deterministic; all side-words in every sentence mentioning the "
                          "target finding swapped together; clinical sections only",
            "severity": "deterministic; corpus-derived grade vocabulary; all mentions of "
                        "the finding with that grade changed together",
            "missing": "deterministic sentence deletion; compound/section-emptying "
                       "deletions rejected; residual-mention check",
            "fabrication": "LLM one sentence for a CheXpert-unmentioned finding with "
                           "sampled location/grade; inserted at a random clinical "
                           "sentence boundary",
        },
        "cross_generator": {
            "train_val_model": args.model,
            "test_model": args.test_model or args.model,
            "note": "Only test-split fabrication wording depends on --test_model; all "
                    "targets, specs, positions and other error types are identical "
                    "across runs with the same seed.",
        },
        "normalization": "uniform whitespace collapse on ALL rows",
        "raw_label_counts": raw_counts,
        "qc_skip_reason_counts": {k: skipped.get(k, 0) for k in SKIP_KEYS},
        "fabrication_by_model": {m: dict(c) for m, c in fab_by_model.items()},
        "fabrication_reject_reasons": {m: dict(c) for m, c in fab_rejects.items()},
        "fabrication_diversity": {
            m: {"accepted": sum(c.values()), "unique": len(c),
                "top_10": c.most_common(10)} for m, c in fab_sentences.items()},
        "severity_vocab": vocab,
        "severity_vocab_counts": vocab_counts,
        "severity_transitions_top_30": sev_transitions.most_common(30),
        "laterality_findings": dict(lat_findings),
        "missing_findings": dict(miss_findings),
        "rebalance": reb,
        "selected_diversity": sel,
        "studies_processed": len(common),
        "total_rows_after_rebalancing": len(bal),
    }
    with open(out_dir / "synthesis_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    write_methods_appendix(out_dir / "methods_appendix.txt", vocab)
    print(f"\nOutput: {out_dir}/   Log: {log_path}")


def write_methods_appendix(path: Path, vocab: dict):
    ex = ("FINAL REPORT\nINDICATION: Cough.\n\nFINDINGS: There is a small left "
          "pleural effusion. No pneumothorax. Heart size is normal.\n\n"
          "IMPRESSION: Small left pleural effusion.\n")
    lat, _, _ = make_laterality_error(ex, ["Pleural Effusion"], random.Random(0))
    sev = make_severity_error(ex, ["Pleural Effusion"], vocab, random.Random(0))
    miss, _ = make_missing_error(ex, "Pleural Effusion")
    with open(path, "w", encoding="utf-8") as f:
        f.write("CDEA SYNTHETIC ERROR GENERATION -- METHODS (v3)\n" + "=" * 60 + "\n\n")
        f.write("Edits are restricted to FINDINGS, IMPRESSION, WET READ and unlabeled "
                "report body; administrative sections are never edited.\n\n")
        f.write("LATERALITY: every left/right in each sentence mentioning the target "
                "(CheXpert-positive) finding is swapped, across all sections.\n  -> "
                f"{lat!r}\n\n")
        f.write("SEVERITY: grade words attached to positive mentions of the finding are "
                "replaced by a grade >=2 ordinal levels away, drawn from the corpus "
                "vocabulary for that finding; all such mentions change together.\n  -> "
                f"{sev[0] if sev else None!r}\n\n")
        f.write("MISSING: every sentence with a non-negated mention is deleted; rejected "
                "if a sentence also mentions another finding/device, if a section would "
                "be emptied, or if any non-negated mention remains.\n  -> "
                f"{miss!r}\n\n")
        f.write("FABRICATION: one LLM sentence asserting a finding CheXpert leaves "
                "unmentioned, inserted at a random sentence boundary in the clinical "
                "text, or replacing a whole-report normal statement; skipped when the "
                "report contains a statement the finding would contradict. Prompt template:\n" + prompt_fab_sentence("{grade} {location} {finding}", "{report clinical text}", "{random style hint}") + "\n")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="CDEA synthetic dataset builder (v3)")
    p.add_argument("--reports", required=True)
    p.add_argument("--chexpert", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--metadata", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--model", default="mistral")
    p.add_argument("--test_model", default=None)
    p.add_argument("--fab_source", choices=["donor", "llm"], default="donor",
                   help="fabrication text: real sentences from other reports (donor) or LLM")
    p.add_argument("--test_fab_source", choices=["donor", "llm"], default=None,
                   help="override --fab_source for the test split (e.g. llm for an AI-written test set)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fab_retries", type=int, default=2,
                   help="Extra LLM attempts per study if a sentence fails validation")
    p.add_argument("--llm_timeout", type=int, default=120)
    return p.parse_args(argv)


if __name__ == "__main__":
    build_dataset(parse_args())
