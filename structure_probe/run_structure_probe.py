#!/usr/bin/env python3
"""Run GAMEBERT over the Chatette-generated structure probe and write diagnostics.

Input : generated/train/*.json   (Chatette Rasa-NLU output of gamebert_structure_probe.chatette)
Output: results/structure_probe_results.json   every metric, per probe
        results/predictions.jsonl              every sentence with gold and predicted word labels
        results/summary.csv                    one row per probe
        results/probe_tables.md                Markdown tables + failure examples

Scoring convention (identical to how GAMEBERT was trained, see
macroroni/deprecated/dataset/tokenize_align.py): the sentence is split on
whitespace, the words are fed with is_split_into_words=True, and the label of a
word is the prediction on its FIRST WordPiece.  Gold word labels come from
Chatette's character offsets (a word belongs to an entity if their character
spans overlap, so "pipe." is a TARGET word), not from the keyword heuristic of
convert_token.py.

Usage:
    python run_structure_probe.py --model Saggarwal/GAMEBERT
    python run_structure_probe.py --model /path/to/token_bert
"""
import argparse
import collections
import random
import re
import csv
import glob
import json
import os
import string
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
TYPES = ["ACTION", "TARGET", "CORRECTION"]
ENTITY2TYPE = {"action": "ACTION", "target": "TARGET", "correction_connector": "CORRECTION"}
SHORT = {"O": "O", "B-ACTION": "B-ACT", "I-ACTION": "I-ACT", "B-TARGET": "B-TGT",
         "I-TARGET": "I-TGT", "B-CORRECTION": "B-COR", "I-CORRECTION": "I-COR"}
PUNCT = set(string.punctuation)
CONTROL = "P00_control_in_distribution"
RULES_FILE = os.path.join(HERE, "probe_rules.chatette")
FAILURE_SAMPLE_SEED = 20261114

# family, one-line description, hypothesis being tested
PROBE_INFO = {
    "P00_control_in_distribution": ("control", "the nine training structures, same vocabulary", "ceiling: should match the 0.97 F1 of the held-out split"),
    "P01_bare_action_target": ("A carrier phrase", "A [p] T with no preamble and no request phrase", "action still found; target position after a bare action is unseen"),
    "P02_prefix_without_request": ("A carrier phrase", "name/greeting directly followed by A [p] T", "the request phrase is a cue the model may depend on"),
    "P03_vocative_suffix": ("A carrier phrase", "character name after the command", "trailing name tagged TARGET"),
    "P04_politeness_suffix": ("A carrier phrase", "please / now / thanks after the command", "trailing O-words absorbed into TARGET"),
    "P05_name_between_request_and_action": ("A carrier phrase", "request phrase, name, then action", "name tagged ACTION because it sits in the action slot"),
    "P06_two_actions_conjoined": ("B coordination", "A and/then A (no correction)", "conjunction tagged CORRECTION; training only has A C A"),
    "P07_two_targets_conjoined": ("B coordination", "A T and/plus T (no correction)", "conjunction tagged CORRECTION; training only has T C T"),
    "P08_three_actions_sequence": ("B coordination", "A conj A conj A", "second and third action degrade"),
    "P09_correction_before_command": ("C correction position", "C before any entity", "connector missed or following action mistyped"),
    "P10_dangling_final_correction": ("C correction position", "C at the end, nothing after", "connector missed"),
    "P11_correction_repeats_action_and_target": ("C correction position", "A T C A T", "post-correction action tagged TARGET (after T C training expects T)"),
    "P12_correction_from_action_to_target": ("C correction position", "A C p T", "post-correction target tagged ACTION (after A C training expects A)"),
    "P13_double_action_correction": ("C correction position", "A C A C A", "third action degrades"),
    "P14_correction_only": ("C correction position", "connector alone", "connector tagged ACTION (first entity slot)"),
    "P15_negated_command": ("D negation", "don't / never A", "negation words tagged CORRECTION (not, never)"),
    "P16_exclusion_but_not": ("D negation", "A T but not / except T", "exclusion words tagged CORRECTION"),
    "P17_adjective_before_target": ("E noun phrase", "A det ADJ T", "adjective absorbed into TARGET or breaks the span"),
    "P18_quantifier_before_target": ("E noun phrase", "A QUANT T", "quantifier absorbed into TARGET; 'one of the' -> CORRECTION"),
    "P19_first_person_leadin": ("F lead-in", "i think / let's / we should A", "'i think' tagged CORRECTION ('i mean' prior)"),
    "P20_question_leadin": ("F lead-in", "is it possible to / what about A", "lead-in words tagged ACTION or action missed"),
    "P21_filler_between_entities": ("G disfluency", "filler between A and T, or 3 fillers in a row", "filler breaks the A/T link; 'uh' tagged CORRECTION"),
    "P22_false_start_repetition": ("G disfluency", "can you can you A / the the T", "repeated function words tagged entity"),
    "P23_filler_before_correction": ("G disfluency", "A um C A", "filler merged into the correction span"),
    "P24_whisper_punctuation": ("H surface form", "commas, full stops, ? and !", "punctuation words tagged entity; spans broken"),
    "P25_target_only": ("I no action", "T alone", "target tagged ACTION (first entity slot)"),
    "P26_target_before_action": ("I no action", "p T [R] A", "roles swapped by position"),
    "P27_character_name_as_target": ("J name as target", "A <character name>", "name tagged O (names only ever seen as prefixes)"),
    "P28_narrative_clause": ("K embedding", "subordinate clause before/after the command", "clause words tagged entity"),
    "P29_game_chatter": ("K embedding", "exclamations around the command", "'oh no' tagged CORRECTION; chatter tagged ACTION"),
}


# ----------------------------------------------------------------------------- gold
def gold_word_labels(text, entities):
    words = text.split()
    spans, pos = [], 0
    for w in words:
        s = text.index(w, pos)
        spans.append((s, s + len(w)))
        pos = s + len(w)
    labels = ["O"] * len(words)
    for ent in sorted(entities, key=lambda d: d["start"]):
        assert text[ent["start"]:ent["end"]] == ent["value"], (text, ent)
        t = ENTITY2TYPE[ent["entity"]]
        hit = False
        for i, (s, e) in enumerate(spans):
            if s < ent["end"] and e > ent["start"]:
                assert labels[i] == "O", ("overlapping entities", text, ent)
                labels[i] = ("I-" if hit else "B-") + t
                hit = True
        assert hit, ("entity covers no word", text, ent)
    return words, labels


def to_spans(labels):
    """BIO -> [(type, start, end_inclusive)], seqeval default (lenient) semantics."""
    out, cur = [], None
    for i, lab in enumerate(labels):
        if lab == "O":
            if cur:
                out.append(tuple(cur))
            cur = None
            continue
        prefix, t = lab.split("-", 1)
        if prefix == "B" or cur is None or cur[0] != t:
            if cur:
                out.append(tuple(cur))
            cur = [t, i, i]
        else:
            cur[2] = i
    if cur:
        out.append(tuple(cur))
    return out


def bio_violations(labels):
    n, prev = 0, "O"
    for lab in labels:
        if lab.startswith("I-") and (prev == "O" or prev[2:] != lab[2:]):
            n += 1
        prev = lab
    return n


# ----------------------------------------------------------------------------- model
def predict(model, tok, id2label, word_lists, device, batch_size=256):
    preds, subword_records = [], []
    for i in range(0, len(word_lists), batch_size):
        batch = word_lists[i:i + batch_size]
        enc = tok(batch, is_split_into_words=True, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
        arg = logits.argmax(-1).cpu().numpy()
        for b, words in enumerate(batch):
            wids = enc.word_ids(b)
            toks = tok.convert_ids_to_tokens(enc["input_ids"][b])
            labels = ["O"] * len(words)
            seen = set()
            recs = []
            for ti, wid in enumerate(wids):
                if wid is None:
                    continue
                lab = id2label[int(arg[b, ti])]
                first = wid not in seen
                if first:
                    seen.add(wid)
                    labels[wid] = lab
                recs.append((toks[ti], wid, first, lab))
            if len(seen) != len(words):  # truncation safety; never expected here
                raise RuntimeError(f"not every word received a label: {words}")
            preds.append(labels)
            subword_records.append(recs)
    return preds, subword_records


# ----------------------------------------------------------------------------- probe aliases
def parse_intent_alias_refs(path):
    """intent name -> set of ~[alias] names referenced in that intent's rule lines."""
    refs, current = {}, None
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("//"):
                continue
            if not line[0].isspace():
                m = re.match(r"^%\[([^\]]+)\]", line)
                current = m.group(1) if m else None
                if current:
                    refs[current] = set()
                continue
            if current:
                refs[current].update(re.findall(r"~\[([^\]?#]+)\??\]", line))
    return refs


def parse_probe_aliases(path):
    """~[name] -> [entry, ...] for the aliases defined in probe_rules.chatette (not the preamble)."""
    aliases, current = {}, None
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("//"):
                continue
            if not line[0].isspace():
                m = re.match(r"^~\[([^\]]+)\]", line)
                current = m.group(1) if m and m.group(1) != "preamble" else None
                if current:
                    aliases[current] = []
                continue
            if current:
                aliases[current].append(line.strip())
    return aliases


def entry_occurrences(words, gold, entries):
    """Greedy longest-first search for alias entries as contiguous gold-O word runs.
    Returns [(entry, start, end_exclusive)]; consumed words are not reused."""
    low = [w.lower() for w in words]
    taken = [False] * len(words)
    found = []
    for entry in sorted(entries, key=lambda e: -len(e.split())):
        ew = entry.lower().split()
        k = len(ew)
        for i in range(len(low) - k + 1):
            if low[i:i + k] == ew and not any(taken[i:i + k]) and all(g == "O" for g in gold[i:i + k]):
                found.append((entry, i, i + k))
                for j in range(i, i + k):
                    taken[j] = True
    return found


def entity_signature(gold):
    """Multiset of gold entity types in order, e.g. 'A T C T'."""
    return " ".join({"ACTION": "A", "TARGET": "T", "CORRECTION": "C"}[t] for t, _, _ in to_spans(gold))


def alias_breakdown(rows, aliases):
    """Per alias entry that occurs in these rows: n sentences, sentence exact-match,
    share of occurrences where every word of the entry was predicted O, and the
    predicted type distribution over the entry's words."""
    stats = {}
    for r in rows:
        words, gold, pred = r["words"], r["gold"], r["pred"]
        for alias, entries in aliases.items():
            for entry, a, b in entry_occurrences(words, gold, entries):
                st = stats.setdefault((alias, entry), {"n": 0, "sent_ok": 0, "all_O": 0, "labels": collections.Counter()})
                st["n"] += 1
                st["sent_ok"] += gold == pred
                st["all_O"] += all(p == "O" for p in pred[a:b])
                for p in pred[a:b]:
                    st["labels"]["O" if p == "O" else p[2:]] += 1
    out = []
    for (alias, entry), st in stats.items():
        tot = sum(st["labels"].values())
        out.append({"alias": alias, "entry": entry, "n": st["n"],
                    "sentence_exact": st["sent_ok"] / st["n"],
                    "entry_all_O_rate": st["all_O"] / st["n"],
                    "pred_type_share": {k: round(v / tot, 3) for k, v in st["labels"].most_common()}})
    out.sort(key=lambda d: (d["entry_all_O_rate"], -d["n"]))
    return out


# ----------------------------------------------------------------------------- metrics
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def bootstrap_ci(flags, n_boot=2000, seed=0):
    a = np.asarray(flags, dtype=float)
    if len(a) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def last_span_per_class(words, labels):
    out = {t: None for t in TYPES}
    for t, s, e in to_spans(labels):
        out[t] = " ".join(words[s:e + 1]).lower()
    return out


def format_failure(words, gold, pred):
    parts = []
    for w, g, p in zip(words, gold, pred):
        parts.append(w if g == p else f"{w}[{SHORT[g]}>{SHORT[p]}]")
    return " ".join(parts)


def evaluate_group(rows):
    """rows: list of dicts with words, gold, pred, subwords, in_train."""
    n = len(rows)
    tok_correct = tok_total = 0
    sent_flags = []
    tp = collections.Counter(); fp = collections.Counter(); fn = collections.Counter()
    typology = collections.Counter()
    spurious_words = collections.Counter()
    o_word_conf = collections.Counter()
    ent_word_conf = collections.Counter()
    label_conf = collections.Counter()
    pair_conf = collections.Counter()
    legacy = {t: 0 for t in TYPES}
    legacy_all = 0
    violations = 0
    punct_sub = collections.Counter()
    nonfirst_sub = collections.Counter()
    failures = []
    pos_n = collections.Counter(); pos_ok = collections.Counter()
    start_n = collections.Counter(); start_ok = collections.Counter()

    for r in rows:
        words, gold, pred = r["words"], r["gold"], r["pred"]
        ok = gold == pred
        start_key = "entity_first" if gold[0] != "O" else "O_first"
        start_n[start_key] += 1
        start_ok[start_key] += ok
        seen_type = collections.Counter()
        pset_pos = set(to_spans(pred))
        for sp in to_spans(gold):
            seen_type[sp[0]] += 1
            key = f"{sp[0]}#{seen_type[sp[0]]}"
            pos_n[key] += 1
            pos_ok[key] += sp in pset_pos
        sent_flags.append(ok)
        tok_total += len(words)
        tok_correct += sum(g == p for g, p in zip(gold, pred))
        violations += bio_violations(pred)
        for w, g, p in zip(words, gold, pred):
            gc = "O" if g == "O" else g[2:]
            pc = "O" if p == "O" else p[2:]
            label_conf[(gc, pc)] += 1
            if g != p:
                pair_conf[(g, p)] += 1
                if g == "O":
                    o_word_conf[(w.lower(), pc)] += 1
                else:
                    ent_word_conf[(w.lower(), gc, pc)] += 1
        gs, ps = to_spans(gold), to_spans(pred)
        gset, pset = set(gs), set(ps)
        for sp in gs:
            if sp in pset:
                tp[sp[0]] += 1
                typology["correct"] += 1
            else:
                fn[sp[0]] += 1
                overl = [q for q in ps if q[1] <= sp[2] and q[2] >= sp[1]]
                if not overl:
                    typology["missed"] += 1
                elif any(q[0] == sp[0] for q in overl):
                    typology["boundary"] += 1
                else:
                    typology["wrong_type"] += 1
        for sp in ps:
            if sp not in gset:
                fp[sp[0]] += 1
                if not any(q[1] <= sp[2] and q[2] >= sp[1] for q in gs):
                    typology["spurious"] += 1
                    spurious_words[(" ".join(words[sp[1]:sp[2] + 1]).lower(), sp[0])] += 1
        lg, lp = last_span_per_class(words, gold), last_span_per_class(words, pred)
        all_ok = True
        for t in TYPES:
            if lg[t] == lp[t]:
                legacy[t] += 1
            else:
                all_ok = False
        legacy_all += all_ok
        for tokstr, wid, first, lab in r["subwords"]:
            if all(ch in PUNCT for ch in tokstr):
                punct_sub[lab] += 1
            if not first:
                nonfirst_sub[lab] += 1
        if not ok:
            failures.append((sum(g != p for g, p in zip(gold, pred)), format_failure(words, gold, pred)))

    random.Random(FAILURE_SAMPLE_SEED).shuffle(failures)
    per_type = {t: prf(tp[t], fp[t], fn[t]) for t in TYPES}
    micro = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    lo, hi = bootstrap_ci(sent_flags)
    gold_support = {t: tp[t] + fn[t] for t in TYPES}
    return {
        "n": n,
        "n_in_training_set": sum(r["in_train"] for r in rows),
        "sentence_exact": float(np.mean(sent_flags)) if n else None,
        "sentence_exact_ci95": [lo, hi],
        "token_accuracy": tok_correct / tok_total if tok_total else None,
        "span_micro": micro,
        "span_per_type": per_type,
        "gold_support": gold_support,
        "legacy_last_span_accuracy": {t: legacy[t] / n for t in TYPES} | {"all_classes": legacy_all / n},
        "error_typology": dict(typology),
        "bio_violations": violations,
        "label_confusion": {f"{g}->{p}": c for (g, p), c in sorted(label_conf.items())},
        "top_label_pair_errors": [(f"{g}->{p}", c) for (g, p), c in pair_conf.most_common(8)],
        "top_O_words_tagged_entity": [(w, t, c) for (w, t), c in o_word_conf.most_common(15)],
        "top_entity_words_mislabelled": [(w, g, p, c) for (w, g, p), c in ent_word_conf.most_common(15)],
        "top_spurious_spans": [(w, t, c) for (w, t), c in spurious_words.most_common(10)],
        "punctuation_subword_labels": dict(punct_sub),
        "non_first_subword_labels": dict(nonfirst_sub),
        "example_failures": [f for _, f in failures[:8]],
        "signature_counts": dict(collections.Counter(entity_signature(r["gold"]) for r in rows)),
        "span_accuracy_by_position": {k: {"n": pos_n[k], "exact": pos_ok[k] / pos_n[k]} for k in sorted(pos_n)},
        "sentence_exact_by_start": {k: {"n": start_n[k], "exact": start_ok[k] / start_n[k]} for k in sorted(start_n)},
    }


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Saggarwal/GAMEBERT")
    ap.add_argument("--data", default=os.path.join(HERE, "generated", "train"))
    ap.add_argument("--train-json", default=os.path.join(HERE, "..", "data", "output.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.data, "*.json")))
    if not files:
        sys.exit(f"no Chatette output under {args.data}; run build_probe_template.py and Chatette first")
    examples = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            examples.extend(json.load(fh)["rasa_nlu_data"]["common_examples"])
    with open(args.train_json, encoding="utf-8") as fh:
        train_texts = {e["text"] for e in json.load(fh)["rasa_nlu_data"]["common_examples"]}
    print(f"{len(examples)} probe sentences from {len(files)} file(s)")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model).to(args.device).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    rows = []
    for ex in examples:
        if not ex["text"].strip():
            continue
        words, gold = gold_word_labels(ex["text"], ex.get("entities", []))
        rows.append({"intent": ex["intent"], "text": ex["text"], "words": words, "gold": gold,
                     "in_train": ex["text"] in train_texts})
    t0 = time.time()
    preds, subs = predict(model, tok, id2label, [r["words"] for r in rows], args.device)
    print(f"inference: {len(rows)} sentences in {time.time() - t0:.1f}s on {args.device}")
    for r, p, s in zip(rows, preds, subs):
        r["pred"], r["subwords"] = p, s

    by_intent = collections.defaultdict(list)
    for r in rows:
        by_intent[r["intent"]].append(r)
    unknown = set(by_intent) - set(PROBE_INFO)
    if unknown:
        sys.exit(f"intents without PROBE_INFO entry: {unknown}")

    aliases = parse_probe_aliases(RULES_FILE)
    alias_refs = parse_intent_alias_refs(RULES_FILE)
    # control exact-match per entity signature, used as a difficulty-matched baseline
    ctrl_sig = collections.defaultdict(list)
    for r in by_intent[CONTROL]:
        ctrl_sig[entity_signature(r["gold"])].append(r["gold"] == r["pred"])
    ctrl_sig_rate = {k: float(np.mean(v)) for k, v in ctrl_sig.items()}

    results = {}
    for intent in sorted(by_intent):
        grp = by_intent[intent]
        results[intent] = evaluate_group(grp)
        fam, desc, hyp = PROBE_INFO[intent]
        matched = [ctrl_sig_rate[entity_signature(r["gold"])] for r in grp if entity_signature(r["gold"]) in ctrl_sig_rate]
        results[intent].update({
            "family": fam, "description": desc, "hypothesis": hyp,
            "matched_control_exact": float(np.mean(matched)) if matched else None,
            "matched_control_coverage": len(matched) / len(grp),
            "alias_entry_breakdown": alias_breakdown(grp, {a: e for a, e in aliases.items() if a in alias_refs.get(intent, ())}),
        })
    probe_rows = [r for r in rows if r["intent"] != CONTROL]
    aggregate = {"all_structural_probes": evaluate_group(probe_rows), "control": results[CONTROL]}
    ctrl_nonmem = [r for r in by_intent[CONTROL] if not r["in_train"]]
    aggregate["control_not_in_training_set"] = evaluate_group(ctrl_nonmem) if ctrl_nonmem else None

    out = {
        "model": args.model,
        "control_exact_by_signature": {k: {"n": len(v), "sentence_exact": ctrl_sig_rate[k]} for k, v in sorted(ctrl_sig.items())},
        "model_config": {"base": "google/bert_uncased_L-2_H-128_A-2", "labels": id2label},
        "device": args.device,
        "n_sentences": len(rows),
        "scoring": "whitespace words; first-subword label; gold from Chatette offsets; strict span match",
        "aggregate": aggregate,
        "probes": results,
    }
    with open(os.path.join(args.out, "structure_probe_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    with open(os.path.join(args.out, "predictions.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"intent": r["intent"], "text": r["text"], "words": r["words"],
                                 "gold": r["gold"], "pred": r["pred"], "correct": r["gold"] == r["pred"],
                                 "in_training_set": r["in_train"]}, ensure_ascii=False) + "\n")

    ctrl = results[CONTROL]
    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["probe", "family", "n", "sentence_exact", "ci_low", "ci_high", "delta_vs_control",
                    "matched_control_exact", "delta_vs_matched_control", "matched_coverage",
                    "token_acc", "span_f1_micro", "f1_action", "f1_target", "f1_correction",
                    "legacy_last_span_all", "missed", "spurious", "wrong_type", "boundary", "bio_violations"])
        for intent, r in results.items():
            ty = r["error_typology"]
            w.writerow([intent, r["family"], r["n"], f"{r['sentence_exact']:.4f}",
                        f"{r['sentence_exact_ci95'][0]:.4f}", f"{r['sentence_exact_ci95'][1]:.4f}",
                        f"{r['sentence_exact'] - ctrl['sentence_exact']:+.4f}",
                        "" if r["matched_control_exact"] is None else f"{r['matched_control_exact']:.4f}",
                        "" if r["matched_control_exact"] is None else f"{r['sentence_exact'] - r['matched_control_exact']:+.4f}",
                        f"{r['matched_control_coverage']:.2f}",
                        f"{r['token_accuracy']:.4f}", f"{r['span_micro']['f1']:.4f}",
                        f"{r['span_per_type']['ACTION']['f1']:.4f}", f"{r['span_per_type']['TARGET']['f1']:.4f}",
                        f"{r['span_per_type']['CORRECTION']['f1']:.4f}",
                        f"{r['legacy_last_span_accuracy']['all_classes']:.4f}",
                        ty.get("missed", 0), ty.get("spurious", 0), ty.get("wrong_type", 0), ty.get("boundary", 0),
                        r["bio_violations"]])

    write_tables(os.path.join(args.out, "probe_tables.md"), out)
    print("wrote", args.out)
    print(f"control sentence-exact {ctrl['sentence_exact']:.3f}  "
          f"all-probes {aggregate['all_structural_probes']['sentence_exact']:.3f}")


def write_tables(path, out):
    res, ctrl = out["probes"], out["probes"][CONTROL]
    L = []
    L.append("### Table 1 — per-probe scores (sorted by sentence exact-match)\n")
    L.append("| probe | family | n | sentence exact (95% CI) | Δ vs control | Δ vs matched control (coverage) | token acc | span F1 micro | F1 ACT | F1 TGT | F1 COR | legacy last-span |")
    L.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for intent, r in sorted(res.items(), key=lambda kv: kv[1]["sentence_exact"]):
        lo, hi = r["sentence_exact_ci95"]
        pt = r["span_per_type"]
        f = lambda t: f"{pt[t]['f1']:.3f}" if r["gold_support"][t] else "–"
        mc = ("–" if r["matched_control_exact"] is None
              else f"{r['sentence_exact'] - r['matched_control_exact']:+.3f} ({r['matched_control_coverage']:.0%})")
        L.append(f"| {intent} | {r['family']} | {r['n']} | {r['sentence_exact']:.3f} ({lo:.3f}–{hi:.3f}) | "
                 f"{r['sentence_exact'] - ctrl['sentence_exact']:+.3f} | {mc} | {r['token_accuracy']:.3f} | "
                 f"{r['span_micro']['f1']:.3f} | {f('ACTION')} | {f('TARGET')} | {f('CORRECTION')} | "
                 f"{r['legacy_last_span_accuracy']['all_classes']:.3f} |")
    L.append("\n### Table 2 — error typology per probe (gold spans: correct / boundary / wrong type / missed; predicted spans with no gold overlap: spurious)\n")
    L.append("| probe | gold spans | correct | boundary | wrong type | missed | spurious | BIO violations | top O-words tagged as entity |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for intent, r in sorted(res.items(), key=lambda kv: kv[1]["sentence_exact"]):
        ty = r["error_typology"]
        tot = sum(ty.get(k, 0) for k in ("correct", "boundary", "wrong_type", "missed"))
        top = ", ".join(f"{w}→{t} ×{c}" for w, t, c in r["top_O_words_tagged_entity"][:5]) or "–"
        L.append(f"| {intent} | {tot} | {ty.get('correct', 0)} | {ty.get('boundary', 0)} | {ty.get('wrong_type', 0)} | "
                 f"{ty.get('missed', 0)} | {ty.get('spurious', 0)} | {r['bio_violations']} | {top} |")
    L.append("\n### Table 3 — word-level confusion (gold rows → predicted columns, collapsed B/I), all structural probes\n")
    agg = out["aggregate"]["all_structural_probes"]["label_confusion"]
    cats = ["O"] + TYPES
    L.append("| gold \\ pred | " + " | ".join(cats) + " |")
    L.append("|---|" + "---:|" * len(cats))
    for g in cats:
        L.append(f"| {g} | " + " | ".join(str(agg.get(f'{g}->{p}', 0)) for p in cats) + " |")
    L.append("\n### Table 4 — control exact-match by entity signature (A=action, T=target, C=correction)\n")
    L.append("| signature | n | sentence exact |")
    L.append("|---|---:|---:|")
    for sig, d in out["control_exact_by_signature"].items():
        L.append(f"| {sig or '(none)'} | {d['n']} | {d['sentence_exact']:.3f} |")
    L.append("\n### Table 5 — probe-only phrases: how often every word of the phrase is predicted O (gold), and what it is predicted as otherwise\n")
    L.append("| probe | alias | phrase | n | all words O | sentence exact | predicted type share over the phrase's words |")
    L.append("|---|---|---|---:|---:|---:|---|")
    for intent, r in sorted(res.items()):
        for d in r["alias_entry_breakdown"]:
            if d["n"] < 15:
                continue
            share = ", ".join(f"{k} {v:.0%}" for k, v in d["pred_type_share"].items())
            L.append(f"| {intent} | ~[{d['alias']}] | {d['entry']} | {d['n']} | {d['entry_all_O_rate']:.2f} | {d['sentence_exact']:.2f} | {share} |")
    L.append("\n### Table 6 — exact-span accuracy of the k-th entity of each type (n in brackets)\n")
    keys = ["ACTION#1", "ACTION#2", "ACTION#3", "TARGET#1", "TARGET#2", "CORRECTION#1", "CORRECTION#2"]
    L.append("| probe | " + " | ".join(keys) + " |")
    L.append("|---|" + "---:|" * len(keys))
    for intent, r in sorted(res.items()):
        cells = []
        for k in keys:
            d = r["span_accuracy_by_position"].get(k)
            cells.append(f"{d['exact']:.2f} ({d['n']})" if d else "–")
        L.append(f"| {intent} | " + " | ".join(cells) + " |")
    L.append("\n### Table 7 — sentence exact-match split by whether the sentence starts with an entity word\n")
    fmt = lambda d: f"{d['exact']:.3f}" if d else "–"
    L.append("| probe | starts with entity: n | exact | starts with O-word: n | exact |")
    L.append("|---|---:|---:|---:|---:|")
    for intent, r in sorted(res.items()):
        e = r["sentence_exact_by_start"].get("entity_first"); o = r["sentence_exact_by_start"].get("O_first")
        L.append(f"| {intent} | {e['n'] if e else 0} | {fmt(e)} | {o['n'] if o else 0} | {fmt(o)} |")
    L.append("\n### Failure examples per probe (word[GOLD>PRED]; random sample of the failures, seed fixed)\n")
    for intent, r in sorted(res.items(), key=lambda kv: kv[1]["sentence_exact"]):
        L.append(f"**{intent}** — {r['description']}  \nhypothesis: {r['hypothesis']}  \n"
                 f"top label errors: {', '.join(f'{a} ×{c}' for a, c in r['top_label_pair_errors'][:5])}\n")
        for ex in r["example_failures"][:5]:
            L.append(f"- `{ex}`")
        L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
