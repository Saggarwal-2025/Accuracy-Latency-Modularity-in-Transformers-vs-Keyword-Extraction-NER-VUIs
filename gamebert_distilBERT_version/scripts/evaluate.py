"""Score a GAMEBERT model on labelled sentences (Chatette / Rasa NLU JSON).

    python scripts/evaluate.py --model model --data my_test.rasa.json

Reports, overall and per intent:
  exact          share of sentences where every word's label is right
  fp_rate        share of sentences with at least one predicted entity that is wrong (false positive)
  precision / recall / F1 per entity type (exact span match)
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gamebert import GameBert, to_spans, word_tags  # noqa: E402

TYPES = ["ACTION", "TARGET", "CORRECTION"]


def score(pairs):
    n = exact = fp_sent = 0
    c = {t: collections.Counter() for t in TYPES}
    for gold, pred in pairs:
        g, p = set(to_spans(gold)), set(to_spans(pred))
        n += 1; exact += gold == pred; fp_sent += bool(p - g)
        for t in TYPES:
            gt, pt = {s for s in g if s[0] == t}, {s for s in p if s[0] == t}
            c[t]["tp"] += len(gt & pt); c[t]["fp"] += len(pt - gt); c[t]["fn"] += len(gt - pt)
    out = {"n": n, "exact": exact / n, "fp_rate": fp_sent / n}
    for t in TYPES:
        tp, fp, fn = c[t]["tp"], c[t]["fp"], c[t]["fn"]
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out[t] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "support": tp + fn}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", help="optional JSON file for the full results")
    a = ap.parse_args()
    exs = [e for p in a.data for e in json.load(open(p, encoding="utf-8"))["rasa_nlu_data"]["common_examples"] if e["text"].strip()]
    gold = [word_tags(e["text"], e.get("entities", []))[1] for e in exs]
    preds = [r["tags"] for r in GameBert(a.model).tag_batch([e["text"] for e in exs])]
    by_intent = collections.defaultdict(list)
    for e, g, p in zip(exs, gold, preds):
        by_intent[e.get("intent", "")].append((g, p))
    res = {"overall": score(list(zip(gold, preds))), "per_intent": {k: score(v) for k, v in sorted(by_intent.items())}}
    o = res["overall"]
    print(f"{o['n']} sentences  exact {o['exact']:.3f}  FP rate {o['fp_rate']:.3f}")
    for t in TYPES:
        print(f"  {t:10s} P {o[t]['precision']:.3f}  R {o[t]['recall']:.3f}  F1 {o[t]['f1']:.3f}  (n={o[t]['support']})")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
