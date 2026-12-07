"""Turn Chatette / Rasa NLU JSON into the tokenized training set.

    python scripts/build_dataset.py --src data/gamebert_train.rasa.json --out data/arrow

Steps:
  1. (optional, --sprinkle P) put random modifiers in front of a fraction P of targets, inside the target, so the model
     learns that a describing word belongs to the target from its position, not from the word itself. Words are drawn
     evenly from the lists in --modifier-lists. A quarter of the sprinkled targets get two modifiers.
     data/gamebert_train.rasa.json ALREADY has this applied (P = 0.15), so leave it off for that file; use it on new
     Chatette output.
  2. Word labels from Chatette's character offsets (labels.word_tags).
  3. distilbert-base-uncased WordPiece; the first sub-word of each word carries its label, the rest get -100.
"""
import argparse
import glob
import json
import os
import random
import sys

from datasets import Dataset
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gamebert.labels import BASE_MODEL, LABEL2ID, word_tags  # noqa: E402


def sprinkle_modifiers(ex, rng, p, lists, two_p=0.25):
    text, ents = ex["text"], sorted(ex["entities"], key=lambda e: e["start"])
    out, new_ents, pos, shift = [], [], 0, 0
    for e in ents:
        s, end = e["start"], e["end"]
        mods = []
        if e["entity"] == "target" and rng.random() < p:
            mods = [rng.choice(rng.choice(lists)) for _ in range(2 if rng.random() < two_p else 1)]
        add = " ".join(mods) + " " if mods else ""
        out.append(text[pos:s] + add + text[s:end])
        new_ents.append({**e, "start": s + shift, "end": end + shift + len(add)})
        shift += len(add)
        pos = end
    out.append(text[pos:])
    new_text = "".join(out)
    for e in new_ents:
        e["value"] = new_text[e["start"]:e["end"]]
    return {**ex, "text": new_text, "entities": new_ents}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="Rasa NLU JSON file(s)")
    ap.add_argument("--out", required=True, help="output folder for the tokenized dataset")
    ap.add_argument("--sprinkle", type=float, default=0.0, help="fraction of targets that get modifiers (0 = off)")
    ap.add_argument("--modifier-lists", nargs="*", default=sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "modifiers", "*.txt"))))
    ap.add_argument("--seed", type=int, default=8)
    a = ap.parse_args()

    examples = [ex for path in a.src for ex in json.load(open(path, encoding="utf-8"))["rasa_nlu_data"]["common_examples"]]
    if a.sprinkle > 0:
        rng = random.Random(a.seed)
        lists = [open(f).read().split() for f in a.modifier_lists]
        examples = [sprinkle_modifiers(ex, rng, a.sprinkle, lists) for ex in examples]
    rows = []
    for ex in examples:
        words, tags = word_tags(ex["text"], ex.get("entities", []))
        rows.append({"tokens": words, "ner_tags": [LABEL2ID[t] for t in tags]})

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    def align(batch):
        enc = tok(batch["tokens"], truncation=True, is_split_into_words=True)
        enc["labels"] = []
        for i, labels in enumerate(batch["ner_tags"]):
            prev, ids = None, []
            for w in enc.word_ids(batch_index=i):
                ids.append(-100 if w is None or w == prev else labels[w])
                prev = w
            enc["labels"].append(ids)
        return enc

    ds = Dataset.from_list(rows).map(align, batched=True)
    ds.save_to_disk(a.out)
    print(f"{len(ds)} sentences -> {a.out}")


if __name__ == "__main__":
    main()
