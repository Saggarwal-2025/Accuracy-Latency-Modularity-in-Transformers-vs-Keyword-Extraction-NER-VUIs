"""Merge Chatette output folders/files into one Rasa NLU JSON training file.

    python scripts/combine_chatette.py gen/original_* gen/structures -o data/my_train.rasa.json

Accepts output JSON files or folders (every *.json inside, recursively). Sentences whose intent starts with P00
(the control set of the structure templates) are dropped, as for the released training data.
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    files = []
    for s in a.sources:
        files += sorted(glob.glob(os.path.join(s, "**", "*.json"), recursive=True)) if os.path.isdir(s) else [s]
    examples = [e for f in files for e in json.load(open(f, encoding="utf-8"))["rasa_nlu_data"]["common_examples"]]
    kept = [e for e in examples if not e.get("intent", "").startswith("P00")]
    json.dump({"rasa_nlu_data": {"common_examples": kept}}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(files)} files, {len(examples)} sentences, {len(kept)} kept -> {a.out}")


if __name__ == "__main__":
    main()
