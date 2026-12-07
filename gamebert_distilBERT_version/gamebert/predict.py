"""Run GAMEBERT on text.

    from gamebert import GameBert
    gb = GameBert("model")                       # local folder or a Hugging Face model id
    gb.tag("jump on the big brown mushroom no wait the little one")
    # {'words': [...], 'tags': [...], 'entities': [{'type': 'ACTION', 'text': 'jump', 'start': 0, 'end': 0}, ...]}

Command line:
    python -m gamebert.predict --model model "jump on the big brown mushroom"

The sentence is split on whitespace and each word takes the label predicted for its first sub-word token,
exactly as in training.
"""
import argparse
import json

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .labels import to_spans


class GameBert:
    def __init__(self, model_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def tag_batch(self, texts, batch_size=64):
        out = []
        for i in range(0, len(texts), batch_size):
            word_lists = [t.split() for t in texts[i:i + batch_size]]
            enc = self.tokenizer(word_lists, is_split_into_words=True, truncation=True, padding=True, return_tensors="pt")
            with torch.no_grad():
                pred = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.argmax(-1).cpu()
            for b, words in enumerate(word_lists):
                tags, seen = ["O"] * len(words), set()
                for t, w in enumerate(enc.word_ids(b)):
                    if w is not None and w not in seen:
                        seen.add(w)
                        tags[w] = self.id2label[int(pred[b, t])]
                ents = [{"type": k, "text": " ".join(words[s:e + 1]), "start": s, "end": e} for k, s, e in to_spans(tags)]
                out.append({"words": words, "tags": tags, "entities": ents})
        return out

    def tag(self, text):
        return self.tag_batch([text])[0]


def main():
    ap = argparse.ArgumentParser(description="Tag actions, targets and corrections in a command.")
    ap.add_argument("--model", default="model", help="model folder or Hugging Face id")
    ap.add_argument("text", nargs="+", help="one or more sentences (quote each)")
    a = ap.parse_args()
    gb = GameBert(a.model)
    for r in gb.tag_batch(a.text):
        print(json.dumps(r["entities"]))


if __name__ == "__main__":
    main()
