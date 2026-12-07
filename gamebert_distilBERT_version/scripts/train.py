"""Train GAMEBERT (DistilBERT-base token classifier) on a dataset made by build_dataset.py.

    python scripts/train.py --dataset data/arrow --output runs/gamebert

Recipe of the released model: 80/20 train/eval split (seed 42), learning rate 5e-5, batch 16, 4 epochs, weight decay
0.01, evaluation every epoch, and the checkpoint with the lowest eval loss is kept. The final model is saved to
<output>/final (model + tokenizer), ready for gamebert.GameBert.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
from datasets import load_from_disk
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification, Trainer,
                          TrainingArguments)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gamebert.labels import BASE_MODEL, ID2LABEL, LABEL2ID, LABELS  # noqa: E402


def compute_metrics(p):
    preds, labels = p
    preds = np.argmax(preds, axis=2)
    true_p = [[LABELS[x] for x, y in zip(pr, lb) if y != -100] for pr, lb in zip(preds, labels)]
    true_l = [[LABELS[y] for x, y in zip(pr, lb) if y != -100] for pr, lb in zip(preds, labels)]
    return {"precision": precision_score(true_l, true_p), "recall": recall_score(true_l, true_p), "f1": f1_score(true_l, true_p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base_model)
    split = load_from_disk(a.dataset).train_test_split(test_size=0.2, seed=42)
    model = AutoModelForTokenClassification.from_pretrained(a.base_model, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    args = TrainingArguments(output_dir=os.path.join(a.output, "checkpoints"), learning_rate=a.lr, per_device_train_batch_size=a.batch,
                             per_device_eval_batch_size=a.batch, num_train_epochs=a.epochs, weight_decay=0.01, eval_strategy="epoch",
                             save_strategy="epoch", load_best_model_at_end=True, save_total_limit=2, seed=a.seed, report_to="none",
                             logging_steps=200, disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=split["train"], eval_dataset=split["test"], processing_class=tok,
                      data_collator=DataCollatorForTokenClassification(tokenizer=tok), compute_metrics=compute_metrics)
    trainer.train()
    result = trainer.evaluate()
    trainer.save_model(os.path.join(a.output, "final"))
    json.dump({"eval": result, "lr": a.lr, "epochs": a.epochs, "batch": a.batch, "seed": a.seed, "base_model": a.base_model},
              open(os.path.join(a.output, "final", "train_info.json"), "w"), indent=2)
    shutil.rmtree(os.path.join(a.output, "checkpoints"), ignore_errors=True)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
