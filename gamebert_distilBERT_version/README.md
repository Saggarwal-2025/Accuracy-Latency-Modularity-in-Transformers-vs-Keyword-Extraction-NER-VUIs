# GAMEBERT  - DistilBERT Version

GAMEBERT reads a spoken game command and marks which words are an **action**, a **target**, or a **correction**:

```
jump on the big brown mushroom no wait the little red koopa
ACTION: jump   TARGET: big brown mushroom   CORRECTION: no wait   TARGET: little red koopa
```

This is the DistilBERT version. It supports far more accurate tagging of dynamic sentence structures, but comes at the cost of increased latency (around 18ms on CPU). As such, this model may be more suitable on CUDA devices (3ms) or when latency does not need to be fully instantaneous. Most of the latency is already the result of Whisper, and 18ms still is acceptable for majority of pipelines. 

## Quick start

```bash
pip install -r requirements.txt
python -m gamebert.predict --model model "jump on the big brown mushroom"
```

```python
from gamebert import GameBert
gb = GameBert("model")
gb.tag("grab the rusty key then open the north door")["entities"]
# [{'type': 'ACTION', 'text': 'grab', ...}, {'type': 'TARGET', 'text': 'rusty key', ...}, ...]
```

The sentence is split on spaces and each word gets one of 7 labels: `O`, `B-/I-ACTION`, `B-/I-TARGET`, `B-/I-CORRECTION`.

## Model

- **Encoder:** DistilBERT-base (`distilbert/distilbert-base-uncased`, 6 layers, 66M parameters) with a token-classification layer.
- **Adjectives are part of the target:** "big mushroom" and "little mushroom" are different targets. Quantifiers and determiners ("all the", "some", "this") are not.
- **Speed:** about 3.5 ms per command on a GPU (RTX 4050) and about 18.5 ms on a CPU (4 threads).

### Model weights

`model/model.safetensors` is 254 MB, over GitHub's 100 MB file limit, so it is git-ignored. Either:
- upload the `model/` folder to the Hugging Face Hub and load it with `GameBert("<user>/<repo>")`, or
- track it with Git LFS: `git lfs install && git lfs track "model/*.safetensors"`, then remove it from `.gitignore`.

## Training data

`data/gamebert_train.rasa.json` (103k sentences, Chatette / Rasa NLU format) is the exact data the released model was trained on:
- the original 45k GAMEBERT sentences;
- 58k sentences from templates for 29 extra sentence structures (exclusions such as "but not", action sequences, quantifiers, hesitations, trailing names, questions, target-first commands and more);
- random modifiers in front of 15% of targets, inside the target, so the model learns from position rather than the exact word. They are drawn evenly from `data/modifiers/`: adjectives ("sleepy"), noun-like words ("stone") and action/target words ("dash").

### Chatette templates (`templates/`)

| folder | what it generates |
|---|---|
| `original/action_finder_1-9.chattete` | the original 45k commands (9 files, 1k–10k sentences each) |
| `structures/gamebert_structure_train.chatette` | 58.5k sentences across the 29 extra structures, plus 500 P00 control sentences that are dropped |
| `test/gamebert_structure_test.chatette` | the 32.8k-sentence structure test set (P00 control + the 29 structures), for `evaluate.py` |

In both structure templates, the P17 adjective is part of the target (`@[target#adj_noun]` = `~[adj] ~[noun]`).

To regenerate the training data with [Chatette](https://github.com/SimGus/Chatette):

```bash
for i in 1 2 3 4 5 6 7 8 9; do python -m chatette templates/original/action_finder_$i.chattete -o gen/original_$i; done
python -m chatette templates/structures/gamebert_structure_train.chatette -o gen/structures
python scripts/combine_chatette.py gen/original_* gen/structures -o data/my_train.rasa.json
python scripts/build_dataset.py --src data/my_train.rasa.json --out data/arrow --sprinkle 0.15
```

Chatette is random, so a regenerated set has the same structures and counts as `data/gamebert_train.rasa.json` but not the same sentences.

## Training

```bash
python scripts/build_dataset.py --src data/gamebert_train.rasa.json --out data/arrow
python scripts/train.py --dataset data/arrow --output runs/gamebert      # model in runs/gamebert/final
```

Recipe: 80/20 train/eval split (seed 42), learning rate 5e-5, batch 16, 4 epochs, weight decay 0.01, keep the checkpoint with the lowest eval loss.

For new Chatette output, add the modifiers with `--sprinkle 0.15`. The provided training file already has them.

## Evaluation

```bash
python scripts/evaluate.py --model model --data my_test.rasa.json
```

Prints exact-match accuracy (every word right), the false-positive rate (sentences with at least one wrong entity), and precision / recall / F1 per entity type, overall and per intent.

## Results

| | original GAMEBERT (BERT-tiny) | this model |
|---|---|---|
| training-style commands, exact match | 84.0% | 99.4% |
| 29 extra sentence structures, exact match (now in training) | 55.3% | 99.6% |
| original test set, closed vocabulary, every entity right | 81.1% | 92.0% |
| original test set, open vocabulary (unseen words) | 84.5% | 95.8% |
| made-up words tagged from their position | 52% | 83% |

Known weaknesses (measured by removing each extra structure from training and testing on it, 4 runs, 15 structures):
- **Sentence structures not in training:** 69.5% of sentences fully right (original GAMEBERT: 35.5%), 29.9% contain a false positive, span F1 0.90. Worst: a character name after the command 14% (the name is tagged as a target), exclusions ("but not") 17%, three-action sequences 40%, quantifiers ("all the coins") 50%.
- **Corrections** are the weakest class: F1 0.48 on unseen structures ("not", "never", "instead of", "oh no" read as corrections), and slightly below the original model on its own test set (0.963 vs 0.968; 0.930 vs 0.946 with train-split words; 0.886 on complex commands).
- **Complex commands:** about 17% still have at least one entity wrong (open-vocabulary test, train-split words).
- **Role swaps:** when the action and target words trade places, both are right only 48% of the time.
- Tested on generated sentences, not yet on real player speech.

## Layout

```
gamebert/            package: GameBert (predict.py), labels and helpers (labels.py)
scripts/             combine_chatette.py, build_dataset.py, train.py, evaluate.py
templates/           Chatette templates (original/, structures/, test/)
data/                gamebert_train.rasa.json, modifiers/*.txt
model/               the released model (weights git-ignored, see above)
```
