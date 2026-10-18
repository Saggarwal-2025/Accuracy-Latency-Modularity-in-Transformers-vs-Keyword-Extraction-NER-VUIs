# purpose of class is to evaluate RAKE architecture on correctly tagging actions, targets and corrections in different complexities of sentences with possible filler/stop/negation words included

import json
import re
import time
import statistics
import argparse
from dataclasses import dataclass
import glob
from pathlib import Path

from rake_nltk import Rake
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "splits"
FILLER_VOCAB = ["um", "uh", "eh"]
GENERIC_STOPWORDS = ["please", "can", "you", "okay", "now", "just"]

CUSTOM_STOPWORDS = FILLER_VOCAB + GENERIC_STOPWORDS

ENTITY_CLASSES = ["action", "target", "correction_connector"]


# method to load vocab exported from ExportVocab.py
def _load_vocab(path: str) -> dict:
    try:
        with open(path, "r") as f:

            vocab = json.load(f)

        for class_name in ENTITY_CLASSES:
            if class_name not in vocab:
                raise KeyError(
                    f"vocab.json is missing required class named {class_name}"
                )

        return vocab

    except FileNotFoundError:
        print(
            f"WARNING: {path} not found -- using placeholder vocab. "
            f"Results will NOT be meaningful until you export your real "
            f"~[action]/~[target]/~[correction_connector] slot lists."
        )
        return {
            "action": ["jump", "run", "crouch", "shoot"],
            "target": ["left", "right", "up", "down"],
            "correction_connector": ["no", "wait", "actually", "scratch that"],
        }


def _dataset_config(dataset: str) -> tuple[list[str], list[str], list[str]]:
    if dataset == "closed":
        root = DATA_ROOT / "closed"
        data_paths = [str(root / "simple" / "*.json"), str(root / "complex" / "*.json")]
        vocab_paths = data_paths
    else:
        root = DATA_ROOT / "open"
        data_paths = [
            str(root / "vocab_test" / "simple" / "test" / "*.json"),
            str(root / "vocab_test" / "complex" / "test" / "*.json"),
        ]
        vocab_paths = [
            str(root / "vocab_train" / "simple" / "train" / "*.json"),
            str(root / "vocab_train" / "complex" / "train" / "*.json"),
        ]
    return data_paths[:1], data_paths[1:], vocab_paths


def _load_vocab_from_dataset(paths: list[str]) -> dict:
    examples = []
    for path in paths:
        for file_path in sorted(glob.glob(path)):
            with open(file_path, "r") as f:
                examples.extend(json.load(f)["rasa_nlu_data"]["common_examples"])
    return {
        class_name: sorted(
            {
                entity["value"]
                for example in examples
                for entity in example.get("entities", [])
                if entity.get("entity") == class_name
            }
        )
        for class_name in ENTITY_CLASSES
    }


def _compile_vocab(vocab: dict) -> dict:
    return {
        class_name: [
            (entry, re.compile(r"(?<!\w)" + re.escape(entry.lower()) + r"(?!\w)"))
            for entry in sorted(entries, key=len, reverse=True)
        ]
        for class_name, entries in vocab.items()
    }


# class defining example to be valuated on, storing the sentence, actual labels found, complexity and if the sentence has filler
@dataclass
class Example:
    sentence: str
    actual_labels: dict  # {"action": "jump", "target": "left", "correction": None}

    complexity: str = "simple"  # "simple" or "complex" - if correction or negation

    has_filler: bool = False


# converting chatette dataset's entity list into only one value per class
def _entities_to_actual_labels(entities: list) -> dict:
    labels = {class_name: None for class_name in ENTITY_CLASSES}

    # for every entity,
    for entity in entities:
        entity_class = entity["entity"]  # getting class belonging to the entity

        # if same class has already come before/inferring is before the correction token as sentence can only have at most one of each class of entity
        if entity_class in labels:
            labels[entity_class] = entity[
                "value"
            ]  # overwriting to new intended value for class entity

    return labels


# method to load each of chatette's generated rasa nlu json output directly for each complexity type separately - enlisted the help of Gemini
def load_dataset(paths, complexity_label: str) -> list[Example]:
    if isinstance(paths, str):
        file_list = sorted(glob.glob(paths))
    elif isinstance(paths, (list, tuple)):
        file_list = []
        for path_or_pattern in paths:
            if isinstance(path_or_pattern, str) and glob.has_magic(path_or_pattern):
                file_list.extend(sorted(glob.glob(path_or_pattern)))
            else:
                file_list.append(path_or_pattern)
        file_list = sorted(file_list)
    else:
        file_list = sorted(paths)

    if not file_list:
        raise FileNotFoundError(f"No files found matching {paths}")

    common_examples = []

    for path in file_list:
        with open(path, "r") as f:
            raw = json.load(f)
        common_examples.extend(raw["rasa_nlu_data"]["common_examples"])

    examples = []

    for example in common_examples:
        text = example["text"]
        entities = example.get("entities", [])
        examples.append(
            Example(
                sentence=text,
                actual_labels=_entities_to_actual_labels(entities),
                complexity=complexity_label,
                has_filler=any(w in text.lower().split() for w in FILLER_VOCAB),
            )
        )

    return examples


# method to initialize RAKE extractor based on stopwords to look out for
def build_rake() -> Rake:
    return Rake(stopwords=set(CUSTOM_STOPWORDS) | set(Rake().stopwords))


# method to make RAKE's ranked phrases to action/target/correction labels using slots in chatette vocab, checking each phrase for a known vocab entry with the set being closed and avoiding the risk of adding semantic understanding RAKE's architecture doesn't actually allow
def map_phrases_to_entities(ranked_phrases: list[str], compiled_vocab: dict) -> dict:
    predicted = {class_name: None for class_name in ENTITY_CLASSES}

    for phrase in ranked_phrases:
        phrase_l = phrase.lower()

        for class_name in ENTITY_CLASSES:
            if predicted[class_name] is not None:
                continue
            for entry, pattern in compiled_vocab[class_name]:
                if pattern.search(phrase_l):
                    predicted[class_name] = entry
                    break

    return predicted


# method to test rake on an example
def run_rake_on_example(
    rake: Rake, sentence: str, compiled_vocab: dict
) -> tuple[dict, float]:
    start = time.perf_counter()  # getting start tim

    rake.extract_keywords_from_text(sentence)
    ranked_phrases = rake.get_ranked_phrases()
    predicted = map_phrases_to_entities(ranked_phrases, compiled_vocab)

    elapsed_ms = (time.perf_counter() - start) * 1000  # calculating ms latency

    return predicted, elapsed_ms


# method to compute accuracy/precision/recall/f1-score for one entity class
def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    labels = sorted(set(y_true) | set(y_pred))
    accuracy = accuracy_score(y_true, y_pred)

    # getting rid of "none" out of the evaluated classes - if not, "None" will be treated as a valid, concrete class label, causing metrics to become artificially inflated as model gets rewarded for correctly predicting the absence of an entity instead of correcting classifying it
    evaluation_labels = [label for label in labels if label != "None"]

    # if everything was expected to and is "None" (for example, correction_connector in simple sentences)
    if not evaluation_labels:
        return {"accuracy": accuracy, "precision": 1.0, "recall": 1.0, "f1": 1.0}

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    # returning dictionary with mapping
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


# method to aggregate metrics for every entity by complexity on filler-robustness/sentences containing filler words
def evaluate(examples: list[Example], predictions: list[dict]) -> dict:
    results = {
        "overall": {},
        "simple": {},
        "complex": {},
        "filler_present": {},
        "filler_absent": {},
    }

    buckets = {
        "overall": lambda ex: True,
        "simple": lambda ex: ex.complexity == "simple",
        "complex": lambda ex: ex.complexity == "complex",
        "filler_present": lambda ex: ex.has_filler,
        "filler_absent": lambda ex: not ex.has_filler,
    }

    for entity in ENTITY_CLASSES:
        per_bucket_true = {name: [] for name in buckets}
        per_bucket_pred = {name: [] for name in buckets}

        for ex, pred in zip(examples, predictions):

            ground_truth = str(
                ex.actual_labels.get(entity)
                if ex.actual_labels.get(entity) is not None
                else "None"
            )
            pred_ = str(pred.get(entity) if pred.get(entity) is not None else "None")

            for name, keep in buckets.items():
                if keep(ex):
                    per_bucket_true[name].append(ground_truth)
                    per_bucket_pred[name].append(pred_)

        for name in buckets:
            if per_bucket_true[name]:
                results[name][entity] = compute_metrics(
                    per_bucket_true[name], per_bucket_pred[name]
                )

    return results


# method to run 5 passes over test set to get latency values
def benchmark_latency(
    examples: list[Example], rake: Rake, compiled_vocab: dict, n_passes: int = 5
) -> dict:
    all_latencies = []

    # for each of the 5 passes
    for _ in range(n_passes):

        # for every test sentence/example,
        for example in examples:
            _, ms = run_rake_on_example(
                rake, example.sentence, compiled_vocab
            )  # returning latency values from method defined above

            all_latencies.append(ms)

    return {
        "mean_ms": statistics.mean(all_latencies),
        "median_ms": statistics.median(all_latencies),
        "stdev_ms": statistics.stdev(all_latencies),
        "n_samples": len(all_latencies),
    }


# main to run everything together
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("closed", "open"), default="closed")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    simple_paths, complex_paths, vocab_paths = _dataset_config(args.dataset)
    vocab = _load_vocab_from_dataset(vocab_paths)
    compiled_vocab = _compile_vocab(vocab)

    print("Loading datasets...")

    # loading the datasets and building the examples to display
    simple_examples = load_dataset(simple_paths, "simple")
    complex_examples = load_dataset(complex_paths, "complex")
    examples = simple_examples + complex_examples

    print(
        f"Loaded {len(simple_examples)} simple / {len(complex_examples)} complex "
        f"({len(examples)} total)"
    )
    rake = build_rake()

    print("Running RAKE extraction + entity mapping...")

    predictions = []

    for example in examples:
        pred, _ = run_rake_on_example(rake, example.sentence, compiled_vocab)
        predictions.append(pred)

    print("Computing metrics...")

    metrics = evaluate(examples, predictions)

    print("Getting latency for each of 5 passes...")
    latency = benchmark_latency(examples, rake, compiled_vocab, n_passes=5)

    # saving all results to access later
    output = {"metrics": metrics, "latency": latency}

    output_path = args.output or REPO_ROOT / f"rake_{args.dataset}_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Saved full results to {output_path}")


if __name__ == "__main__":
    main()
