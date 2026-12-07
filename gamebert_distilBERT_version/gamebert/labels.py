"""The 7 BIO labels GAMEBERT predicts, and the Chatette/Rasa entity names they come from."""

LABELS = ["O", "B-ACTION", "I-ACTION", "B-TARGET", "I-TARGET", "B-CORRECTION", "I-CORRECTION"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# entity name in Chatette / Rasa NLU JSON  ->  label type
ENTITY2TYPE = {"action": "ACTION", "target": "TARGET", "correction_connector": "CORRECTION"}

BASE_MODEL = "distilbert/distilbert-base-uncased"   # encoder and tokenizer


def to_spans(tags):
    """BIO tags -> [(type, first_word, last_word)] (lenient: a stray I- starts a new span)."""
    spans, cur = [], None
    for i, tag in enumerate(tags):
        if tag == "O":
            if cur:
                spans.append(tuple(cur))
            cur = None
            continue
        prefix, kind = tag.split("-", 1)
        if prefix == "B" or cur is None or cur[0] != kind:
            if cur:
                spans.append(tuple(cur))
            cur = [kind, i, i]
        else:
            cur[2] = i
    if cur:
        spans.append(tuple(cur))
    return spans


def word_tags(text, entities):
    """Gold word tags from Chatette character offsets: a word is in an entity if their character spans overlap."""
    words = text.split()
    offsets, pos = [], 0
    for w in words:
        s = text.index(w, pos)
        offsets.append((s, s + len(w)))
        pos = s + len(w)
    tags = ["O"] * len(words)
    for ent in sorted(entities, key=lambda d: d["start"]):
        if text[ent["start"]:ent["end"]] != ent["value"]:
            raise ValueError(f"offset/value mismatch: {text!r} {ent}")
        kind, hit = ENTITY2TYPE[ent["entity"]], False
        for i, (s, e) in enumerate(offsets):
            if s < ent["end"] and e > ent["start"]:
                if tags[i] != "O":
                    raise ValueError(f"overlapping entities: {text!r} {ent}")
                tags[i] = ("I-" if hit else "B-") + kind
                hit = True
        if not hit:
            raise ValueError(f"entity covers no word: {text!r} {ent}")
    return words, tags
