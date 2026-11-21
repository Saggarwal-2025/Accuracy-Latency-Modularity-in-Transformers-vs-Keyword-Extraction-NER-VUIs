#!/usr/bin/env python3
"""Assemble gamebert_structure_probe.chatette.

    probe_rules.chatette          hand-written probes + probe-only aliases (this folder)
  + union of the slot/alias definitions of the nine training templates
    (../data/action_finder_*.chattete)
  = gamebert_structure_probe.chatette

The training @[target] list is emitted as the variation @[target#noun] and the
training ~[character] list is additionally emitted as @[target#character]
(used only by P27).  Chatette lets a plain @[target] reference draw from every
variation, so the probes always name the variation explicitly.

The script also checks that no probe-only alias word is a training entity word,
and prints the overlaps so that intentional ones can be confirmed.

Usage:  python3 build_probe_template.py
"""
import collections
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = os.path.join(HERE, "probe_rules.chatette")
OUT = os.path.join(HERE, "gamebert_structure_probe.chatette")
TRAIN_TEMPLATES = sorted(glob.glob(os.path.join(HERE, "..", "data", "action_finder_*.chattete")))
TRAIN_JSON = os.path.join(HERE, "..", "data", "output.json")

DEF_RE = re.compile(r"^([~@%])\[([^\]]+)\]")


def parse_definitions(paths):
    """name -> ordered unique rule strings, across all files."""
    defs = collections.OrderedDict()
    for path in paths:
        current = None
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                line = raw.rstrip("\n")
                if not line.strip() or line.lstrip().startswith("//"):
                    continue
                if not line[0].isspace():
                    m = DEF_RE.match(line)
                    current = (m.group(1), m.group(2)) if m else None
                    if current is not None:
                        defs.setdefault(current, [])
                    continue
                if current is not None:
                    entry = line.strip()
                    if entry not in defs[current]:
                        defs[current].append(entry)
    return defs


def expand_direction(entries, directions):
    out = set()
    for e in entries:
        if "~[direction]" in e:
            out.update(e.replace("~[direction]", d).strip() for d in directions)
        else:
            out.add(e)
    return out


def main():
    if len(TRAIN_TEMPLATES) != 9:
        raise SystemExit(f"expected 9 training templates, found {len(TRAIN_TEMPLATES)}")
    train_defs = parse_definitions(TRAIN_TEMPLATES)
    probe_defs = parse_definitions([RULES])

    # --- sanity: training templates vs training data entity values -----------------
    with open(TRAIN_JSON, encoding="utf-8") as fh:
        examples = json.load(fh)["rasa_nlu_data"]["common_examples"]
    data_values = collections.defaultdict(set)
    for ex in examples:
        for ent in ex["entities"]:
            data_values[ent["entity"]].add(ent["value"])
    directions = train_defs[("~", "direction")]
    for slot in ("action", "target", "correction_connector"):
        tpl = expand_direction(train_defs[("@", slot)], directions)
        if tpl != data_values[slot]:
            raise SystemExit(
                f"template/data mismatch for {slot}: "
                f"{sorted(tpl - data_values[slot])[:5]} / {sorted(data_values[slot] - tpl)[:5]}"
            )

    # --- collision check: probe-only alias words vs training entity words ----------
    entity_words = collections.defaultdict(set)
    for slot, values in data_values.items():
        for v in values:
            for w in v.lower().split():
                entity_words[w].add(slot)
    overlaps = []
    for (kind, name), entries in probe_defs.items():
        if kind != "~" or name == "preamble":
            continue
        for entry in entries:
            for w in entry.lower().split():
                if w in entity_words:
                    overlaps.append((name, entry, w, sorted(entity_words[w])))
    print("probe-only alias words that are also training entity words:")
    for name, entry, w, slots in overlaps:
        print(f"   ~[{name}] '{entry}' -> '{w}' appears in training {slots}")

    # --- emit ----------------------------------------------------------------------
    with open(RULES, encoding="utf-8") as fh:
        rules_text = fh.read().rstrip("\n")

    order = [
        ("~", "player"), ("~", "filler"), ("~", "character"), ("~", "can you"),
        ("~", "preposition"), ("~", "direction"),
        ("@", "action"), ("@", "target"), ("@", "correction_connector"),
    ]
    blocks = []
    for kind, name in order:
        entries = train_defs[(kind, name)]
        header = f"{kind}[{name}]"
        if (kind, name) == ("@", "target"):
            header = "@[target#noun]"
        blocks.append(header + "\n" + "\n".join("    " + e for e in entries))
    blocks.append("@[target#character]\n" + "\n".join("    " + e for e in train_defs[("~", "character")]))

    banner = (
        "\n\n// =====================================================================================\n"
        "//  VOCABULARY — generated by build_probe_template.py: union of the nine training\n"
        f"//  templates ({', '.join(os.path.basename(p) for p in TRAIN_TEMPLATES)}).\n"
        "//  Do not edit here; edit the training templates or probe_rules.chatette.\n"
        "// =====================================================================================\n\n"
    )
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(rules_text + banner + "\n\n".join(blocks) + "\n")

    counts = {f"{k}[{n}]": len(v) for (k, n), v in train_defs.items() if k != "%"}
    print("vocabulary sizes:", counts)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
