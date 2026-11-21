# GAMEBERT sentence-structure probe

Tests how `Saggarwal/GAMEBERT` (= `macroroni/deprecated/token_bert/token_bert`, byte-identical weights)
behaves on sentence **structures** it never saw during fine-tuning, while every entity word stays
inside the training vocabulary. The existing tests in this repository (`bert_metrics/test_trainer.py`,
`other_methodology/chatette/{closed,open}_vocab`) vary the *vocabulary* but keep the one training
carrier structure; this probe does the opposite.

Full write-up, methodology and findings: **[STRUCTURE_PROBE_REPORT.md](STRUCTURE_PROBE_REPORT.md)**.

## Files

| file | what it is |
|---|---|
| `probe_rules.chatette` | hand-written part of the template: 1 control + 29 probe intents and the probe-only aliases |
| `build_probe_template.py` | appends the union vocabulary of `../data/action_finder_1..9.chattete` and writes the final template; checks probe words against training entity words |
| `gamebert_structure_probe.chatette` | **the Chatette file** (rules + generated vocabulary section), self-contained |
| `generated/train/output.*.json` | Chatette output, 32,800 sentences (seed `gamebert_probe_2026`) |
| `generated_chatette.log` | Chatette log of that run |
| `run_structure_probe.py` | runs the model, scores, writes `results/` |
| `plot_structure_probe.py` | draws `results/structure_probe_exact_match.png` |
| `results/structure_probe_results.json` | every metric per probe (span P/R/F1, exact match + CI, typology, confusions, phrase breakdown, per-position accuracy, examples) |
| `results/summary.csv` | one row per probe |
| `results/probe_tables.md` | all tables + random failure examples (appendix of the report) |
| `results/predictions.jsonl` | every sentence with gold and predicted word labels |

## Reproduce

```bash
cd ~/GAMEBERT_data/structure_probe
python3 build_probe_template.py                       # -> gamebert_structure_probe.chatette
(cd ~/Chatette && .venv/bin/python -m chatette ~/GAMEBERT_data/structure_probe/gamebert_structure_probe.chatette \
     -o ~/GAMEBERT_data/structure_probe/generated -s gamebert_probe_2026)
../.venv/bin/python run_structure_probe.py --model Saggarwal/GAMEBERT     # or a local model folder
../.venv/bin/python plot_structure_probe.py
```

Runtime: generation ~1 min, inference 5 s on the RTX 4050. `matplotlib` was added to `../.venv` for the plot.

## Adding a probe

Add a `%[Pxx_name]('training':N)` block and any new aliases to `probe_rules.chatette`, add one
line to `PROBE_INFO` in `run_structure_probe.py`, rebuild, regenerate, rerun. Keep the entity
slots as `@[action]`, `@[target#noun]`, `@[correction_connector]` so entity words stay in-distribution,
and look at the overlap list that `build_probe_template.py` prints.
