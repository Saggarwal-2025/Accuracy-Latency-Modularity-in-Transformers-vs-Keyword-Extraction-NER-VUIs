# GAMEBERT sentence-structure diagnostics

*Model:* `Saggarwal/GAMEBERT` — BERT-tiny (`google/bert_uncased_L-2_H-128_A-2`, 2 layers, 128 hidden, 4.37 M parameters), fine-tuned 4 epochs on the 45,000 Chatette sentences in `data/output.json`. The copy in `macroroni/deprecated/token_bert/token_bert` (and `token_classifier`) is byte-identical to the Hub weights (max absolute weight difference 0.0), so every number below applies to both.
*Date:* 2026-11-14. *Probe set:* `gamebert_structure_probe.chatette`, 32,800 generated sentences (3,000 control + 29,800 across 29 probes). *Evaluation code:* `run_structure_probe.py`. Complete tables and random failure samples are in the appendix (also `results/probe_tables.md`); every number is in `results/structure_probe_results.json`.

---

## 1. Headline

GAMEBERT is not a tagger of actions, targets and corrections; it is a very good parser of **one sentence grammar**. Inside that grammar (the control probe, same vocabulary) it labels 84.0 % of sentences perfectly and reaches a strict span F1 of 0.948. As soon as the sentence leaves that grammar, while every action, target and correction word stays exactly as in training, the average sentence exact-match drops to **55.3 %** (29,800 sentences, span F1 0.840), and for eight of the 29 structures it falls below 40 %.

| | sentences | sentence exact-match | token accuracy | strict span F1 | spurious spans | boundary errors | wrong-type spans | missed spans |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control (training grammar) | 3,000 | **0.840** (CI 0.826–0.853) | 0.979 | 0.948 | 247 | 213 | 96 | 12 |
| all 29 structural probes | 29,800 | **0.553** | 0.921 | 0.840 | 8,542 | 3,705 | 2,204 | 1,799 |

![sentence exact-match per probe](results/structure_probe_exact_match.png)

The failures are not random noise. They come from four mechanisms the model learned from the shape of the training templates (section 5):

1. **Roles are assigned by position in the training grammar, not by the word.** First entity after the preamble ⇒ ACTION; the thing after `A C` ⇒ ACTION; the thing after `A` or at the end ⇒ TARGET. So a trailing character name becomes a TARGET (46 % of the time), a second coordinated action becomes a TARGET (21 %), a lone target at the start of the utterance is lost (94 %), a correction connector at the start of the utterance is lost (48 %).
2. **Two entities of the same type imply a correction between them.** "then" → CORRECTION 77–86 %, "or" → 70 %, "rather than" → 100 %, "not" → 99 %, "as well as" never fully O. The model has no concept of coordination, exclusion or negation: every connective between two same-type entities is read as a repair.
3. **Unknown function words next to an entity are pulled into an entity.** Adjectives before a target become a TARGET span of their own (776 times in 1,200 sentences), quantifiers are appended to the preceding action as I-ACTION (453 times), "quickly"/"thanks" after the command become CORRECTION, "possible"/"able"/"nice"/"careful" become ACTION. The model never saw an O-word that was not one of ~80 fixed preamble/request/filler words, so any other word in an entity-adjacent position is treated as entity material.
4. **Correction connectors are recognised by context, not lexically.** The same 26 connectors score 1.00 at the end of an utterance (P10) but 0.52 at the start (P09) and 0.67 alone (P14); after a hesitation ("um hold on") verb-like connectors ("hang on", "cancel that", "hold on", "switch that") flip to ACTION (0–12 % correct).

What is **robust**: punctuation as Whisper writes it (−0.01), fillers between entities (−0.01), false starts and repeated determiners (+0.08), dangling final corrections (+0.07), a name or greeting directly followed by the command (+0.04), first-person lead-ins such as "i think you should" / "let's" (+0.04), and `A C p T` (−0.06). The hypothesis that "i think" would be read as a correction (because "i" only occurs in "i mean"/"i meant") was **not** confirmed: "i think" is O 99 % of the time.

---

## 2. What was tested

### 2.1 The training grammar

All 45,000 training sentences come from nine templates (`data/action_finder_1..9.chattete`) that share one slot vocabulary (325 actions, 424 targets, 26 correction connectors, 114 character names, 25 greetings, 17 fillers, 30 request phrases, 5 prepositions) and differ **only** in their single rule line. With P = preamble (`[character?] [greeting?] [filler?]`), R = request phrase (`can you`, `please`, …), A = action, T = target, C = correction connector, f = filler, p = preposition, the nine structures and their counts are:

| template | structure | n |
|---|---|---:|
| 3 | P R A | 10,000 |
| 5 | P R A p? T | 8,000 |
| 8 | P R? A C A | 6,000 |
| 1 | P R A C f? A p? T | 4,000 |
| 2 | P R A C f? A p? T C p? T | 4,000 |
| 4 | P R A C f? A | 4,000 |
| 6 | P R A p? T C f? p? T | 4,000 |
| 9 | A f? | 4,000 |
| 7 | P only (no entity) | 1,000 |

Every sentence is lower-case apart from names, has no punctuation, starts with the preamble, puts the request phrase immediately before the first action, puts every target after an action, and uses a correction connector as the **only** thing that can stand between two entities of the same type. The existing evaluations (`bert_metrics/test_trainer.py` on `other_methodology/chatette/closed_vocab`, and the `open_vocab` sets) reuse exactly this grammar and vary the vocabulary. This probe does the opposite.

### 2.2 The probes

One Chatette intent per probe; the intent name travels in the Rasa JSON and every metric is bucketed by it. The vocabulary section of the template is generated by `build_probe_template.py` as the **union of the nine training templates**, checked against `data/output.json` (every action/target/correction value in the data is in the template and vice-versa), so entity words are always in-distribution. The only new words are the probe-only aliases (conjunctions, negators, adjectives, quantifiers, lead-ins, clauses, chatter), all of which are gold `O`. The build script lists every probe word that is also a training entity word; after cleaning, the remaining overlaps are deliberate and documented in the template (`not`, `never`, `one`, `no` inside "oh no"/"no way", and the training filler `uh`).

| probe | family | structure (new element in bold) | n |
|---|---|---|---:|
| P00 | control | the nine training structures | 3,000 |
| P01 | carrier phrase | **A p? T** (no preamble, no request) | 1,000 |
| P02 | carrier phrase | **name/greeting** A p? T (no request) | 1,000 |
| P03 | carrier phrase | R? A p? T **name** (vocative at the end) | 1,000 |
| P04 | carrier phrase | P R? A p? T **please / now / thanks / quickly …** | 1,000 |
| P05 | carrier phrase | R **name** A p? T | 1,000 |
| P06 | coordination | P R? A **and / then / next / followed by …** A (p? T) | 1,200 |
| P07 | coordination | P R? A p? T **and / or / plus / as well as …** p? T | 1,200 |
| P08 | coordination | P R? A **conj** A **conj** A | 1,000 |
| P09 | correction position | P **C** R? A p? T | 1,000 |
| P10 | correction position | P R? A p? T **C** (nothing after) | 1,000 |
| P11 | correction position | P R? A p? T C f? **A p? T** | 1,000 |
| P12 | correction position | P R? A C f? **p T** | 1,000 |
| P13 | correction position | P R? A C f? A **C f? A** | 1,000 |
| P14 | correction position | **C alone** (with preamble or filler) | 600 |
| P15 | negation | P **don't / do not / never / you must not …** A p? T | 1,000 |
| P16 | negation | P R? A p? T **but not / except / instead of / rather than …** p? T | 1,000 |
| P17 | noun phrase | P R? A det **adjective** T | 1,200 |
| P18 | noun phrase | P R? A **quantifier** T | 1,000 |
| P19 | lead-in | P **i think you should / let's / we need to / maybe …** A p? T | 1,200 |
| P20 | lead-in | P **is it possible to / what about / why don't you …** A p? T | 1,000 |
| P21 | disfluency | P R? A **uh/um/eh** p? T; R **f f f** A | 1,000 |
| P22 | disfluency | P **can you can you** A; A **the the** T | 1,000 |
| P23 | disfluency | P R? A **f** C A; A p? T **f** C p? T | 1,000 |
| P24 | surface form | Whisper punctuation: `Name, can you A the T.` `A the T?` `A!` | 1,200 |
| P25 | no action | **p? T** alone (with/without preamble) | 1,000 |
| P26 | no action | P **p T** R? **A** (target first) | 1,000 |
| P27 | name as target | P R? A p? **character name as the target** | 800 |
| P28 | embedding | **subordinate clause** before/after the command | 1,200 |
| P29 | embedding | **game chatter** ("oh no", "nice shot", "careful") around the command | 1,200 |

Probe sizes were chosen so that a 95 % bootstrap interval on sentence exact-match is about ±3 points; Chatette produced the requested count for every intent (no combinatorial cap was hit; see `generated_chatette.log`).

---

## 3. Methodology

**Generation.** `python3 build_probe_template.py` → `gamebert_structure_probe.chatette`; `python -m chatette gamebert_structure_probe.chatette -o generated -s gamebert_probe_2026` (Chatette from `~/Chatette`, same build used for the training data). Every generated entity offset was verified to match its value (0 mismatches), and there are no empty or double-spaced texts.

**Gold labels.** Word = whitespace token, exactly as `convert_token.py` / `tokenize_align.py` defined words at training time. A word belongs to an entity when its character span overlaps the entity's Chatette offsets (so `pipe.` is a TARGET word in P24). First word `B-`, following words `I-`. This is **cleaner than the training labels**: `convert_token.py` labelled any word that occurred anywhere in any entity value of the sentence, which is wrong in 4.2 % of control sentences ("that" in "scratch that … that turtle", "on" in "hold on … on the box", "mind" in "do you mind … never mind"). The model reproduces that noise: 62 of the 481 control failures are sentences where the prediction equals the noisy label rather than the true one. These are reported as errors because they are errors for the downstream game, but they inflate the control's error rate by about 2 points, not the probes' deltas.

**Predictions.** Words are passed with `is_split_into_words=True`; the label of a word is the prediction on its **first WordPiece**, which is the only sub-token that received a loss during fine-tuning (`tokenize_align.py` sets the others to −100). This matches how `visualize_model.py` and `test_trainer.py` decode. The sub-token labels of punctuation and continuation pieces are additionally recorded (used for P24). Inference: batch 256, GPU, 5 s for 32,800 sentences.

**Metrics per probe.**
- *Sentence exact-match*: all word labels correct; 95 % bootstrap CI (2,000 resamples). This is the metric a command-and-control pipeline cares about, because one wrong word changes the command.
- *Strict span precision/recall/F1* per type and micro (own implementation, verified identical to `seqeval` on every probe: max |ΔF1| = 0).
- *Token accuracy.*
- *Legacy protocol*: the "last span of each class wins" comparison used by `bert_metrics/test_trainer.py`, so numbers can be put next to the existing results.
- *Error typology* on gold spans: correct / boundary (same type, overlapping) / wrong type (overlapping, other type) / missed; plus *spurious* predicted spans that overlap no gold span, and BIO violations.
- *Per-phrase breakdown*: for every probe-only phrase (each conjunction, negator, adjective …), the share of occurrences in which all of its words were predicted O and the distribution of the types it was given otherwise (Table 5). This is what pinpoints *which* word triggers *which* label.
- *Per-position accuracy*: exact-span accuracy of the k-th ACTION / TARGET / CORRECTION (Table 6), and a split by whether the sentence starts with an entity word (Table 7).
- *Matched control*: control sentences have between 1 and 6 entities and their exact-match ranges from 0.976 (`A`) to 0.669 (`A C A T C T`), so a probe with short sentences would look good against the pooled control. Where a probe's entity signature exists in the control (`A`, `A T`, `A C A`, `A C A T`, `A T C T`, `A C A T C T`), its expected score under the control is computed from the probe's own mix of signatures and the delta against that is reported (Table 1, column "Δ vs matched control"). For signatures that cannot occur in the training grammar (`A A`, `A T T`, `C A`, `T`, `T A`, `C`, `A C T`, `A T C A T`, `A C A C A`) span F1 and the per-position table are the fair comparison.

**Baseline and memorisation.** 208 of the 3,000 control sentences occur verbatim in the training set. Excluding them changes the control to 0.829 exact / 0.947 F1, so the control is not a memorisation artefact.

**Annotation decisions that affect the numbers (stated so they can be revisited).**
- Adjectives (P17) and quantifiers (P18) are gold O; the entity is the head noun exactly as in training. A model that returns "the big goblin" as one span would be counted as a boundary error. The typology table separates boundary from spurious: in P17 the dominant error is *spurious* (a second TARGET span on the adjective), not a widened span.
- Negated and excluded entities (P15, P16) keep their entity label; negation/exclusion words are O. The task has no NEGATION tag, so this is the only consistent choice; the point of the probe is whether the negator is left alone.
- Character names used as targets (P27) are gold TARGET. Names were only ever O in training, so a miss here is expected and this probe is reported as a vocabulary-position effect, not a structural one.
- "but leave" (P16), "hurry and" / "go and" (P19) contain verbs that are not training actions; "leave" being tagged ACTION (50 %) is arguably the model generalising "verb ⇒ action" and is noted as such.
- Capitalisation is not varied: the tokenizer is uncased, so it cannot matter.

---

## 4. Control: what the model gets wrong inside its own grammar

Control exact-match 0.840, F1 0.948 (ACTION 0.963, TARGET 0.914, CORRECTION 0.953). By structure: `A` 0.976, `A C A` 0.899, `A T` 0.882, `A C A T` 0.762, `A T C T` 0.671, `A C A T C T` 0.669 — accuracy falls with every added entity, and the two-target structures are already at two-thirds. The residual errors are lexical ambiguities baked into the templates and they recur in every probe, so they are listed once here:

- **"listen" → ACTION (109 of 3,000 sentences).** "listen" is simultaneously a training *action* and a training *greeting* / *filler*; the model prefers ACTION. Same for "oi" → ACTION/TARGET (61) and "psst" (12), which the model treats as entity material because they are rare.
- **"that" → CORRECTION (81) and "on" → CORRECTION (29)** after a connector that ends in "that" / "on" ("scratch that that turtle", "hold on on the box"). This is the training-label noise described above, learned faithfully.
- **Multi-word targets after an action** ("save point", "power up", "energy cell", "health pack", "mine shaft") are absorbed into the action as `I-ACTION` or split (`I-TARGET → B-TARGET` 89 times). "guy on the left" is split into "guy" + "left" almost every time it appears. TARGET F1 (0.914) is the weakest of the three types for this reason.
- 247 spurious spans and 213 boundary errors in 9,090 gold spans; only 12 gold spans are missed outright.

Legacy "last span per class" accuracy on the control is 0.913 for all three classes at once.

---

## 5. Findings, ranked by damage

Δ is against the matched control where it exists, otherwise against the pooled control (marked †). "All-O rate" is from Table 5.

### 5.1 Coordination, exclusion and negation are all read as corrections (P06, P07, P08, P16, P15)

| probe | exact | Δ | evidence |
|---|---:|---:|---|
| P16 exclusion "A T but not / except T" | **0.045** | −0.79† | "not" → CORRECTION 99 %, "but not" 92 %, "rather than" 100 %, "instead of" 65 %, "except" 61 %, "except for" 49 %; "and not" splits between CORRECTION 35 % / ACTION 15 %. 1,114 spurious spans in 1,000 sentences. Both targets are still found (TARGET#1 0.89, TARGET#2 0.88) — the model keeps the entities and invents a repair between them. |
| P08 three actions | **0.098** | −0.74† | "then" → CORRECTION 86 %, "next" → ACTION 91 %, "followed by" → ACTION 47 % / CORRECTION 21 %, "and also" → CORRECTION 42 %. Only "and", "and then", "after this" stay O. Position matters as much as the word: ACTION#2 is exact 0.59 and ACTION#3 0.73 against 0.76 for ACTION#1, and the third action's first word is labelled `B-TARGET` in 261 of 1,000 sentences. |
| P06 two actions | **0.295** | −0.54† | same connective pattern ("then" 77 % CORRECTION, "next" 88 % ACTION); the second action is labelled TARGET in 252 of 1,200 sentences (21 %). With "and" the connective itself is always O yet exact-match is only 0.70 because of that role flip. |
| P07 two targets | **0.456** | −0.38† | "as well as" is never fully O (CORRECTION 36 %, ACTION 30 %), "or" → CORRECTION 70 %, "and also" 46 % wrong; "and", "and then", "plus" are fine (94–100 % O). TARGET#2 is labelled ACTION in 109 of 1,200. |
| P15 negation | **0.483** | −0.44 | split by form: contracted negation is safe ("don't", "please don't", "make sure you don't", "whatever you do don't": 100 % O, 0.94–0.97 exact); uncontracted is not: "do not" / "you must not" / "you should not" → "not" becomes **ACTION** (344 times); "never" → CORRECTION 88 %. The negated action itself is always found (ACTION#1 0.98), so the pipeline would execute the forbidden command with an extra bogus action "not". |

Mechanism: in training the **only** token sequence between two actions, or two targets, is a correction connector. The model therefore learned "same-type entity … X … same-type entity ⇒ X is a correction" and, secondarily, "second same-type entity ⇒ TARGET" because `A … T` is 3× more frequent than `A … A` without a correction.

### 5.2 Any unknown word adjacent to an entity is pulled into an entity (P17, P18, P04, P20, P28, P29)

| probe | exact | Δ | evidence |
|---|---:|---:|---|
| P18 quantifier before target | **0.165** | −0.72 | 453 `O→I-ACTION`: "melee four health pack" → "melee four" becomes the action; "some" → ACTION 96 %, "both" 78 %, "three" 75 %, "several" 73 %, "four" 70 %; "every" / "each" split ACTION ~50 % / CORRECTION ~35 %; "one of the" → CORRECTION 33 % ("wrong one" prior); "all the" → CORRECTION 22 %. ACTION#1 exact drops to 0.60 — the quantifier damages the action span, not the target (TARGET#1 0.93). |
| P17 adjective before target | **0.181** | −0.70 | 776 `O→B-TARGET`: the adjective becomes its own TARGET span, then the noun another one. No adjective is safe: "purple", "nearest", "small", "second", "closest", "green", "huge" are 0 % O; the best are "next" 71 %, "red" 62 %, "blue" 55 %. The noun is still found (TARGET#1 0.92), so a consumer that takes the *last* TARGET span is right 77 % of the time (legacy metric 0.772) while a consumer that takes the first or all spans is wrong. |
| P20 question lead-in | **0.519** | −0.41 | "is it possible to" 0 % O ("possible" → ACTION), "would it be possible to" 0 %, "are you able to" 12 % ("able" → ACTION), "is there a way to" 7 % ("way" → CORRECTION), "any chance you can" 38 % ("chance" → CORRECTION), "why not" 3 %. Lead-ins built from training request words are perfect: "what about", "how about you/we", "what if you", "why don't you", "do you want to" 100 % O. |
| P28 subordinate clause | **0.468** | −0.44 | verbs in the clause become ACTION ("get" 100×, "moves" 73×, "comes" 72×); "as soon as possible" is shredded into ACTION/TARGET/CORRECTION; post-command clauses are worse than pre-command ones ("when you get the chance", "when it comes closer", "before it is too late", "once you are near enough", "as soon as possible", "if it is still there" all 0 % O; "as soon as you can", "once you are there", "if you see it" 100 % O). |
| P29 game chatter | **0.488** | −0.44 | "nice shot" → ACTION 77 %, "be careful" → ACTION 46 % / CORRECTION 31 %, "oh no" → CORRECTION 56 %, "no way" 38 % CORRECTION, "this is hard" → CORRECTION 28 %; "yes", "yeah", "over there", "wow", "oh gosh" are left alone. |
| P04 politeness suffix | **0.736** | −0.18 | "quickly" is O only 10 % (CORRECTION 49 %, ACTION 38 %), "thanks" 64 %, "thank you" 69 %, "for me" 83 %; "please", "pls", "now", "okay", "alright", "if you can", "when you can" are 100 % O because they are training preamble/request words. |

Mechanism: the training O vocabulary is ~80 fixed words (greetings, fillers, request phrases, 5 prepositions). The classifier has never had to say O for an unknown word standing next to an entity, so it says ACTION after a request phrase, TARGET after an action, and CORRECTION for anything with a "no/not/one/that" flavour or in the slot where corrections sit.

### 5.3 Roles are decided by position (P03, P05, P26, P25, P01, P27)

| probe | exact | Δ | evidence |
|---|---:|---:|---|
| P03 vocative suffix | **0.382** | −0.53 | the trailing character name is labelled TARGET in 460 of 1,000 sentences (CORRECTION 14, ACTION 6). Names are 114 training words that were always O at the start of the sentence; moved to the end they fill the TARGET slot. |
| P26 target before action | **0.393** | −0.45† | the fronted target is lost (O) in 186 sentences or labelled ACTION in 96; the action that follows it is then labelled `I-ACTION` in 237 sentences, i.e. read as the continuation of a multi-word action that began at the target ("that shell roll left" → "shell roll left"). TARGET#1 exact 0.68, ACTION#1 0.82. |
| P25 target only | **0.617** | −0.22† | split by context (Table 7): when the target is the **first word** of the utterance ("that nightmare" with no preamble) exact-match is **0.062** (n = 162); with a name/greeting or preposition in front it is 0.71–0.73. A bare noun is read as O (207) or as an ACTION (141), because the first entity after the preamble is an action in 44,000 of 45,000 training sentences. |
| P01 bare "A p? T" | **0.733** | −0.15 | the target is missed (`B-TARGET → O`) 178 times. Breakdown: single-word target with a preposition 0.92 exact-span, without a preposition **0.60** ("block lycan", "hop boss"); multi-word targets 0 of 32. The same sentences with a name or greeting in front (P02) score 0.88 = matched control. So it is the utterance *starting* with the action that suppresses the target. |
| P05 name between request and action | **0.764** | −0.16 | the name is labelled ACTION in 138 of 1,000 ("do me a favor and Sephiroth inspect" → action = "Sephiroth"); the real action is then often `I-ACTION`. |
| P27 character name as target | **0.521** | −0.36 | 438 of 800 names are found as TARGET, 334 are all-O, 28 partial. Expected given the data; included because "attack Bowser" is a plausible command. Not a structural finding. |

### 5.4 Correction connectors are recognised by context, not by their words (P09, P14, P23, P10, P11, P12, P13)

| probe | exact | Δ | evidence |
|---|---:|---:|---|
| P23 hesitation before the connector | **0.329** | −0.46 | two failure modes. (a) The filler is absorbed as the start of the correction: `B-CORRECTION → I-CORRECTION` 305 times ("uh my bad", "uh nevermind"); harmless for a consumer that only needs the correction detected, fatal for exact spans. (b) Verb-like connectors flip to ACTION after a hesitation: "hang on" 0.00, "cancel that" 0.00, "hold on" 0.04, "switch that" 0.12, "that's wrong" 0.25, "fix that" 0.32 exact, while "nope", "i mean", "never mind", "not that one" stay at 1.00. CORRECTION#1 exact 0.69 against 0.98–1.00 in P10/P11/P13. 528 BIO violations — the most of any probe. |
| P09 connector before the command | **0.406** | −0.43† | CORRECTION#1 exact **0.52**; 359 `B-CORRECTION → O`. Worst at the start: "i meant" 0.10, "nope" 0.25, "sorry" 0.27, "uh no" 0.27, "i mean" 0.27, "hang on" 0.29, "hold on" 0.33; best: "not that" 0.90, "wait no" 0.84, "wrong one" 0.82, "ignore that" 0.81. The action after it is fine (0.98). |
| P14 connector alone | **0.628** | −0.21† | "sorry" alone 0.04, "i meant" 0.38, "my bad" 0.42, "i mean" 0.44; "not that", "not that one", "wait no", "ignore that" ≥ 0.94. With a preamble in front (e.g. "Phoenix actually") the connector survives far better than as the first word (Table 7: 0.73 vs 0.25). |
| P10 connector at the end | 0.907 | +0.07† | every one of the 26 connectors is exact 1.00 at the end of the utterance. Combined with P09/P14 this shows the connector is detected from what precedes it (an entity), not from its own words. |
| P11 `A T C A T` | 0.673 | −0.17† | the unseen combination itself is handled: ACTION#2 0.95, CORRECTION 0.99, TARGET#2 0.95; the loss is TARGET#1 (0.89) plus extra CORRECTION spans on "that"/"on" (the training-label noise). |
| P13 `A C A C A` | 0.708 | −0.13† | ACTION#3 0.91 vs ACTION#1 0.98; the third action is labelled TARGET 102 times — the same positional drift as P08, milder because the connectors are real corrections. |
| P12 `A C p T` | 0.783 | −0.06† | handled; the hypothesis "target after `A C` becomes an action" is **not** confirmed (TARGET 0.94). The remaining errors are "that that" / "on on" adjacency after connectors ending in "that"/"on" (105 `O → I-CORRECTION`). |

### 5.5 Robust (within ±0.09 of the matched control)

P22 false starts (+0.04; "can you can you", "the the", "the uh the" 100 % O), P24 Whisper punctuation (−0.03; of 2,220 punctuation sub-tokens 97 % are O, spans are not broken by commas or full stops), P02 name/greeting without request phrase (0.00), P19 declarative lead-ins (−0.05; only "it's time to" (time → CORRECTION 32 %) and bare "quickly" (ACTION 41 %) misbehave; "i think", "i want you to", "let's", "we should", "maybe" are O ≥ 93 %), P21 filler between entities (−0.09 exact, but note TARGET#1 exact is 0.77 against 0.91 in the comparable probes P02/P10/P19: a target right after "uh um" is labelled ACTION 124 times, so this is a mild weakness rather than none), P10 dangling final correction (+0.07).

---

## 6. Cross-cutting conclusions

1. **The model's weakness is structural, not lexical.** With a 100 % in-vocabulary entity set, leaving the training grammar costs 29 points of sentence exact-match on average and up to 80 points; the open-vocabulary tests in `other_methodology/` cannot see this because they keep the grammar.
2. **The single most damaging gap is the absence of coordination, exclusion and negation in training** (P06/P07/P08/P15/P16: 0.05–0.48). For a voice game this is the difference between "jump then duck" being two commands or a repaired one, and between "hit the goblin not the villager" hitting the goblin or the villager.
3. **The second gap is the closed O-vocabulary.** Every unseen function word (adjective, quantifier, adverb, auxiliary, chatter) is entity material to this model. Whisper transcripts of real players will contain such words in every other utterance.
4. **The third gap is positional role assignment.** Anything the user says *before* the first action (a fronted target, a connector, a bare noun) is mis-typed or dropped, and anything said *after* the last target (a name, "quickly", "thanks") is typed as TARGET or CORRECTION.
5. **Corrections are detected from context.** Detection is perfect after an entity and poor at the start of an utterance or after a hesitation; the verb-like connectors ("hold on", "hang on", "cancel that", "switch that", "fix that") are the fragile ones.
6. Things that do **not** need fixing: punctuation, fillers inside the command, false starts, missing request phrase, first-person lead-ins, trailing corrections, `A C p T`, `A T C A T`.

## 7. What this implies for the training template

Not part of the brief, but the fixes follow directly from the probes and are cheap to express in Chatette:

- Add rules with two actions / two targets joined by `~[conj]` (and, then, and then, next, or, as well as, plus) with **no** correction, and with three actions.
- Add negation (`don't`, `do not`, `never`, `you must not`) and exclusion (`not`, `but not`, `except`, `instead of`, `rather than`) rules whose connective words are O.
- Give `@[target]` an optional `~[adj]` / `~[quant]` modifier (gold O or, if preferred, inside the span — but consistently).
- Add rules with the correction connector first (`C R? A p? T`) and alone, and with a filler before the connector.
- Add trailing vocatives and politeness tails (`A p? T ~[character]`, `A p? T please / now / thanks / quickly`).
- Add target-only and target-first utterances, and a large `~[o_words]` alias of ordinary adverbs/auxiliaries/chatter used in O positions, so the classifier learns that unknown words default to O.
- Fix the label source: label from Chatette offsets rather than `convert_token.py`'s keyword match (removes the "that/on/mind → CORRECTION" noise that already costs ~2 points in-distribution).

`gamebert_v2/` in the Chatette repository already implements several of these for the Whack-a-Word vocabulary; this probe set can be rerun unchanged against any retrained model (`run_structure_probe.py --model <path>`) to verify the gain structure by structure.

---

## 8. Files

```
GAMEBERT_data/structure_probe/
  gamebert_structure_probe.chatette   the Chatette file (rules + generated vocabulary)
  probe_rules.chatette                hand-written rules and probe-only aliases
  build_probe_template.py             assembles the template from the training templates
  run_structure_probe.py              evaluation (model → results/)
  plot_structure_probe.py             figure
  generated/train/output.*.json       32,800 generated sentences; generated_chatette.log
  results/structure_probe_results.json, summary.csv, probe_tables.md, predictions.jsonl,
          structure_probe_exact_match.png
  README.md                           how to reproduce / extend
```

---

# Appendix — complete tables (generated by `run_structure_probe.py`)

Legend: exact = sentence exact-match; F1 = strict span F1; ACT/TGT/COR = ACTION/TARGET/CORRECTION; failure examples show `word[GOLD>PRED]` for every mislabelled word, abbreviations B-ACT/I-ACT/B-TGT/I-TGT/B-COR/I-COR.

### Table 1 — per-probe scores (sorted by sentence exact-match)

| probe | family | n | sentence exact (95% CI) | Δ vs control | Δ vs matched control (coverage) | token acc | span F1 micro | F1 ACT | F1 TGT | F1 COR | legacy last-span |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P16_exclusion_but_not | D negation | 1000 | 0.045 (0.033–0.058) | -0.795 | – | 0.829 | 0.762 | 0.805 | 0.910 | – | 0.052 |
| P08_three_actions_sequence | B coordination | 1000 | 0.098 (0.080–0.117) | -0.742 | – | 0.832 | 0.606 | 0.727 | – | – | 0.222 |
| P18_quantifier_before_target | E noun phrase | 1000 | 0.165 (0.143–0.189) | -0.675 | -0.717 (100%) | 0.874 | 0.684 | 0.546 | 0.922 | – | 0.192 |
| P17_adjective_before_target | E noun phrase | 1200 | 0.181 (0.160–0.203) | -0.659 | -0.701 (100%) | 0.847 | 0.787 | 0.912 | 0.698 | – | 0.772 |
| P06_two_actions_conjoined | B coordination | 1200 | 0.295 (0.269–0.321) | -0.545 | – | 0.905 | 0.781 | 0.806 | 0.839 | – | 0.486 |
| P23_filler_before_correction | G disfluency | 1000 | 0.329 (0.299–0.358) | -0.511 | -0.456 (100%) | 0.916 | 0.835 | 0.900 | 0.897 | 0.672 | 0.639 |
| P03_vocative_suffix | A carrier phrase | 1000 | 0.382 (0.352–0.412) | -0.458 | -0.532 (100%) | 0.877 | 0.779 | 0.940 | 0.592 | – | 0.382 |
| P26_target_before_action | I no action | 1000 | 0.393 (0.364–0.423) | -0.447 | – | 0.892 | 0.785 | 0.835 | 0.742 | – | 0.563 |
| P09_correction_before_command | C correction position | 1000 | 0.406 (0.376–0.436) | -0.434 | – | 0.895 | 0.803 | 0.930 | 0.923 | 0.583 | 0.481 |
| P07_two_targets_conjoined | B coordination | 1200 | 0.456 (0.428–0.483) | -0.384 | – | 0.908 | 0.825 | 0.836 | 0.899 | – | 0.516 |
| P28_narrative_clause | K embedding | 1200 | 0.468 (0.440–0.498) | -0.371 | -0.444 (100%) | 0.889 | 0.766 | 0.793 | 0.816 | – | 0.643 |
| P15_negated_command | D negation | 1000 | 0.483 (0.452–0.515) | -0.357 | -0.444 (100%) | 0.915 | 0.824 | 0.831 | 0.925 | – | 0.821 |
| P29_game_chatter | K embedding | 1200 | 0.487 (0.459–0.515) | -0.352 | -0.441 (100%) | 0.876 | 0.778 | 0.826 | 0.847 | – | 0.654 |
| P20_question_leadin | F lead-in | 1000 | 0.519 (0.488–0.549) | -0.321 | -0.413 (100%) | 0.919 | 0.809 | 0.831 | 0.916 | – | 0.779 |
| P27_character_name_as_target | J name as target | 800 | 0.521 (0.487–0.555) | -0.318 | -0.360 (100%) | 0.919 | 0.847 | 0.976 | 0.690 | – | 0.541 |
| P25_target_only | I no action | 1000 | 0.617 (0.586–0.645) | -0.223 | – | 0.857 | 0.683 | – | 0.750 | – | 0.617 |
| P14_correction_only | C correction position | 600 | 0.628 (0.588–0.665) | -0.211 | – | 0.879 | 0.678 | – | – | 0.712 | 0.660 |
| P11_correction_repeats_action_and_target | C correction position | 1000 | 0.673 (0.644–0.701) | -0.167 | – | 0.963 | 0.932 | 0.947 | 0.916 | 0.931 | 0.869 |
| P13_double_action_correction | C correction position | 1000 | 0.708 (0.680–0.736) | -0.132 | – | 0.971 | 0.950 | 0.959 | – | 0.977 | 0.814 |
| P01_bare_action_target | A carrier phrase | 1000 | 0.733 (0.705–0.762) | -0.107 | -0.149 (100%) | 0.900 | 0.889 | 0.938 | 0.837 | – | 0.733 |
| P04_politeness_suffix | A carrier phrase | 1000 | 0.736 (0.709–0.763) | -0.104 | -0.178 (100%) | 0.956 | 0.877 | 0.923 | 0.886 | – | 0.740 |
| P05_name_between_request_and_action | A carrier phrase | 1000 | 0.764 (0.738–0.790) | -0.076 | -0.164 (100%) | 0.959 | 0.892 | 0.890 | 0.903 | – | 0.898 |
| P12_correction_from_action_to_target | C correction position | 1000 | 0.783 (0.756–0.810) | -0.057 | – | 0.974 | 0.930 | 0.958 | 0.920 | 0.912 | 0.801 |
| P21_filler_between_entities | G disfluency | 1000 | 0.826 (0.802–0.850) | -0.014 | -0.085 (100%) | 0.978 | 0.890 | 0.930 | 0.830 | – | 0.832 |
| P24_whisper_punctuation | H surface form | 1200 | 0.827 (0.804–0.847) | -0.013 | -0.035 (100%) | 0.972 | 0.933 | 0.951 | 0.910 | 0.929 | 0.872 |
| P00_control_in_distribution | control | 3000 | 0.840 (0.826–0.853) | +0.000 | +0.000 (100%) | 0.979 | 0.948 | 0.963 | 0.914 | 0.953 | 0.913 |
| P02_prefix_without_request | A carrier phrase | 1000 | 0.880 (0.859–0.900) | +0.040 | -0.002 (100%) | 0.969 | 0.939 | 0.949 | 0.931 | – | 0.895 |
| P19_first_person_leadin | F lead-in | 1200 | 0.882 (0.863–0.900) | +0.043 | -0.047 (100%) | 0.978 | 0.933 | 0.966 | 0.918 | – | 0.906 |
| P10_dangling_final_correction | C correction position | 1000 | 0.907 (0.889–0.925) | +0.067 | – | 0.985 | 0.967 | 0.964 | 0.930 | 0.989 | 0.948 |
| P22_false_start_repetition | G disfluency | 1000 | 0.919 (0.902–0.935) | +0.079 | +0.037 (100%) | 0.989 | 0.955 | 0.965 | 0.950 | – | 0.934 |

### Table 2 — error typology per probe (gold spans: correct / boundary / wrong type / missed; predicted spans with no gold overlap: spurious)

| probe | gold spans | correct | boundary | wrong type | missed | spurious | BIO violations | top O-words tagged as entity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| P16_exclusion_but_not | 3000 | 2713 | 119 | 139 | 29 | 1114 | 35 | not→CORRECTION ×293, except→CORRECTION ×188, but→CORRECTION ×137, leave→ACTION ×133, rather→CORRECTION ×131 |
| P08_three_actions_sequence | 3000 | 2083 | 541 | 367 | 9 | 764 | 238 | then→CORRECTION ×269, also→CORRECTION ×256, next→ACTION ×232, followed→ACTION ×210, by→ACTION ×78 |
| P18_quantifier_before_target | 2000 | 1529 | 438 | 27 | 6 | 447 | 92 | all→CORRECTION ×101, some→ACTION ×69, several→ACTION ×65, couple→ACTION ×65, one→CORRECTION ×62 |
| P17_adjective_before_target | 2400 | 2279 | 61 | 40 | 20 | 960 | 84 | white→TARGET ×62, yellow→TARGET ×61, old→TARGET ×57, purple→TARGET ×55, small→TARGET ×45 |
| P06_two_actions_conjoined | 3587 | 2993 | 339 | 230 | 25 | 440 | 153 | then→CORRECTION ×152, next→ACTION ×148, also→CORRECTION ×106, followed→ACTION ×98, followed→CORRECTION ×56 |
| P23_filler_before_correction | 3499 | 3038 | 356 | 66 | 39 | 88 | 528 | uh→CORRECTION ×75, that→CORRECTION ×40, listen→ACTION ×18, on→CORRECTION ×11, oi→ACTION ×5 |
| P03_vocative_suffix | 1658 | 1437 | 55 | 51 | 115 | 499 | 12 | chief→TARGET ×13, cloud→TARGET ×11, yennefer→TARGET ×10, darkknight→TARGET ×10, guy→TARGET ×10 |
| P26_target_before_action | 2000 | 1502 | 98 | 211 | 189 | 28 | 213 | listen→ACTION ×7, oi→ACTION ×5, i→CORRECTION ×3, listen→CORRECTION ×3, ready→CORRECTION ×2 |
| P09_correction_before_command | 2501 | 1960 | 267 | 31 | 243 | 37 | 267 | listen→ACTION ×15, that→CORRECTION ×11, oi→ACTION ×6, on→CORRECTION ×4, listen→CORRECTION ×2 |
| P07_two_targets_conjoined | 3600 | 3229 | 137 | 148 | 86 | 669 | 55 | as→CORRECTION ×212, as→ACTION ×180, or→CORRECTION ×134, also→CORRECTION ×79, listen→ACTION ×17 |
| P28_narrative_clause | 2012 | 1837 | 112 | 36 | 27 | 785 | 143 | get→ACTION ×100, moves→ACTION ×73, comes→ACTION ×72, as→CORRECTION ×60, chance→TARGET ×55 |
| P15_negated_command | 1518 | 1462 | 38 | 18 | 0 | 507 | 18 | not→ACTION ×344, never→CORRECTION ×115, not→CORRECTION ×21, never→ACTION ×16, that→CORRECTION ×11 |
| P29_game_chatter | 1807 | 1665 | 82 | 43 | 17 | 689 | 168 | no→CORRECTION ×108, nice→ACTION ×77, shot→ACTION ×73, careful→ACTION ×48, be→ACTION ×47 |
| P20_question_leadin | 1468 | 1410 | 40 | 12 | 6 | 542 | 174 | possible→ACTION ×144, able→ACTION ×80, be→ACTION ×79, way→CORRECTION ×78, chance→CORRECTION ×53 |
| P27_character_name_as_target | 1600 | 1223 | 23 | 13 | 341 | 15 | 7 | listen→ACTION ×12, oi→ACTION ×3, on→CORRECTION ×1, that→CORRECTION ×1 |
| P25_target_only | 1000 | 628 | 31 | 142 | 199 | 13 | 11 | storm→ACTION ×4, red→ACTION ×2, dom→ACTION ×1, frost→ACTION ×1, jett→ACTION ×1 |
| P14_correction_only | 600 | 403 | 129 | 6 | 62 | 7 | 147 | echo→ACTION ×1, freeman→ACTION ×1, hey→CORRECTION ×1, knuckles→ACTION ×1, link→ACTION ×1 |
| P11_correction_repeats_action_and_target | 5000 | 4740 | 152 | 80 | 28 | 164 | 53 | that→CORRECTION ×67, listen→ACTION ×35, on→CORRECTION ×28, oi→TARGET ×22, look→CORRECTION ×5 |
| P13_double_action_correction | 5000 | 4820 | 64 | 102 | 14 | 151 | 35 | listen→ACTION ×66, oi→TARGET ×47, psst→TARGET ×18, look→CORRECTION ×18, oi→ACTION ×8 |
| P01_bare_action_target | 2000 | 1691 | 63 | 68 | 178 | 1 | 14 | that→CORRECTION ×1, on→CORRECTION ×1, on→ACTION ×1 |
| P04_politeness_suffix | 1659 | 1501 | 71 | 44 | 43 | 158 | 30 | quickly→CORRECTION ×46, thanks→CORRECTION ×39, quickly→ACTION ×36, thank→CORRECTION ×26, me→TARGET ×16 |
| P05_name_between_request_and_action | 1510 | 1414 | 55 | 38 | 3 | 144 | 37 | link→ACTION ×11, sub-zero→ACTION ×8, notch→ACTION ×7, noobmaster→ACTION ×6, echo→ACTION ×6 |
| P12_correction_from_action_to_target | 3000 | 2856 | 122 | 20 | 2 | 93 | 48 | that→CORRECTION ×72, listen→ACTION ×39, on→CORRECTION ×18, listen→CORRECTION ×7, oi→ACTION ×6 |
| P21_filler_between_entities | 1683 | 1518 | 41 | 119 | 5 | 15 | 12 | listen→ACTION ×9, that→CORRECTION ×6, on→CORRECTION ×2, that→ACTION ×1 |
| P24_whisper_punctuation | 2724 | 2537 | 75 | 51 | 61 | 46 | 23 | listen→ACTION ×29, that→CORRECTION ×7, oi→ACTION ×5, on→CORRECTION ×4, listen→CORRECTION ×1 |
| P00_control_in_distribution | 9090 | 8769 | 213 | 96 | 12 | 247 | 52 | listen→ACTION ×109, that→CORRECTION ×81, oi→ACTION ×34, on→CORRECTION ×29, oi→TARGET ×27 |
| P02_prefix_without_request | 2000 | 1863 | 64 | 39 | 34 | 11 | 20 | ready→ACTION ×7, on→CORRECTION ×3, link→ACTION ×1, tails→ACTION ×1, up→ACTION ×1 |
| P19_first_person_leadin | 1787 | 1716 | 47 | 17 | 7 | 97 | 62 | time→CORRECTION ×50, quickly→ACTION ×18, guess→ACTION ×12, maybe→CORRECTION ×5, hurry→CORRECTION ×2 |
| P10_dangling_final_correction | 2520 | 2451 | 34 | 25 | 10 | 41 | 15 | listen→ACTION ×14, that→CORRECTION ×13, oi→ACTION ×5, on→CORRECTION ×5, listen→CORRECTION ×2 |
| P22_false_start_repetition | 2000 | 1927 | 51 | 21 | 1 | 17 | 20 | listen→ACTION ×9, that→CORRECTION ×7, on→CORRECTION ×3, ready→ACTION ×1, oi→ACTION ×1 |

### Table 3 — word-level confusion (gold rows → predicted columns, collapsed B/I), all structural probes

| gold \ pred | O | ACTION | TARGET | CORRECTION |
|---|---:|---:|---:|---:|
| O | 127044 | 4310 | 1659 | 4590 |
| ACTION | 229 | 45282 | 1095 | 72 |
| TARGET | 1519 | 1525 | 23158 | 109 |
| CORRECTION | 744 | 343 | 0 | 13468 |

### Table 4 — control exact-match by entity signature (A=action, T=target, C=correction)

| signature | n | sentence exact |
|---|---:|---:|
| A | 705 | 0.976 |
| A C A | 763 | 0.899 |
| A C A T | 374 | 0.762 |
| A C A T C T | 381 | 0.669 |
| A T | 397 | 0.882 |
| A T C T | 380 | 0.671 |

### Table 5 — probe-only phrases: how often every word of the phrase is predicted O (gold), and what it is predicted as otherwise

| probe | alias | phrase | n | all words O | sentence exact | predicted type share over the phrase's words |
|---|---|---|---:|---:|---:|---|
| P04_politeness_suffix | ~[polite tail] | quickly | 94 | 0.10 | 0.10 | CORRECTION 49%, ACTION 38%, O 10%, TARGET 3% |
| P04_politeness_suffix | ~[polite tail] | thanks | 110 | 0.64 | 0.59 | O 64%, CORRECTION 36%, ACTION 1% |
| P04_politeness_suffix | ~[polite tail] | thank you | 85 | 0.69 | 0.60 | O 85%, CORRECTION 15% |
| P04_politeness_suffix | ~[polite tail] | for me | 107 | 0.83 | 0.73 | O 92%, TARGET 8%, ACTION 1% |
| P04_politeness_suffix | ~[polite tail] | alright | 143 | 0.99 | 0.81 | O 99%, CORRECTION 1% |
| P04_politeness_suffix | ~[polite tail] | okay | 145 | 1.00 | 0.84 | O 100% |
| P04_politeness_suffix | ~[polite tail] | please | 129 | 1.00 | 0.82 | O 100% |
| P04_politeness_suffix | ~[polite tail] | pls | 95 | 1.00 | 0.91 | O 100% |
| P04_politeness_suffix | ~[polite tail] | if you can | 92 | 1.00 | 0.85 | O 100% |
| P04_politeness_suffix | ~[polite tail] | now | 92 | 1.00 | 0.88 | O 100% |
| P04_politeness_suffix | ~[polite tail] | when you can | 77 | 1.00 | 0.90 | O 100% |
| P06_two_actions_conjoined | ~[conj action] | next | 169 | 0.07 | 0.04 | ACTION 88%, O 7%, CORRECTION 5% |
| P06_two_actions_conjoined | ~[conj action] | followed by | 171 | 0.09 | 0.06 | O 43%, ACTION 35%, CORRECTION 21%, TARGET 1% |
| P06_two_actions_conjoined | ~[conj action] | then | 194 | 0.19 | 0.17 | CORRECTION 77%, O 19%, ACTION 4% |
| P06_two_actions_conjoined | ~[conj action] | and also | 152 | 0.22 | 0.18 | O 61%, CORRECTION 35%, ACTION 4% |
| P06_two_actions_conjoined | ~[conj action] | and then | 158 | 0.97 | 0.84 | O 99%, CORRECTION 1%, ACTION 1% |
| P06_two_actions_conjoined | ~[conj action] | and | 233 | 1.00 | 0.70 | O 100% |
| P06_two_actions_conjoined | ~[conj action] | after this | 189 | 1.00 | 0.03 | O 100% |
| P07_two_targets_conjoined | ~[conj target] | as well as | 197 | 0.00 | 0.00 | CORRECTION 36%, O 34%, ACTION 30% |
| P07_two_targets_conjoined | ~[conj target] | or | 190 | 0.21 | 0.14 | CORRECTION 70%, O 20%, ACTION 7%, TARGET 2% |
| P07_two_targets_conjoined | ~[conj target] | and also | 189 | 0.54 | 0.38 | O 77%, CORRECTION 21%, ACTION 2% |
| P07_two_targets_conjoined | ~[conj target] | plus | 212 | 0.94 | 0.75 | O 94%, CORRECTION 6% |
| P07_two_targets_conjoined | ~[conj target] | and then | 208 | 0.99 | 0.75 | O 100%, CORRECTION 0% |
| P07_two_targets_conjoined | ~[conj target] | and | 258 | 1.00 | 0.63 | O 100% |
| P08_three_actions_sequence | ~[conj action] | followed by | 305 | 0.05 | 0.01 | ACTION 47%, O 31%, CORRECTION 21%, TARGET 1% |
| P08_three_actions_sequence | ~[conj action] | next | 255 | 0.05 | 0.01 | ACTION 91%, O 6%, CORRECTION 4% |
| P08_three_actions_sequence | ~[conj action] | then | 276 | 0.08 | 0.02 | CORRECTION 86%, O 8%, ACTION 6% |
| P08_three_actions_sequence | ~[conj action] | and also | 301 | 0.11 | 0.03 | O 55%, CORRECTION 42%, ACTION 2% |
| P08_three_actions_sequence | ~[conj action] | and then | 273 | 0.86 | 0.25 | O 93%, CORRECTION 6%, ACTION 1% |
| P08_three_actions_sequence | ~[conj action] | after this | 297 | 0.98 | 0.02 | O 99%, ACTION 1%, CORRECTION 0% |
| P08_three_actions_sequence | ~[conj action] | and | 350 | 1.00 | 0.31 | O 100% |
| P15_negated_command | ~[negation] | never | 131 | 0.00 | 0.00 | CORRECTION 88%, ACTION 12% |
| P15_negated_command | ~[negation] | you should not | 122 | 0.00 | 0.00 | O 67%, ACTION 31%, CORRECTION 3% |
| P15_negated_command | ~[negation] | you must not | 119 | 0.00 | 0.00 | O 67%, ACTION 33%, CORRECTION 1% |
| P15_negated_command | ~[negation] | do not | 133 | 0.07 | 0.07 | O 53%, ACTION 43%, CORRECTION 4% |
| P15_negated_command | ~[negation] | make sure you don't | 135 | 1.00 | 0.96 | O 100% |
| P15_negated_command | ~[negation] | please don't | 123 | 1.00 | 0.97 | O 100% |
| P15_negated_command | ~[negation] | whatever you do don't | 120 | 1.00 | 0.97 | O 100% |
| P15_negated_command | ~[negation] | don't | 117 | 1.00 | 0.94 | O 100% |
| P16_exclusion_but_not | ~[exclusion] | but leave | 134 | 0.00 | 0.00 | ACTION 50%, O 40%, CORRECTION 10% |
| P16_exclusion_but_not | ~[exclusion] | rather than | 131 | 0.00 | 0.00 | CORRECTION 100%, O 0% |
| P16_exclusion_but_not | ~[exclusion] | instead of | 131 | 0.00 | 0.00 | CORRECTION 65%, O 35% |
| P16_exclusion_but_not | ~[exclusion] | and not | 130 | 0.00 | 0.00 | O 50%, CORRECTION 35%, ACTION 15% |
| P16_exclusion_but_not | ~[exclusion] | not | 111 | 0.00 | 0.00 | CORRECTION 99%, ACTION 1% |
| P16_exclusion_but_not | ~[exclusion] | but not | 111 | 0.00 | 0.00 | CORRECTION 92%, ACTION 8% |
| P16_exclusion_but_not | ~[exclusion] | except for | 117 | 0.05 | 0.03 | CORRECTION 49%, O 37%, ACTION 14% |
| P16_exclusion_but_not | ~[exclusion] | except | 135 | 0.39 | 0.30 | CORRECTION 61%, O 39% |
| P17_adjective_before_target | ~[adj] | purple | 65 | 0.00 | 0.00 | TARGET 85%, ACTION 15% |
| P17_adjective_before_target | ~[adj] | nearest | 65 | 0.00 | 0.00 | TARGET 68%, ACTION 32% |
| P17_adjective_before_target | ~[adj] | small | 57 | 0.00 | 0.00 | TARGET 79%, ACTION 21% |
| P17_adjective_before_target | ~[adj] | second | 54 | 0.00 | 0.00 | TARGET 74%, ACTION 26% |
| P17_adjective_before_target | ~[adj] | closest | 47 | 0.00 | 0.00 | TARGET 92%, ACTION 8% |
| P17_adjective_before_target | ~[adj] | green | 47 | 0.00 | 0.00 | TARGET 83%, ACTION 17% |
| P17_adjective_before_target | ~[adj] | huge | 45 | 0.00 | 0.00 | TARGET 71%, ACTION 29% |
| P17_adjective_before_target | ~[adj] | yellow | 73 | 0.03 | 0.00 | TARGET 84%, ACTION 14%, O 3% |
| P17_adjective_before_target | ~[adj] | white | 71 | 0.06 | 0.06 | TARGET 87%, ACTION 7%, O 6% |
| P17_adjective_before_target | ~[adj] | old | 63 | 0.08 | 0.06 | TARGET 90%, O 8%, ACTION 2% |
| P17_adjective_before_target | ~[adj] | little | 55 | 0.13 | 0.13 | TARGET 64%, ACTION 18%, O 13%, CORRECTION 6% |
| P17_adjective_before_target | ~[adj] | tall | 47 | 0.13 | 0.13 | TARGET 72%, ACTION 15%, O 13% |
| P17_adjective_before_target | ~[adj] | last | 71 | 0.14 | 0.14 | CORRECTION 41%, TARGET 38%, O 14%, ACTION 7% |
| P17_adjective_before_target | ~[adj] | scary | 58 | 0.33 | 0.26 | TARGET 66%, O 33%, ACTION 2% |
| P17_adjective_before_target | ~[adj] | big | 49 | 0.37 | 0.31 | TARGET 53%, O 37%, ACTION 6%, CORRECTION 4% |
| P17_adjective_before_target | ~[adj] | angry | 65 | 0.37 | 0.31 | TARGET 52%, O 37%, ACTION 11% |
| P17_adjective_before_target | ~[adj] | other | 56 | 0.46 | 0.41 | O 46%, TARGET 43%, ACTION 11% |
| P17_adjective_before_target | ~[adj] | tiny | 51 | 0.51 | 0.45 | O 51%, TARGET 37%, ACTION 12% |
| P17_adjective_before_target | ~[adj] | blue | 58 | 0.55 | 0.45 | O 55%, TARGET 45% |
| P17_adjective_before_target | ~[adj] | red | 56 | 0.62 | 0.54 | O 62%, TARGET 38% |
| P17_adjective_before_target | ~[adj] | next | 49 | 0.71 | 0.69 | O 71%, TARGET 29% |
| P17_adjective_before_target | ~[det] | that | 379 | 0.95 | 0.24 | O 95%, CORRECTION 5%, ACTION 0% |
| P17_adjective_before_target | ~[det] | this | 412 | 1.00 | 0.11 | O 100% |
| P17_adjective_before_target | ~[det] | the | 409 | 1.00 | 0.20 | O 100% |
| P18_quantifier_before_target | ~[quant] | a few | 82 | 0.00 | 0.00 | O 50%, ACTION 37%, CORRECTION 12%, TARGET 1% |
| P18_quantifier_before_target | ~[quant] | a couple of | 78 | 0.00 | 0.00 | O 67%, ACTION 28%, TARGET 3%, CORRECTION 3% |
| P18_quantifier_before_target | ~[quant] | one of the | 62 | 0.00 | 0.00 | O 67%, CORRECTION 33% |
| P18_quantifier_before_target | ~[quant] | some | 72 | 0.03 | 0.03 | ACTION 96%, O 3%, TARGET 1% |
| P18_quantifier_before_target | ~[quant] | four | 78 | 0.10 | 0.09 | ACTION 70%, TARGET 17%, O 10%, CORRECTION 3% |
| P18_quantifier_before_target | ~[quant] | all of the | 78 | 0.12 | 0.09 | O 70%, CORRECTION 28%, ACTION 1% |
| P18_quantifier_before_target | ~[quant] | every | 82 | 0.16 | 0.16 | ACTION 50%, CORRECTION 33%, O 16%, TARGET 1% |
| P18_quantifier_before_target | ~[quant] | each | 83 | 0.17 | 0.14 | ACTION 46%, CORRECTION 37%, O 17% |
| P18_quantifier_before_target | ~[quant] | three | 76 | 0.21 | 0.21 | ACTION 75%, O 21%, CORRECTION 4% |
| P18_quantifier_before_target | ~[quant] | both | 74 | 0.22 | 0.18 | ACTION 78%, O 22% |
| P18_quantifier_before_target | ~[quant] | several | 89 | 0.26 | 0.24 | ACTION 73%, O 26%, CORRECTION 1% |
| P18_quantifier_before_target | ~[quant] | all the | 80 | 0.41 | 0.40 | O 71%, CORRECTION 22%, ACTION 7%, TARGET 1% |
| P18_quantifier_before_target | ~[quant] | any | 66 | 0.68 | 0.64 | O 68%, CORRECTION 21%, ACTION 11% |
| P19_first_person_leadin | ~[leadin] | it's time to | 52 | 0.04 | 0.04 | O 68%, CORRECTION 32% |
| P19_first_person_leadin | ~[leadin] | quickly | 44 | 0.59 | 0.52 | O 59%, ACTION 41% |
| P19_first_person_leadin | ~[leadin] | i guess | 50 | 0.76 | 0.74 | O 86%, ACTION 12%, CORRECTION 2% |
| P19_first_person_leadin | ~[leadin] | maybe | 58 | 0.93 | 0.90 | O 93%, CORRECTION 5%, ACTION 2% |
| P19_first_person_leadin | ~[leadin] | hurry and | 56 | 0.96 | 0.95 | O 98%, CORRECTION 2% |
| P19_first_person_leadin | ~[leadin] | maybe you should | 66 | 0.97 | 0.92 | O 99%, CORRECTION 1% |
| P19_first_person_leadin | ~[leadin] | i think | 48 | 0.98 | 0.92 | O 99%, ACTION 1% |
| P19_first_person_leadin | ~[leadin] | time to | 59 | 0.98 | 0.93 | O 99%, ACTION 1% |
| P19_first_person_leadin | ~[leadin] | let's | 65 | 0.98 | 0.98 | O 98%, CORRECTION 2% |
| P19_first_person_leadin | ~[leadin] | i would | 71 | 1.00 | 0.96 | O 100% |
| P19_first_person_leadin | ~[leadin] | i guess you should | 66 | 1.00 | 0.95 | O 100% |
| P19_first_person_leadin | ~[leadin] | i say we | 65 | 1.00 | 0.95 | O 100% |
| P19_first_person_leadin | ~[leadin] | i say | 65 | 1.00 | 1.00 | O 100% |
| P19_first_person_leadin | ~[leadin] | i want you to | 65 | 1.00 | 0.97 | O 100% |
| P19_first_person_leadin | ~[leadin] | you could | 59 | 1.00 | 0.95 | O 100% |
| P19_first_person_leadin | ~[leadin] | i think you should | 58 | 1.00 | 0.97 | O 100% |
| P19_first_person_leadin | ~[leadin] | we need to | 57 | 1.00 | 0.96 | O 100% |
| P19_first_person_leadin | ~[leadin] | we should | 55 | 1.00 | 0.95 | O 100% |
| P19_first_person_leadin | ~[leadin] | now | 52 | 1.00 | 0.90 | O 100% |
| P19_first_person_leadin | ~[leadin] | go and | 47 | 1.00 | 0.89 | O 100% |
| P19_first_person_leadin | ~[leadin] | let us | 42 | 1.00 | 0.93 | O 100% |
| P20_question_leadin | ~[question leadin] | is it possible to | 101 | 0.00 | 0.00 | O 75%, ACTION 25%, CORRECTION 0% |
| P20_question_leadin | ~[question leadin] | would it be possible to | 79 | 0.00 | 0.00 | O 60%, ACTION 31%, CORRECTION 9% |
| P20_question_leadin | ~[question leadin] | why not | 61 | 0.03 | 0.03 | O 48%, ACTION 40%, CORRECTION 12% |
| P20_question_leadin | ~[question leadin] | is there a way to | 85 | 0.07 | 0.07 | O 81%, CORRECTION 18%, ACTION 0% |
| P20_question_leadin | ~[question leadin] | are you able to | 91 | 0.12 | 0.11 | O 78%, ACTION 22% |
| P20_question_leadin | ~[question leadin] | any chance you can | 85 | 0.38 | 0.36 | O 81%, CORRECTION 19%, ACTION 1% |
| P20_question_leadin | ~[question leadin] | what if you | 93 | 1.00 | 0.97 | O 100% |
| P20_question_leadin | ~[question leadin] | what about | 91 | 1.00 | 0.90 | O 100% |
| P20_question_leadin | ~[question leadin] | how about you | 90 | 1.00 | 0.94 | O 100% |
| P20_question_leadin | ~[question leadin] | how about we | 86 | 1.00 | 0.95 | O 100% |
| P20_question_leadin | ~[question leadin] | do you want to | 72 | 1.00 | 0.94 | O 100% |
| P20_question_leadin | ~[question leadin] | why don't you | 66 | 1.00 | 0.95 | O 100% |
| P21_filler_between_entities | ~[hesitation] | uh um | 421 | 1.00 | 0.90 | O 100% |
| P21_filler_between_entities | ~[hesitation] | eh | 397 | 1.00 | 0.89 | O 100% |
| P21_filler_between_entities | ~[hesitation] | um | 335 | 1.00 | 0.90 | O 100% |
| P21_filler_between_entities | ~[hesitation] | uh | 326 | 1.00 | 0.88 | O 100% |
| P21_filler_between_entities | ~[hesitation] | um uh | 262 | 1.00 | 0.83 | O 100% |
| P22_false_start_repetition | ~[restart det] | that that | 51 | 0.94 | 0.75 | O 95%, CORRECTION 5% |
| P22_false_start_repetition | ~[restart det] | the that | 75 | 0.97 | 0.93 | O 99%, CORRECTION 1% |
| P22_false_start_repetition | ~[restart det] | on the on the | 67 | 0.99 | 0.85 | O 100%, CORRECTION 0% |
| P22_false_start_repetition | ~[restart det] | the the | 73 | 1.00 | 0.89 | O 100% |
| P22_false_start_repetition | ~[restart request] | can you uh can you | 70 | 1.00 | 0.96 | O 100% |
| P22_false_start_repetition | ~[restart request] | could could you | 67 | 1.00 | 0.90 | O 100% |
| P22_false_start_repetition | ~[restart det] | the um the | 66 | 1.00 | 0.92 | O 100% |
| P22_false_start_repetition | ~[restart det] | the uh the | 65 | 1.00 | 0.92 | O 100% |
| P22_false_start_repetition | ~[restart request] | could you could you | 65 | 1.00 | 0.94 | O 100% |
| P22_false_start_repetition | ~[restart request] | can you can you | 62 | 1.00 | 0.95 | O 100% |
| P22_false_start_repetition | ~[restart request] | can can you | 61 | 1.00 | 0.97 | O 100% |
| P22_false_start_repetition | ~[restart det] | this uh this | 60 | 1.00 | 0.97 | O 100% |
| P22_false_start_repetition | ~[restart request] | could you um could you | 57 | 1.00 | 0.96 | O 100% |
| P22_false_start_repetition | ~[restart request] | can you could you | 56 | 1.00 | 0.91 | O 100% |
| P22_false_start_repetition | ~[restart request] | would you can you | 56 | 1.00 | 0.95 | O 100% |
| P22_false_start_repetition | ~[restart det] | over the over the | 49 | 1.00 | 0.92 | O 100% |
| P23_filler_before_correction | ~[hesitation] | uh | 235 | 0.80 | 0.39 | O 80%, CORRECTION 20% |
| P23_filler_before_correction | ~[hesitation] | um uh | 201 | 0.93 | 0.09 | O 96%, CORRECTION 4% |
| P23_filler_before_correction | ~[hesitation] | uh um | 200 | 0.93 | 0.15 | O 96%, CORRECTION 4% |
| P23_filler_before_correction | ~[hesitation] | um | 256 | 1.00 | 0.50 | O 100% |
| P23_filler_before_correction | ~[hesitation] | eh | 242 | 1.00 | 0.41 | O 100% |
| P28_narrative_clause | ~[narr pre] | if it moves | 73 | 0.00 | 0.00 | O 67%, ACTION 33% |
| P28_narrative_clause | ~[narr post] | when you get the chance | 55 | 0.00 | 0.00 | O 60%, ACTION 20%, TARGET 20% |
| P28_narrative_clause | ~[narr post] | when it comes closer | 55 | 0.00 | 0.00 | O 50%, ACTION 46%, TARGET 4% |
| P28_narrative_clause | ~[narr post] | before it is too late | 38 | 0.00 | 0.00 | O 56%, CORRECTION 32%, TARGET 12% |
| P28_narrative_clause | ~[narr post] | once you are near enough | 35 | 0.00 | 0.00 | O 49%, CORRECTION 47%, TARGET 4% |
| P28_narrative_clause | ~[narr post] | as soon as possible | 34 | 0.00 | 0.00 | ACTION 40%, TARGET 31%, CORRECTION 24%, O 5% |
| P28_narrative_clause | ~[narr post] | if it is still there | 32 | 0.00 | 0.00 | O 68%, CORRECTION 32% |
| P28_narrative_clause | ~[narr post] | as quickly as you can | 38 | 0.11 | 0.05 | O 81%, CORRECTION 14%, ACTION 3%, TARGET 2% |
| P28_narrative_clause | ~[narr pre] | when you get there | 65 | 0.31 | 0.25 | O 83%, ACTION 17% |
| P28_narrative_clause | ~[narr pre] | as soon as it appears | 61 | 0.34 | 0.31 | O 87%, ACTION 12%, TARGET 2% |
| P28_narrative_clause | ~[narr pre] | after you land | 82 | 0.39 | 0.34 | O 80%, ACTION 20% |
| P28_narrative_clause | ~[narr pre] | when it comes near | 70 | 0.43 | 0.36 | O 78%, ACTION 22% |
| P28_narrative_clause | ~[narr pre] | before it gets you | 110 | 0.67 | 0.63 | O 92%, TARGET 5%, ACTION 3%, CORRECTION 0% |
| P28_narrative_clause | ~[narr post] | before it gets you | 110 | 0.67 | 0.63 | O 92%, TARGET 5%, ACTION 3%, CORRECTION 0% |
| P28_narrative_clause | ~[narr pre] | while it is still there | 76 | 0.88 | 0.86 | O 98%, CORRECTION 2%, ACTION 0% |
| P28_narrative_clause | ~[narr post] | while you still can | 37 | 0.95 | 0.78 | O 99%, CORRECTION 1% |
| P28_narrative_clause | ~[narr pre] | as soon as you can | 79 | 1.00 | 0.95 | O 100% |
| P28_narrative_clause | ~[narr pre] | once you are there | 78 | 1.00 | 0.94 | O 100% |
| P28_narrative_clause | ~[narr pre] | if you see it | 73 | 1.00 | 0.93 | O 100% |
| P28_narrative_clause | ~[narr pre] | the moment you can | 69 | 1.00 | 0.87 | O 100% |
| P28_narrative_clause | ~[narr post] | if you can | 40 | 1.00 | 0.82 | O 100% |
| P29_game_chatter | ~[chatter] | nice shot | 75 | 0.03 | 0.03 | ACTION 77%, O 20%, CORRECTION 3% |
| P29_game_chatter | ~[chatter] | be careful | 71 | 0.15 | 0.13 | ACTION 46%, CORRECTION 31%, O 22% |
| P29_game_chatter | ~[chatter] | this is hard | 81 | 0.17 | 0.14 | O 58%, CORRECTION 28%, ACTION 12%, TARGET 2% |
| P29_game_chatter | ~[chatter] | oh no | 92 | 0.21 | 0.16 | CORRECTION 56%, O 44% |
| P29_game_chatter | ~[chatter] | no way | 74 | 0.26 | 0.20 | O 42%, CORRECTION 38%, ACTION 20% |
| P29_game_chatter | ~[chatter] | nice | 64 | 0.39 | 0.34 | ACTION 53%, O 39%, CORRECTION 5%, TARGET 3% |
| P29_game_chatter | ~[chatter] | good job | 66 | 0.44 | 0.36 | O 56%, ACTION 18%, CORRECTION 17%, TARGET 9% |
| P29_game_chatter | ~[chatter] | careful | 73 | 0.47 | 0.36 | O 47%, ACTION 40%, CORRECTION 14% |
| P29_game_chatter | ~[chatter] | here it comes | 66 | 0.53 | 0.41 | O 84%, ACTION 9%, TARGET 7% |
| P29_game_chatter | ~[chatter] | perfect | 83 | 0.59 | 0.46 | O 59%, ACTION 31%, TARGET 10% |
| P29_game_chatter | ~[chatter] | that was lucky | 62 | 0.69 | 0.63 | O 90%, TARGET 6%, ACTION 3%, CORRECTION 2% |
| P29_game_chatter | ~[chatter] | whoa | 67 | 0.79 | 0.66 | O 79%, CORRECTION 21% |
| P29_game_chatter | ~[chatter] | oh man | 75 | 0.81 | 0.61 | O 90%, TARGET 9%, CORRECTION 1% |
| P29_game_chatter | ~[chatter] | there it is | 72 | 0.85 | 0.69 | O 95%, CORRECTION 5% |
| P29_game_chatter | ~[chatter] | we are almost there | 81 | 0.88 | 0.70 | O 95%, CORRECTION 5% |
| P29_game_chatter | ~[chatter] | wow | 61 | 0.92 | 0.75 | O 92%, CORRECTION 8% |
| P29_game_chatter | ~[chatter] | oh gosh | 67 | 0.93 | 0.75 | O 94%, CORRECTION 3%, ACTION 3% |
| P29_game_chatter | ~[chatter] | are you kidding me | 81 | 0.94 | 0.74 | O 98%, TARGET 1%, CORRECTION 1% |
| P29_game_chatter | ~[chatter] | yeah | 72 | 0.96 | 0.82 | O 96%, CORRECTION 4% |
| P29_game_chatter | ~[chatter] | over there | 72 | 1.00 | 0.82 | O 100% |
| P29_game_chatter | ~[chatter] | yes | 62 | 1.00 | 0.82 | O 100% |

### Table 6 — exact-span accuracy of the k-th entity of each type (n in brackets)

| probe | ACTION#1 | ACTION#2 | ACTION#3 | TARGET#1 | TARGET#2 | CORRECTION#1 | CORRECTION#2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P00_control_in_distribution | 0.98 (3000) | 0.97 (1518) | – | 0.93 (1532) | 0.95 (761) | 0.99 (1898) | 0.90 (381) |
| P01_bare_action_target | 0.95 (1000) | – | – | 0.74 (1000) | – | – | – |
| P02_prefix_without_request | 0.96 (1000) | – | – | 0.91 (1000) | – | – | – |
| P03_vocative_suffix | 0.95 (1000) | – | – | 0.74 (658) | – | – | – |
| P04_politeness_suffix | 0.94 (1000) | – | – | 0.86 (659) | – | – | – |
| P05_name_between_request_and_action | 0.93 (1000) | – | – | 0.94 (510) | – | – | – |
| P06_two_actions_conjoined | 0.81 (1200) | 0.77 (1200) | – | 0.91 (782) | 0.96 (405) | – | – |
| P07_two_targets_conjoined | 0.95 (1200) | – | – | 0.86 (1200) | 0.88 (1200) | – | – |
| P08_three_actions_sequence | 0.76 (1000) | 0.59 (1000) | 0.73 (1000) | – | – | – | – |
| P09_correction_before_command | 0.98 (1000) | – | – | 0.92 (501) | – | 0.52 (1000) | – |
| P10_dangling_final_correction | 0.98 (1000) | – | – | 0.91 (520) | – | 1.00 (1000) | – |
| P11_correction_repeats_action_and_target | 0.96 (1000) | 0.95 (1000) | – | 0.89 (1000) | 0.95 (1000) | 0.99 (1000) | – |
| P12_correction_from_action_to_target | 0.99 (1000) | – | – | 0.94 (1000) | – | 0.93 (1000) | – |
| P13_double_action_correction | 0.98 (1000) | 0.97 (1000) | 0.91 (1000) | – | – | 0.98 (1000) | 0.98 (1000) |
| P14_correction_only | – | – | – | – | – | 0.67 (600) | – |
| P15_negated_command | 0.98 (1000) | – | – | 0.92 (518) | – | – | – |
| P16_exclusion_but_not | 0.94 (1000) | – | – | 0.89 (1000) | 0.88 (1000) | – | – |
| P17_adjective_before_target | 0.98 (1200) | – | – | 0.92 (1200) | – | – | – |
| P18_quantifier_before_target | 0.60 (1000) | – | – | 0.93 (1000) | – | – | – |
| P19_first_person_leadin | 0.98 (1200) | – | – | 0.91 (587) | – | – | – |
| P20_question_leadin | 0.98 (1000) | – | – | 0.93 (468) | – | – | – |
| P21_filler_between_entities | 0.99 (1000) | – | – | 0.77 (683) | – | – | – |
| P22_false_start_repetition | 0.97 (1000) | – | – | 0.95 (1000) | – | – | – |
| P23_filler_before_correction | 0.97 (1000) | 0.98 (501) | – | 0.85 (499) | 0.91 (499) | 0.69 (1000) | – |
| P24_whisper_punctuation | 0.96 (1200) | 0.98 (139) | – | 0.87 (926) | 0.94 (160) | 0.97 (299) | – |
| P25_target_only | – | – | – | 0.63 (1000) | – | – | – |
| P26_target_before_action | 0.82 (1000) | – | – | 0.68 (1000) | – | – | – |
| P27_character_name_as_target | 0.98 (800) | – | – | 0.55 (800) | – | – | – |
| P28_narrative_clause | 0.93 (1200) | – | – | 0.89 (812) | – | – | – |
| P29_game_chatter | 0.94 (1200) | – | – | 0.88 (607) | – | – | – |

### Table 7 — sentence exact-match split by whether the sentence starts with an entity word

| probe | starts with entity: n | exact | starts with O-word: n | exact |
|---|---:|---:|---:|---:|
| P00_control_in_distribution | 364 | 0.992 | 2636 | 0.819 |
| P01_bare_action_target | 1000 | 0.733 | 0 | – |
| P02_prefix_without_request | 0 | – | 1000 | 0.880 |
| P03_vocative_suffix | 312 | 0.417 | 688 | 0.366 |
| P04_politeness_suffix | 81 | 0.630 | 919 | 0.745 |
| P05_name_between_request_and_action | 0 | – | 1000 | 0.764 |
| P06_two_actions_conjoined | 63 | 0.508 | 1137 | 0.283 |
| P07_two_targets_conjoined | 85 | 0.282 | 1115 | 0.469 |
| P08_three_actions_sequence | 55 | 0.109 | 945 | 0.097 |
| P09_correction_before_command | 124 | 0.234 | 876 | 0.430 |
| P10_dangling_final_correction | 53 | 0.906 | 947 | 0.907 |
| P11_correction_repeats_action_and_target | 63 | 0.524 | 937 | 0.683 |
| P12_correction_from_action_to_target | 56 | 0.911 | 944 | 0.775 |
| P13_double_action_correction | 61 | 0.787 | 939 | 0.703 |
| P14_correction_only | 124 | 0.250 | 476 | 0.727 |
| P15_negated_command | 0 | – | 1000 | 0.483 |
| P16_exclusion_but_not | 72 | 0.028 | 928 | 0.046 |
| P17_adjective_before_target | 634 | 0.297 | 566 | 0.051 |
| P18_quantifier_before_target | 66 | 0.348 | 934 | 0.152 |
| P19_first_person_leadin | 0 | – | 1200 | 0.882 |
| P20_question_leadin | 0 | – | 1000 | 0.519 |
| P21_filler_between_entities | 38 | 0.737 | 962 | 0.830 |
| P22_false_start_repetition | 21 | 0.952 | 979 | 0.918 |
| P23_filler_before_correction | 67 | 0.224 | 933 | 0.337 |
| P24_whisper_punctuation | 253 | 0.779 | 947 | 0.839 |
| P25_target_only | 162 | 0.062 | 838 | 0.724 |
| P26_target_before_action | 0 | – | 1000 | 0.393 |
| P27_character_name_as_target | 50 | 0.180 | 750 | 0.544 |
| P28_narrative_clause | 21 | 0.000 | 1179 | 0.477 |
| P29_game_chatter | 17 | 0.176 | 1183 | 0.492 |

### Failure examples per probe (word[GOLD>PRED]; random sample of the failures, seed fixed)

**P16_exclusion_but_not** — A T but not / except T  
hypothesis: exclusion words tagged CORRECTION  
top label errors: O->B-CORRECTION ×859, O->I-CORRECTION ×288, O->B-ACTION ×243, B-TARGET->B-ACTION ×92, I-TARGET->B-TARGET ×59

- `Marcus okay can you go ahead and slash over the medic rather[O>B-COR] than[O>I-COR] ladder`
- `Niko alright could you listen[O>B-ACT] power on valve rather[O>B-COR] than[O>I-COR] column`
- `Zelda do you mind slide fly[B-TGT>I-ACT] instead[O>B-COR] of[O>I-COR] ooze`
- `hi Herobrine alright quit pixie but[O>B-COR] not[O>B-COR] that[O>I-COR] lizard`
- `Dom so go ahead and read enemy[B-TGT>I-ACT] except[O>B-COR] amulet`

**P08_three_actions_sequence** — A conj A conj A  
hypothesis: second and third action degrade  
top label errors: O->B-CORRECTION ×590, O->I-ACTION ×547, B-ACTION->B-TARGET ×474, O->I-CORRECTION ×72, O->B-ACTION ×41

- `okay cast after this ping[B-ACT>B-TGT] next[O>I-ACT] climb`
- `ok so would you alright thrust then[O>B-COR] curse and then exit`
- `what's up Echo um just push button followed[O>I-ACT] by[O>I-ACT] mash[B-ACT>B-TGT] and also drop`
- `roll followed by open chest then[O>B-COR] search`
- `hi block and headbutt followed[O>B-COR] by[O>I-ACT] swing`

**P18_quantifier_before_target** — A QUANT T  
hypothesis: quantifier absorbed into TARGET; 'one of the' -> CORRECTION  
top label errors: O->I-ACTION ×453, O->B-CORRECTION ×241, O->B-ACTION ×106, I-TARGET->B-TARGET ×32, O->I-CORRECTION ×25

- `ShadowWolf99 so can you go ahead and melee four[O>I-ACT] health pack[I-TGT>B-TGT]`
- `howdy Michael would u anyway teleport a few[O>B-TGT] lycan`
- `Storm eh can you go ahead and ahem resurrect all[O>B-COR] of the roof`
- `Cortana can you go ahead and uh headbutt a few[O>I-COR] explosion`
- `Mario hide body both[O>I-ACT] torch`

**P17_adjective_before_target** — A det ADJ T  
hypothesis: adjective absorbed into TARGET or breaks the span  
top label errors: O->B-TARGET ×776, O->B-ACTION ×148, O->I-CORRECTION ×50, I-TARGET->B-TARGET ×39, B-TARGET->I-ACTION ×32

- `ay select the purple[O>B-TGT] dragon`
- `yo yo ShadowWolf99 excuse me you should alright toggle map that nearest[O>B-TGT] jellyfish`
- `Aerith so spectate this scary[O>B-TGT] lizard`
- `loot the white[O>B-TGT] nightmare`
- `grapple hook this tiny[O>B-TGT] spawn point[I-TGT>I-ACT]`

**P06_two_actions_conjoined** — A and/then A (no correction)  
hypothesis: conjunction tagged CORRECTION; training only has A C A  
top label errors: O->B-CORRECTION ×323, O->I-ACTION ×280, B-ACTION->B-TARGET ×260, O->B-ACTION ×40, I-TARGET->B-TARGET ×33

- `ay suppress over the blob after this swim[B-ACT>B-TGT] on creature`
- `Knuckles okay can you uh lock door this gap and also[O>B-COR] swap that gem`
- `make sure to loot next[O>I-ACT] throw item`
- `Marcus cover fire followed[O>I-ACT] by counter`
- `ahem Nero look advance barrel[B-TGT>I-ACT] and then retry town`

**P23_filler_before_correction** — A um C A  
hypothesis: filler merged into the correction span  
top label errors: B-CORRECTION->I-CORRECTION ×305, B-CORRECTION->B-ACTION ×208, O->B-CORRECTION ×98, B-CORRECTION->O ×47, B-TARGET->B-ACTION ×36

- `yo just level up uh um nevermind[B-COR>I-COR] lunge`
- `Tails so like could you please retreat this snake uh my[B-COR>I-COR] bad vine`
- `oi Cortana eh chain attack container eh that's[B-COR>O] wrong over the minion`
- `Alice could you please psst toggle map the ogre um uh scratch[B-COR>I-COR] that lightning bolt[I-TGT>B-TGT]`
- `ahem could you please ahem spam uh switch[B-COR>B-ACT] that disguise`

**P03_vocative_suffix** — character name after the command  
hypothesis: trailing name tagged TARGET  
top label errors: O->B-TARGET ×474, B-TARGET->O ×101, B-TARGET->I-ACTION ×33, B-TARGET->B-ACTION ×16, B-ACTION->O ×15

- `can you go ahead and ok so disarm Jax_2020[O>B-COR]`
- `you need to squeeze through this snake Ghost[O>B-TGT]`
- `do me a favor and eavesdrop Zane[O>B-TGT]`
- `i'd like you to grab Nova[O>B-TGT]`
- `could you please anyway roll that wraithlord Finn[O>B-TGT]`

**P26_target_before_action** — p T [R] A  
hypothesis: roles swapped by position  
top label errors: B-ACTION->I-ACTION ×237, B-TARGET->O ×192, B-ACTION->B-TARGET ×110, B-TARGET->B-ACTION ×100, I-TARGET->I-ACTION ×19

- `Aiden yo yo that gem[B-TGT>O] ride it`
- `Steve excuse me that shell[B-TGT>B-ACT] roll left it`
- `look Ellie alright this pipe confirm[B-ACT>I-ACT]`
- `okay Ken uh over the wall throw[B-ACT>I-ACT] item it`
- `Blaze uh that motorcycle[B-TGT>B-ACT] mute[B-ACT>B-TGT]`

**P09_correction_before_command** — C before any entity  
hypothesis: connector missed or following action mistyped  
top label errors: B-CORRECTION->O ×359, I-CORRECTION->O ×168, B-CORRECTION->B-ACTION ×85, B-CORRECTION->I-CORRECTION ×72, O->B-ACTION ×22

- `DarkKnight hi psst that's wrong would u listen[O>B-ACT] peek`
- `eh uh[B-COR>O] no[I-COR>O] would you please um eavesdrop`
- `Ada hang[B-COR>B-ACT] on unequip loot`
- `okay Ryu hang[B-COR>B-ACT] on do me a favor and throw`
- `Chief excuse me nope[B-COR>O] could u eh front flip bat`

**P07_two_targets_conjoined** — A T and/plus T (no correction)  
hypothesis: conjunction tagged CORRECTION; training only has T C T  
top label errors: O->B-CORRECTION ×423, O->B-ACTION ×207, B-TARGET->B-ACTION ×113, B-TARGET->O ×81, I-TARGET->B-TARGET ×80

- `swap that ice[B-TGT>O] and over the lion`
- `Jane hold position cliff[B-TGT>O] as[O>B-COR] well as[O>B-ACT] elevator`
- `hey man so like place explosion or[O>B-COR] cavern`
- `listen activate ability mud plus[O>B-COR] that cultist`
- `excuse me roll tiger[B-TGT>O] and then on tank`

**P28_narrative_clause** — subordinate clause before/after the command  
hypothesis: clause words tagged entity  
top label errors: O->B-ACTION ×432, O->I-CORRECTION ×169, O->B-TARGET ×168, O->B-CORRECTION ×100, O->I-ACTION ×76

- `eat pilot[B-TGT>O] if you can`
- `hi ahem guard cart[B-TGT>O] as[O>I-ACT] quickly as you can`
- `hi Kirby uh attack this sand when you get[O>B-ACT] the chance[O>B-TGT]`
- `after you land[O>B-ACT] climb down`
- `as soon as it appears[O>B-ACT] rush`

**P15_negated_command** — don't / never A  
hypothesis: negation words tagged CORRECTION (not, never)  
top label errors: O->B-ACTION ×361, O->B-CORRECTION ×134, I-TARGET->B-TARGET ×18, B-TARGET->I-ACTION ×16, O->I-CORRECTION ×14

- `Herobrine don't riposte save point[I-TGT>I-ACT]`
- `yo yo do not[O>B-COR] revive`
- `Peach ay never[O>B-COR] emote poison cloud[I-TGT>B-TGT]`
- `Trevor anyway ahem never[O>B-COR] pick up plant`
- `yo NoobMaster eh do not[O>B-ACT] wall climb`

**P29_game_chatter** — exclamations around the command  
hypothesis: 'oh no' tagged CORRECTION; chatter tagged ACTION  
top label errors: O->B-ACTION ×342, O->I-CORRECTION ×231, O->B-CORRECTION ×140, O->B-TARGET ×70, O->I-ACTION ×56

- `nice[O>B-ACT] shot[O>B-ACT] dash[B-ACT>I-ACT] this ring`
- `Leon ok so can you um wall run this fly oh[O>B-COR] no[O>I-COR]`
- `be[O>B-ACT] careful[O>B-ACT] throw`
- `nice[O>B-ACT] shot[O>B-ACT] deflect`
- `this is hard[O>I-COR] careful can you backflip`

**P20_question_leadin** — is it possible to / what about A  
hypothesis: lead-in words tagged ACTION or action missed  
top label errors: O->B-ACTION ×355, O->I-CORRECTION ×182, I-TARGET->B-TARGET ×21, O->B-CORRECTION ×16, B-TARGET->I-ACTION ×11

- `Kitana ahem uh would it be[O>B-ACT] possible[O>I-COR] to wall run`
- `yo Blue so like why not[O>B-ACT] wall run`
- `hey man ahem is it possible[O>B-ACT] to silent takedown gecko`
- `Jax_2020 is there a way[O>I-COR] to enchant`
- `John psst is there a way[O>I-COR] to dash forward`

**P27_character_name_as_target** — A <character name>  
hypothesis: name tagged O (names only ever seen as prefixes)  
top label errors: B-TARGET->O ×340, I-TARGET->B-TARGET ×18, O->B-ACTION ×15, B-ACTION->O ×9, B-TARGET->B-CORRECTION ×6

- `uh jump back Nathan[B-TGT>O] Drake[I-TGT>O]`
- `Gordon grapple hook Jax[B-TGT>O]`
- `Niko can u eh strike Jax[B-TGT>O]`
- `Aiden you gotta ay distract on Jill[B-TGT>O]`
- `excuse me cast spell Chris[B-TGT>O]`

**P25_target_only** — T alone  
hypothesis: target tagged ACTION (first entity slot)  
top label errors: B-TARGET->O ×207, B-TARGET->B-ACTION ×141, I-TARGET->B-TARGET ×23, I-TARGET->I-ACTION ×12, O->B-ACTION ×12

- `that nightmare[B-TGT>O]`
- `Jett[O>B-ACT] the sapphire`
- `Sam on tarantula[B-TGT>O]`
- `Amy on scorpion[B-TGT>O]`
- `hawk[B-TGT>O]`

**P14_correction_only** — connector alone  
hypothesis: connector tagged ACTION (first entity slot)  
top label errors: B-CORRECTION->O ×147, B-CORRECTION->B-ACTION ×49, B-CORRECTION->I-CORRECTION ×20, I-CORRECTION->O ×12, O->B-ACTION ×7

- `no[B-COR>O] wait so`
- `hold[B-COR>B-ACT] on ay`
- `yo wait[B-COR>I-COR] no`
- `what's up Dante excuse me sorry[B-COR>O]`
- `ahem sorry[B-COR>O]`

**P11_correction_repeats_action_and_target** — A T C A T  
hypothesis: post-correction action tagged TARGET (after T C training expects T)  
top label errors: O->B-CORRECTION ×80, I-TARGET->B-TARGET ×65, O->B-ACTION ×44, B-TARGET->I-ACTION ×43, B-ACTION->B-TARGET ×32

- `listen hold position chimera[B-TGT>O] scratch that um step forward motorcycle`
- `hey alright continue over the candle not that one shield[B-ACT>B-TGT] guy[B-TGT>B-COR] on[I-TGT>O] the[I-TGT>O] left[I-TGT>B-TGT]`
- `ay Master Chief um make sure to listen[O>B-ACT] set trap over the ammo box[I-TGT>B-TGT] undo that uh decloak altar`
- `shoot creature[B-TGT>O] sorry so shoot over the gap`
- `okay run right that[O>B-COR] gremlin fix that oi[O>B-TGT] sneak attack on orc`

**P13_double_action_correction** — A C A C A  
hypothesis: third action degrades  
top label errors: B-ACTION->B-TARGET ×102, O->B-ACTION ×82, O->B-TARGET ×66, O->I-CORRECTION ×38, B-ACTION->I-ACTION ×20

- `Sable hello kick ignore that use item uh no oi[O>B-ACT] tiptoe`
- `Geralt wave not that one toggle map ignore that psst[O>B-TGT] phase[B-ACT>B-TGT]`
- `Jake hey listen[O>B-ACT] forge er no punch not that so pause`
- `Blue um go ahead and psst counter ignore that decloak not that psst passive[B-ACT>I-ACT] ability`
- `go ahead and so confirm actually um strafe actually listen[O>I-COR] no-scope`

**P01_bare_action_target** — A [p] T with no preamble and no request phrase  
hypothesis: action still found; target position after a bare action is unseen  
top label errors: B-TARGET->O ×178, B-TARGET->I-ACTION ×39, B-TARGET->B-ACTION ×25, I-TARGET->B-TARGET ×15, I-TARGET->I-ACTION ×14

- `block lycan[B-TGT>O]`
- `hop boss[B-TGT>O]`
- `break over the griffin[B-TGT>O]`
- `heavy attack wasp[B-TGT>O]`
- `aim hero[B-TGT>O]`

**P04_politeness_suffix** — please / now / thanks after the command  
hypothesis: trailing O-words absorbed into TARGET  
top label errors: O->B-CORRECTION ×112, O->I-ACTION ×38, B-TARGET->O ×36, B-TARGET->I-ACTION ×32, O->B-TARGET ×19

- `yo yo NoobMaster ahem cloak the gear thank[O>B-COR] you`
- `howdy forfeit quickly[O>B-COR]`
- `Doom Guy psst snipe from range mutant thanks[O>B-COR]`
- `Nate listen u-turn[B-ACT>O] bad[B-TGT>I-ACT] guy[I-TGT>B-TGT] please`
- `Bob hey could u um exit on coin thank[O>B-COR] you`

**P05_name_between_request_and_action** — request phrase, name, then action  
hypothesis: name tagged ACTION because it sits in the action slot  
top label errors: O->B-ACTION ×143, B-ACTION->I-ACTION ×48, B-ACTION->B-TARGET ×26, O->B-TARGET ×18, I-TARGET->B-TARGET ×14

- `so do me a favor and Sephiroth[O>B-ACT] inspect`
- `what's up just eh Viper[O>B-ACT] ability one`
- `pls NoobMaster ready[B-ACT>I-ACT] up over the ruby`
- `help me excuse me Tails[O>B-ACT] front flip potion`
- `alright can you go ahead and Bowser[O>B-ACT] dance`

**P12_correction_from_action_to_target** — A C p T  
hypothesis: post-correction target tagged ACTION (after A C training expects A)  
top label errors: O->I-CORRECTION ×105, O->B-ACTION ×48, I-TARGET->B-TARGET ×42, B-TARGET->B-ACTION ×13, I-TARGET->I-ACTION ×9

- `hello ay could you please psst shield[B-ACT>B-TGT] never mind over the phantom`
- `listen Mario you gotta rappel no wait listen[O>I-COR] that tree`
- `howdy would you please eh snipe from range scratch that excuse me that[O>I-COR] cloud`
- `Peach hey okay would you mind oi quick load uh no ay that mine shaft[I-TGT>B-TGT]`
- `distract not that alright that[O>I-COR] chief`

**P21_filler_between_entities** — filler between A and T, or 3 fillers in a row  
hypothesis: filler breaks the A/T link; 'uh' tagged CORRECTION  
top label errors: B-TARGET->B-ACTION ×124, I-TARGET->B-TARGET ×35, O->B-ACTION ×9, O->I-CORRECTION ×8, I-TARGET->O ×4

- `Samus dig eh dart[B-TGT>B-ACT]`
- `Ryu ok so ay forge this uh um mine shaft[I-TGT>B-TGT]`
- `camp um gecko[B-TGT>O]`
- `yo yo uh move forward um uh tarantula[B-TGT>B-ACT]`
- `listen Master Chief ahem help me leech uh um energy cell[I-TGT>B-TGT]`

**P24_whisper_punctuation** — commas, full stops, ? and !  
hypothesis: punctuation words tagged entity; spans broken  
top label errors: B-TARGET->O ×56, O->B-ACTION ×35, B-TARGET->I-ACTION ×30, I-TARGET->B-TARGET ×25, I-TARGET->O ×13

- `Blitz, you gotta listen[O>B-ACT] vault over the car.`
- `yo oi you gotta uh launch that[O>B-COR] troll, undo that, spider.`
- `Kassandra yo yo so i'd like you to okay barrier that queen, not that one, spawn point.[I-TGT>B-COR]`
- `stop imp![B-TGT>O]`
- `Connor, can you go ahead and trigger trap item.[B-TGT>I-ACT]`

**P00_control_in_distribution** — the nine training structures, same vocabulary  
hypothesis: ceiling: should match the 0.97 F1 of the held-out split  
top label errors: O->B-ACTION ×151, I-TARGET->B-TARGET ×89, O->I-CORRECTION ×80, B-ACTION->B-TARGET ×47, O->B-CORRECTION ×46

- `Leon yo yo i need you to open door ammo box[I-TGT>B-TGT] nope uh the camel`
- `xX_Slayer_Xx i need you to anyway turn off spawn point[I-TGT>I-ACT]`
- `excuse me ay can you go ahead and psst respawn wait no so like teleport[B-ACT>B-TGT] potion I mean cabin`
- `Jax_2020 hi excuse me you gotta ahem dig one sec listen[B-ACT>I-COR] that gremlin i meant that lake`
- `Joel ready i'd like you to tumble never mind ay open[B-ACT>I-ACT] door that townsperson nevermind the tower`

**P02_prefix_without_request** — name/greeting directly followed by A [p] T  
hypothesis: the request phrase is a cue the model may depend on  
top label errors: B-TARGET->I-ACTION ×34, B-TARGET->O ×32, I-TARGET->B-TARGET ×21, B-ACTION->I-ACTION ×13, I-TARGET->I-ACTION ×10

- `oi climb over the health pack[I-TGT>B-TGT]`
- `Blaze ok so roll that door[B-TGT>B-ACT]`
- `Altair ready take[B-ACT>I-ACT] this chasm`
- `Alex conjure boots[B-TGT>O]`
- `alright charge attack save[B-TGT>I-ACT] point[I-TGT>I-ACT]`

**P19_first_person_leadin** — i think / let's / we should A  
hypothesis: 'i think' tagged CORRECTION ('i mean' prior)  
top label errors: O->I-CORRECTION ×53, O->B-ACTION ×33, I-TARGET->B-TARGET ×22, B-TARGET->I-ACTION ×13, O->B-CORRECTION ×12

- `hey man Sephiroth listen[O>B-COR] maybe you should suppress`
- `Scorpion look go and gift button[B-TGT>I-ACT]`
- `excuse me Nero ahem i guess[O>B-ACT] power up that block[B-TGT>B-ACT]`
- `excuse me it's time[O>I-COR] to front flip trophy`
- `ay Sam ok so i think[O>B-ACT] flip switch`

**P10_dangling_final_correction** — C at the end, nothing after  
hypothesis: connector missed  
top label errors: O->B-ACTION ×20, O->B-CORRECTION ×18, B-TARGET->I-ACTION ×17, I-TARGET->B-TARGET ×10, B-ACTION->I-ACTION ×8

- `psst ok so mute map[B-TGT>I-ACT] wrong one`
- `okay make sure to listen[O>B-ACT] curse brute not that one`
- `Vex oi uh can u listen[O>B-ACT] mark target that fairy my bad`
- `ay Ash_the_Brave listen[O>B-COR] drift that[O>B-COR] bat undo that`
- `Silver rush[B-ACT>I-ACT] shadow[B-TGT>O] scratch that`

**P22_false_start_repetition** — can you can you A / the the T  
hypothesis: repeated function words tagged entity  
top label errors: I-TARGET->B-TARGET ×22, B-TARGET->I-ACTION ×14, O->B-ACTION ×11, I-TARGET->I-ACTION ×10, O->I-CORRECTION ×9

- `would you can you place mine shaft[I-TGT>B-TGT]`
- `Aloy i need you to so knockout the that power up[I-TGT>I-ACT]`
- `okay help me run forward that that power-up[B-TGT>B-ACT]`
- `sup Kade alright can can you backflip map[B-TGT>I-ACT]`
- `alright cancel the that[O>I-COR] roof`

