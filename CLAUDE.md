# CLAUDE.md - notes for working on this project

Things learned while working here. `GUIDE.md` explains how every part of the code works and why (written for learning); update it when a mechanism changes. Facts already visible in the code are not repeated: read `HOWTO.md` (full usage guide, keep it
updated whenever a flag, command or data file is added) and `src/README.md` for those.

`RUNBOOK.md` = the exact commands (age-5 10-layer run, next age-6 command) with the reason for each flag; update it when the plan changes.

## What this is
`stacked_gpt` (name may change, see Open items): a from-scratch C framework to learn how language models work (progressive layer
stacking, CPU/OpenMP). The owner's project: train a tiny model as a **child on a rural American farm**, taught by parents in
`User:` (parent) / `Assistant:` (child) dialogue: farm facts, math, honesty, admitting "I do not know", obedience and asking "why",
grammar, baseball, life-story "memories", growing from age 5 (1st grade) to 6 (2nd) to 7 (3rd). Training uses **no Anthropic tokens**
(local CPU); only my own reading of output costs tokens.

## Build and run rules (mistakes already made once)
- **Always build Release.** `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`. `build/` was once Debug (-O0) and made training ~7x slower
  (6 s/step instead of ~0.9). Check `grep CMAKE_BUILD_TYPE build/CMakeCache.txt` before any long run.
- Programs are written to **`bin/`** (CMake `CMAKE_RUNTIME_OUTPUT_DIRECTORY`), not `build/`. Old copies in `build/` may be stale.
- **Never rebuild into or delete the binary a running training is using.** Build test copies in a separate dir (`/tmp/build_chk`,
  `/tmp/build_teach`). Note: any build dir writes to `bin/` now, so a test build also replaces `bin/stacked_gpt`.
- While a long run is going, run tests with `OMP_NUM_THREADS=1 nice -n 19` so they do not slow it. The machine has 8 cores.
- Long runs: `tools/qrun.sh <name> <command>` keeps the full log in `logs/<name>.log`, prints a short summary. Use
  `run_in_background`, **do not poll**; read the log only on a notification or when the user asks.
- Only stop processes I started. A killed command-line run does **not** save a final checkpoint (SIGINT is only handled in the TUI).
- After code changes run `bin/stacked_gpt_selftest --selftest` (must print SELFTEST PASSED). The repo uses `real = double`.
- Code style: Allman braces, heavy explanatory comments in the file header and above functions (it is a teaching codebase).
  Scripts are Python 3 / bash. Models the user asked for go on `~/Desktop` (e.g. `~/Desktop/child_model.bin`).

## Measured facts
- Speed (8 cores, Release, width 128, seq 256, batch 8): ~0.39 s/step at 2 layers, ~0.93 s/step at 6 layers. 1 pass over a 1.4M-token
  corpus is ~930 steps at batch 8. `--hours H` = timed run (ignores `--steps`, use ONE stage, writes a final checkpoint).
- First real run: `--embd 128 --heads 4 --seq 256 --vocab 1024 --batch 8 --stages 6 --steps 1 --hours 2 --checkpoint 1000`
  on `data/child_train_age5.txt`, saving to `~/Desktop/child_model.bin`; loss fell to ~0.05 (val ~0.06) by step 3000. The corpus is
  templated so low loss does NOT prove understanding: test on unseen phrasings (farm fact, math, grammar, something unknowable,
  "did you take the cookie", an instruction -> does it ask why, a memory question).
- Cosine lr schedule: factor 1.0 -> 0.1 (floor) over the run, 50-step warm-up, restarts at the top every run. Resume a stopped run with
  `--start-frac X/100` using the `sched X%` in the log (TUI: `/set startfrac F`). Checkpoint messages print the value to use.
  Checkpoints save weights + tokenizer only (Adam state is not saved, harmless).
- Log line: `sched %`, `lr`, `loss (conf %, acc %)`, `val (conf %)`, `gnorm`. conf = 100*exp(-loss); acc = top-1 accuracy.
- Gradient clipping: global-norm clip is hardcoded at 1.0 (train.c, also `teach_pair`). Measured on a tiny model: grad norm sits at
  1.0-1.4, so it clips 70-100% of steps = nearly a constant rescale that Adam undoes; it cannot tell a spike from normal. Under Muon it
  hardly matters. NOT yet done: `--clip F` flag (0 = off), clip-rate logging is in, adaptive clipping (clip at 2-3x the recent
  average) and a comparison run (clip 0 / 0.5 / 1 / 3 on the same tiny setup).

## Facts database (src/facts.c) - retrieval instead of memorizing
- Build with `-DUSE_DB=ON` (CMake DB detection had been commented out; restored). Default `build/` has it OFF, so rebuild with it ON before using `--fact`/`/fact`.
- `facts(key,value,keywords)` in the `--db` SQLite file. `talk_turn` (kv_generate.c) prepends `Facts: k=v; ...` (selected by keyword from the question + previous user line) to
  the PROMPT only (not stored in history). OFF unless `/fact on` / `--facts`: models trained before this never saw a Facts line.
- The matching rule (normalize, whole-word keywords, max 6 / 240 bytes, DEFKW table) is duplicated in `tools/gen_fact_dialog.py`; keep them identical,
  verify with `tools/check_fact_match.py` (0 mismatches on 426 questions when written).
- NOT done: no model trained on `data/facts_dialog.txt` yet; the old life_story/farm files still say "My name is Casey" with no Facts line and would conflict
  (plan: give those files a Facts header via gen_life_story.py, or drop identity answers from them); name/age lines in life_story_age5/6 need that rework.
  Untested whether a 6-layer width-128 model learns to copy reliably; test with unseen names.

## Docs, diagrams, examples
- Diagrams: `python3 tools/make_diagrams.py` writes `docs/images/*.svg` (stacking, freeze, LoRA, distill, curriculum, facts, ...), embedded in HOWTO.md and GUIDE.md. It lints its own layout
  (text overflow, overlaps) and prints only problems, so no image needs to be opened to check it; `--png` renders PNG copies via headless Chrome.
- HOWTO.md section 8 (cookbook) was generated from REAL runs (tiny models + the child model); when behaviour or log formats change, re-run the examples rather than editing the text by hand.
- `bin/` is shared by EVERY build dir: any `make` anywhere replaces `bin/stacked_gpt` (a non-DB build once silently replaced the DB build; the facts examples then said "no database support").
  After building anywhere, check `bin/stacked_gpt --db /tmp/x.db --facts-list`. Long runs use a COPY of the binary (`/tmp/stacked_gpt_run10`).
- Token-saving habit: check results with scripts that print only problems/summaries instead of reading images or whole logs.

## Curriculum and self-distillation (data.c tiers, src/distill.c)
- Curriculum: `--curriculum t1,t2,t3` (or TUI `/curriculum`) loads tiers coarse to fine into one stream (`tier_tok[]` token offsets). `get_batch` samples only tiers
  unlocked at the run's progress (`data_set_progress(pos)` from train_steps; tier k opens at ramp*k/K, ramp 0.6), newest tier counts double, validation = tail of the LAST tier
  only (early val loss looks bad). `tools/make_curriculum.py` tiers a file by reply length. Only a tiny-run smoke test so far; no real comparison against shuffled data.
- Distill: `--distill L` / `/distill`: `teacher_new` snapshots via model_to_buf/model_from_buf at the start of train_steps/teach_pair; the student's dlogits row becomes
  (1+L)p - L q - onehot (forward_backward.c, via Acts.tq/lam/lam_row0); /teach distills only rows >= 2. Selftest checks the gradient of CE + L*KL. Tiny-model drift
  (kl) after 100 steps: 0.25 / 0.13 / 0.003 for L = 0.01 / 1 / 20. NOT yet compared with replay/LoRA on the real child model (use tools/retention_test.py).
- `gen_fact_dialog.py` now writes one sample per TURN with the Facts line chosen from the current + previous question, identical to talk_turn (was a per-conversation union).

## LoRA and --freeze-layers (src/lora.c)
- `--freeze-old` was renamed `--freeze-layers` (old name is a silent alias). It only works in a stage that GROWS depth and also freezes wte.
- LoRA = "materialized" design: `M->params` always holds `W = W0 + (alpha/r) B A` for qkvw/apw/fcw/fpw of every layer, so forward, backward, kv_generate and the
  model file are unchanged. `lora_step` (called instead of `adamw_step` when `M->lora` is set, in `train_steps` and `teach_pair`) turns dW into dA, dB, clips, Adam-updates
  A and B only, then re-materializes W. Embedding, LN, biases frozen (train_emb forced 0). Flags `--lora-r/--lora-alpha/--lora-load/--lora-save`, TUI `/lora ...`.
  `--save` / `/save` write the merged model; `.lora` file = A and B plus a hash of W0. `model_resize` merges first. Selftest checks dA/dB by finite differences.
- Tested only on a tiny throwaway model so far (runs, adapter 32 KB vs 281 KB base). NOT yet compared on the real child model: freeze vs LoRA vs replay-only
  (use `tools/retention_test.py` before/after each stage). LoRA is for adding to a trained model, not for training from scratch.

## /teach and /replay (TUI only, no command-line flag)
- `/teach <answer>` corrects the last reply; `/teach <question> | <answer>` adds a pair. Up to 120 small steps at 0.3 x `lr`, half of
  each batch is the lesson, the rest rehearsal (original text if `/replay <file>` was used, plus an earlier lesson); stops when the loss
  on the taught answer is < 0.1. Nothing persists until `/save`. `/replay` also turns on answer-only loss.
- Tested only on a tiny throwaway model: 2 of 3 lessons recalled, the middle one partly overwritten. Real model not yet tested.
- Command-line equivalent: `--tui --script FILE`, or put the facts in a training file and continue with `--load`.
- `/complete` (alias `/chat`, `--complete` / `--chat`) = raw text continuation; `/talk` = conversation.

## Data design rules
- Format: one line per turn, blank line between conversations, answers on ONE line. Child lines are the only ones learned (`--answer-only`).
- Generators (seeded, in `tools/`): `gen_child_dialog.py` (farm/math/morals/obedience/why/1st-grade grammar), `gen_life_story.py AGE`
  (5/6/7, fixed facts: Casey, Mama, Daddy, brother Sam (age = AGE+4), Nana, dog Rusty, cat Whiskers, horse Biscuit, cow Daisy, calf
  Buttercup, pig Wilbur, Cedar Falls Iowa; teachers Mrs. Miller / Mr. Davis / Mrs. Lopez), `gen_baseball_dialog.py` (T-ball, Cedar Falls
  Hawks), `gen_school_dialog.py GRADE` (2 or 3, with `+ - × ÷ * / =`, missing numbers, fact families).
- **Keep facts identical across runs** (a small model only remembers what is repeated consistently). **Never mix files that disagree**:
  `life_story_age5` says "I am five", age6 says "I am six". The school files deliberately say nothing about age/grade/teacher so they can be
  replayed later. Mixes are `data/child_train_age5|stage2|age6|age7.txt` (age7 = life story 7 + grade 3 + grade 2 + baseball + farm;
  age6 = life story 6 + grade 2 + baseball + farm). Replay old topics when continuing, or the model forgets them.
- Verify generated arithmetic with a script, but beware checker false alarms: chains like `7 + 7 + 7 = 21` and `a plus b plus c is d`
  are misread by a naive regex (exclude chains).
- Age mapping the owner chose: age 5 = 1st grade, 6 = 2nd, 7 = 3rd. A 3rd grader should know + - × ÷ and the symbols (added).

## Plan / open items
1. First run (6 layers, shuffled data) is DONE: `~/Desktop/child_model.bin` (backup copy `/tmp/child_model_age5_backup.bin` may be gone after a reboot). Retention test 13/15 on training
   sentences, only 2/8 on unseen phrasings (see above).
   Experiments started 2026-12-21 evening (both local CPU, logs in `logs/`):
   a. `child_10L_curriculum`: FRESH 10-layer model, `--curriculum data/age5_tier1..3.txt`, 2 h timed, saves `~/Desktop/child_model_10L.bin`. NOT a clean comparison with the 6-layer
      shuffled run (layers differ AND data order differs); to isolate the curriculum, train a 10-layer run on the shuffled `child_train_age5.txt` for the same 2 h.
   b. `child_age6_curr_distill` (queued to start when (a) ends): continues `child_model.bin` on `data/age6_tier1..3.txt` with `--distill 0.5 --lr 1e-3 --hours 1`, saves
      `~/Desktop/child_model_age6_distill.bin`. Compare with `tools/retention_test.py ~/Desktop/child_model.bin ~/Desktop/child_model_age6_distill.bin`. Expect the age questions
      ("I am five"/"six") to be resisted by the distillation spring: that is a case for the facts table, not a bug.
   Then: plain age-6 continuation and a `--lora-r 8` continuation for the comparison, then age 7.
2. Rename the program? Proposed `sgpt` (matches `sgpt.h`) or `growgpt`; user has not chosen. Touches CMake targets, scripts, docs, banner.
3. Possible: `--clip` flag + clip comparison run; `--teach` command-line flag; automatic resume file (`.train` sidecar with schedule state);
   toddler (CHILDES) experiment model; harder grammar/math generators for later ages; a diary file prepended to the `/talk` prompt for
   run-time "memory" (the 256-token context is all the model sees); train a model on `data/facts_dialog.txt` and test `/fact`.
4. The user cares about quota: prefer quiet logs, no polling, local work. `tools/budget_claude.py` guards any future Anthropic API calls.

## Conventions for answering the user
- Say plainly what was measured vs assumed; report failures with their output. The user is learning how LMs work, so explain simply.
- Document new flags/commands/files in `HOWTO.md` in the same change; add new notes here.
