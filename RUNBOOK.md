# RUNBOOK: train the farm child, age 5 then age 6 (copy and paste)

Everything here is local CPU training (no Anthropic tokens). Commands are run from the project folder
`/home/sudocpp/Desktop/SLM`. `HOWTO.md` explains every flag; `GUIDE.md` explains why the code works.
This page is the short "do it again without help" version, with the reasons for each flag.

Status of what is described here (as of 2026-12-21): the age-5 run (Part 2) is the run that was actually done.
The age-6 command (Part 4) is the one I recommend next; it has NOT been run on the 10-layer model yet, so
its results are unmeasured.

---------------------------------------------------------------------------------------------------

## Part 1. Before any long run (2 minutes)

```bash
cd /home/sudocpp/Desktop/SLM
grep CMAKE_BUILD_TYPE build/CMakeCache.txt          # must say Release (Debug is ~7x slower)
cmake -S . -B /tmp/build_chk -DCMAKE_BUILD_TYPE=Release -DUSE_DB=ON && make -C /tmp/build_chk -j8
bin/stacked_gpt_selftest --selftest                 # must end with: SELFTEST PASSED
bin/stacked_gpt --db /tmp/x.db --facts-list         # must NOT say "no database support"
cp bin/stacked_gpt /tmp/stacked_gpt_run10           # run from a COPY, so later builds cannot disturb a running job
```

* Programs are written to `bin/` by EVERY build directory, so any `make` replaces `bin/stacked_gpt`.
  That is why long runs use the copy `/tmp/stacked_gpt_run10`.
* The data files already exist in `data/` (`age5_tier1..3.txt`, `age6_tier1..3.txt`, ...). To rebuild them see
  `HOWTO.md` section 5 and 2.4d (generators in `tools/gen_*.py`, tiers with `tools/make_curriculum.py`).
  I did not record the exact conversation counts and seeds used for the mixes, so regenerating may give slightly
  different text; keep the existing files if you can.

---------------------------------------------------------------------------------------------------

## Part 2. The age-5 run that was done (fresh 10-layer model, curriculum, 2 hours)

```bash
tools/qrun.sh -n 12 child_10L_curriculum /tmp/stacked_gpt_run10 \
  --curriculum data/age5_tier1.txt,data/age5_tier2.txt,data/age5_tier3.txt \
  --answer-only \
  --embd 128 --heads 4 --seq 256 --vocab 1024 --batch 8 \
  --stages 10 --steps 1 --hours 2 --checkpoint 1000 \
  --save ~/Desktop/child_model_10L.bin
```

Start it with `run_in_background` (or add `&` in a terminal) and do not watch it. `qrun.sh` keeps the whole log in
`logs/child_10L_curriculum.log` and prints a short summary when it ends.

### Why each flag is there

| Flag | Why |
|---|---|
| `tools/qrun.sh -n 12 NAME ...` | full output goes to `logs/NAME.log`; only a summary is printed (saves tokens when an assistant reads it). `-n 12` = show the last 12 lines |
| `/tmp/stacked_gpt_run10` | a COPY of the binary, so rebuilding `bin/` cannot swap the program under a running job |
| `--curriculum t1,t2,t3` | coarse to fine: the short/simple tier is sampled from the start, tier 2 opens at 20% of the run, tier 3 at 40% (ramp 0.6 default). Replaces `--data`. The newest open tier counts double. Validation text is the end of the LAST tier, so early `val` looks bad (that is expected) |
| `--answer-only` | learn only the child's lines (`Assistant:`), not the parent's. Without it the model wastes capacity predicting the parent. About 54% of the tokens are trained on |
| `--embd 128 --heads 4` | width 128, 4 heads (head size 32). Small enough for CPU, big enough to hold the farm facts. Only needed for a FRESH model; a loaded model brings its own |
| `--seq 256` | context length: 256 tokens is several turns of dialogue (a few turns fit; the default 64 is too short) |
| `--vocab 1024` | BPE vocabulary learned from the data (768 merges). Larger vocab = shorter sequences but more embedding parameters. Fixed for the life of the model |
| `--batch 8` | 8 windows of 257 tokens per step. Measured ~0.9 s/step at 6 layers, slower at 10 |
| `--stages 10 --steps 1` | ONE stage straight to 10 layers (no progressive stacking here: a timed run needs a single stage). `--steps 1` is ignored when `--hours` is given but must be present |
| `--hours 2` | timed run: trains pass after pass until 2 hours are up, the cosine learning-rate curve follows elapsed time, and a final checkpoint is ALWAYS written when time is up |
| `--checkpoint 1000` | also save every 1000 steps (protects against a crash/reboot; a killed command-line run does NOT save a final checkpoint) |
| `--save PATH` | the model goes to the Desktop as you asked. Until the run ends this file is just the latest checkpoint |
| (not given) `--lr` | default 3e-3 with 50 warm-up steps, then cosine decay to 10% of that. Right for a fresh model |

### While it runs and when it ends
* Log line: `step N (elapsed, left) sched % lr tiers a/b loss (conf, acc) val (conf) gnorm`. Do not poll it.
  Read it only at the end: `tail -5 logs/child_10L_curriculum.log | cut -c1-200`.
* It is finished when `qrun.sh` prints `exit=0` and the file's time stamp stops changing.
* Never rebuild into or delete the binary of a running job; only stop processes you started (use the task id).
  If the machine is busy, test with `OMP_NUM_THREADS=1 nice -n 19 ...`.

### Check what it learned (the numbers can lie: the data is templated)
```bash
python3 tools/retention_test.py ~/Desktop/child_model_10L.bin                 # 15 fixed questions, scored
python3 tools/retention_test.py ~/Desktop/child_model_10L.bin --verbose       # also prints the answers
bin/stacked_gpt --load ~/Desktop/child_model_10L.bin --talk                   # talk to it
```
Low loss does not prove understanding: ask UNSEEN phrasings (a farm fact, a math question, something unknowable,
"did you take the cookie", an instruction -> does it ask "why", a memory question). The first 6-layer model got
13/15 on training sentences but only about 2 of 8 on unseen phrasings.

---------------------------------------------------------------------------------------------------

## Part 3. A fact about the database (your question)

The SQLite file is NOT inside the model file. They are separate on purpose.

* `child_model_10L.bin` = a header (layers, width, context, vocab, optimizer, attention pattern), the tokenizer
  (BPE merges) and the weights. Nothing else. The LoRA adapter is also a separate `.lora` file.
* The database is whatever file you pass with `--db FILE` (TUI: it is opened at start-up). If you do not pass one the
  default is `stacked_gpt.db` in the folder you run from. At the moment no `.db` file exists in the project folder,
  because no fact has been stored yet.
* It holds the `facts(key, value, keywords)` table (and, optionally, text you ingested with `--ingest`).
* The model only sees the facts you switch on: with `/fact on` / `--facts`, the program looks up the facts whose
  keywords appear in the question and puts `Facts: name=Casey; ...` at the TOP of the prompt each turn.
* Consequence: copy the model and the database TOGETHER if you move them, and use the same `--db` path every time.
  Suggested: `~/Desktop/child_facts.db` next to the model.

```bash
bin/stacked_gpt --db ~/Desktop/child_facts.db --fact name Casey --fact age six --facts-list
bin/stacked_gpt --db ~/Desktop/child_facts.db --load ~/Desktop/child_model_10L.bin --talk --facts
```
Important: a model only uses the Facts line if it was TRAINED to copy from it (`data/facts_dialog.txt`). The
age-5 model you just trained never saw a Facts line, so turning facts on for it will not help yet. This is not
measured on a real model; see CLAUDE.md "Facts database".

---------------------------------------------------------------------------------------------------

## Part 4. The next command: age 6 (continue the 10-layer model, curriculum + distillation)

Wait until the age-5 run is finished (Part 2 prints `exit=0`). Then:

```bash
cp ~/Desktop/child_model_10L.bin ~/Desktop/child_model_10L_age5_backup.bin     # keep the age-5 child safe
tools/qrun.sh -n 12 child_age6_10L /tmp/stacked_gpt_run10 \
  --load ~/Desktop/child_model_10L.bin \
  --curriculum data/age6_tier1.txt,data/age6_tier2.txt,data/age6_tier3.txt \
  --answer-only \
  --stages 10 --steps 1 --hours 1 --lr 1e-3 --distill 0.5 --checkpoint 1000 \
  --save ~/Desktop/child_model_10L_age6.bin
```
Then compare before and after:
```bash
python3 tools/retention_test.py ~/Desktop/child_model_10L_age5_backup.bin ~/Desktop/child_model_10L_age6.bin
```

### Why these flags (and what is different from Part 2)

| Flag | Why |
|---|---|
| `--load child_model_10L.bin` | start from the age-5 child, do not restart. Width, heads, context, vocab, tokenizer and layer count all come from the FILE, so `--embd --heads --seq --vocab` are not given (giving them would be ignored) |
| `--stages 10` | stay at 10 layers. "Growing up" here means new DATA, not new layers; add layers later only if the model is too small (then use `--stages 10,12` with `--init copy`) |
| `--curriculum age6_tier1..3` | same coarse-to-fine order, now on the age-6 mix: life story (age 6) + grade 2 math/grammar + baseball + farm. The farm/baseball/school files carry no age, so they replay old topics and prevent forgetting |
| `--answer-only` | same as before: learn only the child's replies |
| `--hours 1` | shorter than a fresh run: the model is already trained, it only needs to absorb the new material. One stage only |
| `--lr 1e-3` | a third of the default 3e-3. A loaded, trained model should not be shaken at the full rate, which would erase age-5 knowledge. The cosine curve restarts from this value |
| `--distill 0.5` | YES, distill here. At the start of the run the program snapshots the age-5 model as a frozen TEACHER; every batch adds a penalty `0.5 * KL(teacher || student)` so the student's predictions cannot drift far from what the teacher said. It is the "spring to your past self" (`GUIDE.md` Part C2, diagram `docs/images/distill.svg`). Cost: one extra forward pass per batch (about +30% time). The log gets a `kl` column (0 = identical to the teacher) |
| `--checkpoint 1000` | crash protection, as before |
| `--save ..._age6.bin` | a DIFFERENT file, so the age-5 child is never overwritten |

### The catch with distillation here (read this)
The teacher says "I am five", "my teacher is Mrs. Miller", "Sam is nine". The age-6 data says "I am six", "Mr. Davis",
"Sam is ten". The spring pulls toward the old answers, so distillation will RESIST exactly the facts that are supposed
to change. Expect:
1. The general skills (farm, math, manners, "I do not know", asking why) survive better than without it. That is the point.
2. The identity answers (age, grade, teacher) may stay stuck at the age-5 values or come out as a blend.

What to do about it: first run it as written and read `tools/retention_test.py` (the `age5` group shows which old answers
survived). If the age answers refuse to change, either lower the spring (`--distill 0.1`), or, the better design, stop
teaching identity by training at all and put them in the facts table (`--fact age six`), training a model that copies the
Facts line. Which of `distill 0.1 / 0.5 / replay only / LoRA` is best on the real child model is NOT measured yet.

### Note about the job that is already queued
Earlier I queued a similar job (`child_age6_curr_distill`) that starts by itself when the age-5 run ends. It continues the
OLD 6-layer `~/Desktop/child_model.bin` (not the 10-layer one) and writes `~/Desktop/child_model_age6_distill.bin`. It is
a useful side comparison, but it competes for the same 8 cores for an hour. If you run the Part-4 command at the same time
both will be about twice as slow; cancel one.

---------------------------------------------------------------------------------------------------

## Part 5. Resuming and recovering

* Machine rebooted / run crashed: the last `--checkpoint` file is at the `--save` path. Continue with
  `--load FILE --start-frac X/100` (X = the `sched %` at the last log line before the crash) so the learning rate does not
  jump back to the top. Use `--hours` for the remaining time.
* Run stopped by you: a command-line run does not save on Ctrl-C (only the TUI does). Use the last checkpoint.
* Model got worse after a stage: restore the backup file and retry with a lower `--lr` or a higher `--distill`.
* Next ages: same pattern. Age 7: `--load` the age-6 model, `--curriculum` on tiers made from `data/child_train_age7.txt`
  (`python3 tools/make_curriculum.py data/child_train_age7.txt 3 data/age7_tier`), `--lr 1e-3` or lower, `--distill 0.5`.
