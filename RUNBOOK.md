# RUNBOOK: train the farm child, age 5 then age 6 (copy and paste)

Everything here is local CPU training (no Anthropic tokens). Commands are run from the project folder
`/home/sudocpp/Desktop/SLM`. `HOWTO.md` explains every flag; `GUIDE.md` explains why the code works.
This page is the "do it again without help" version, with the reasons for each flag.

| I want to ... | Go to |
|---|---|
| build it and practise safely | Part 0 |
| repeat the age-5 run | Parts 1 and 2 |
| use facts | Part 3 |
| train age 6 | Part 4 |
| recover a stopped run | Part 5 |
| see more command examples | Part 6 |
| use the text interface | Part 7 |
| fix a problem | Part 8 |

Status of what is described here (as of 2026-12-21): the age-5 run (Part 2) is the run that was actually done.
The age-6 command (Part 4) is the one I recommend next; it has NOT been run on the 10-layer model yet, so
its results are unmeasured.

---------------------------------------------------------------------------------------------------

## Part 0. First-time setup and a 5-minute practice run

Use this part to learn the program without touching your real models. Everything it writes goes to `/tmp/practice`.

### Build
```bash
cd /home/sudocpp/Desktop/SLM
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release              # add -DUSE_DB=ON for facts (needs libsqlite3-dev, libzstd-dev)
cmake --build build
bin/stacked_gpt --selftest                                  # must end with: SELFTEST PASSED
```
`scripts/build.sh` does a build, fails on warnings and runs the self-test. `scripts/smoke.sh` is a quick end-to-end check.
Do not build while a long job is running from `bin/`.

### Practice run
```bash
mkdir -p /tmp/practice
head -c 300000 data/child_farm.txt > /tmp/practice/farm_small.txt     # first 300 KB only, so it is fast

bin/stacked_gpt --data /tmp/practice/farm_small.txt --answer-only \
  --embd 32 --heads 2 --seq 64 --vocab 300 --batch 4 \
  --stages 2,4 --steps 100,100 --init copy --save /tmp/practice/tiny.bin

bin/stacked_gpt --load /tmp/practice/tiny.bin --talk        # Ctrl-D quits
```
Expect the loss to fall from about 5.7 to somewhere under 4, and the replies to be gibberish. That is normal for 200 steps.

### Reading one log line
```
[d2] step 51/100 sched 50.0% lr 1.65e-03 loss 4.0810 (conf 1.7%, acc 9.5%)  val 4.1101 (conf 1.6%)  gnorm 0.88 (max 2.54, clipped 28%)
```
| Part | Meaning |
|---|---|
| `d2` | 2 layers active |
| `sched 50.0%` | halfway along the learning-rate curve (use this for `--start-frac 0.5`) |
| `loss` | error on the training batch; lower is better |
| `conf` | `100 x exp(-loss)`: average probability given to the right token |
| `acc` | how often the top guess was right |
| `val` | the same error on held-out text; the number to trust |
| `gnorm` | size of the gradient before clipping |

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
bin/stacked_gpt --db ~/Desktop/child_facts.db --fact name=Casey --fact age=six --facts-list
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
teaching identity by training at all and put them in the facts table (`--fact age=six`), training a model that copies the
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
  Example for the age-5 run stopped at `sched 49.3%`, with about one hour left:
  ```bash
  /tmp/stacked_gpt_run10 --load ~/Desktop/child_model_10L.bin \
    --curriculum data/age5_tier1.txt,data/age5_tier2.txt,data/age5_tier3.txt --answer-only \
    --stages 10 --steps 1 --hours 1 --start-frac 0.493 --checkpoint 1000 --save ~/Desktop/child_model_10L.bin
  ```
  `/tmp` may be emptied by a reboot. If the copy is gone, run `cp bin/stacked_gpt /tmp/stacked_gpt_run10` again.
* Run stopped by you: a command-line run does not save on Ctrl-C (only the TUI does). Use the last checkpoint.
* Model got worse after a stage: restore the backup file and retry with a lower `--lr` or a higher `--distill`.
* Next ages: same pattern. Age 7: `--load` the age-6 model, `--curriculum` on tiers made from `data/child_train_age7.txt`
  (`python3 tools/make_curriculum.py data/child_train_age7.txt 3 data/age7_tier`), `--lr 1e-3` or lower, `--distill 0.5`.

---------------------------------------------------------------------------------------------------

## Part 6. More examples

These practice on `/tmp/practice/tiny.bin` from Part 0, or on copies, so your child models are not changed.

### 6.1 Talk and complete
```bash
# conversation: your line becomes "User: ...", the model answers as "Assistant:", earlier turns are remembered
bin/stacked_gpt --load ~/Desktop/child_model_10L.bin --talk --temp 0.5 --len 120

# continuation: each line is a fresh start, no memory
bin/stacked_gpt --load ~/Desktop/child_model_10L.bin --complete --temp 0.5 --len 40

# ask several questions without typing (they are turns of ONE conversation)
printf 'What is your name?\nWhat does a cow say?\n' | bin/stacked_gpt --load ~/Desktop/child_model_10L.bin --talk --temp 0.3
```
| `--temp` | Behaviour |
|---|---|
| 0.2 to 0.5 | steady, repeats itself more |
| 0.8 (default) | balanced |
| above 1 | varied, more mistakes |

### 6.2 Grow a model in stages
```bash
bin/stacked_gpt --data data/child_farm.txt --answer-only \
  --embd 128 --heads 4 --seq 256 --vocab 1024 --batch 8 \
  --stages 2,4,6 --steps 300,300,600 --init copy --save models/child_small.bin
```
`--stages` and `--steps` need the same number of entries. `--init copy` copies trained layers into new ones; without it new
layers start by doing nothing. Add `--freeze-layers` to train only the new layers while growing.

### 6.3 A short timed run on one file
```bash
bin/stacked_gpt --data data/child_farm.txt --answer-only --embd 128 --heads 4 --seq 256 --vocab 1024 --batch 8 \
  --stages 6 --steps 1 --hours 0.25 --checkpoint 500 --save /tmp/practice/quarter_hour.bin
```

### 6.4 Continue a saved model
```bash
bin/stacked_gpt --load /tmp/practice/tiny.bin --data /tmp/practice/farm_small.txt --answer-only \
  --stages 4 --steps 200 --lr 1e-3 --save /tmp/practice/tiny_more.bin
```
`--load` alone only loads. To train, give `--stages` and `--steps` as well. The shape flags are read from the file.

### 6.5 Train on your own text
```bash
bin/stacked_gpt --convert "/path/to/my/docs" /tmp/practice/txt --combine /tmp/practice/mine.txt
bin/stacked_gpt --data /tmp/practice/mine.txt --embd 64 --heads 4 --seq 128 --vocab 512 \
  --stages 4 --steps 600 --save /tmp/practice/mine.bin
bin/stacked_gpt --load /tmp/practice/mine.bin --complete
```
The folder may hold `.doc .rtf .htm .txt .cha` files. Leave out `--answer-only` for text that is not `User:` / `Assistant:` dialogue.

### 6.6 LoRA: add to a model without changing its weights
```bash
bin/stacked_gpt --load ~/Desktop/child_model_10L.bin --data data/child_train_age6.txt --answer-only \
  --stages 10 --steps 1500 --lr 1e-3 --lora-r 8 \
  --lora-save /tmp/practice/age6.lora --save /tmp/practice/child_age6_lora.bin
```
`.lora` is the small add-on alone. The `--save` file is the model with the add-on merged in.

### 6.7 Self-distillation without a curriculum
```bash
bin/stacked_gpt --load ~/Desktop/child_model_10L.bin --data data/child_train_age6.txt --answer-only \
  --stages 10 --steps 1500 --lr 1e-3 --distill 0.5 --save /tmp/practice/child_age6_distill.bin
```

### 6.8 Make your own curriculum
```bash
python3 tools/make_curriculum.py /tmp/practice/farm_small.txt 3 /tmp/practice/tier
bin/stacked_gpt --curriculum /tmp/practice/tier1.txt,/tmp/practice/tier2.txt,/tmp/practice/tier3.txt --answer-only \
  --embd 32 --heads 2 --seq 64 --vocab 300 --batch 4 --stages 2 --steps 120
```
With the default ramp of 0.6 the tiers open at 0%, 20% and 40% of the run, and the newest open tier is picked twice as often.

### 6.9 Facts (needs `-DUSE_DB=ON`)
```bash
python3 tools/gen_fact_dialog.py 3000 /tmp/practice/facts_dialog.txt 1          # training data with a Facts: line
bin/stacked_gpt --db /tmp/practice/f.db --fact name=Casey --fact age=six --fact teacher='Mr. Davis' --facts-list
bin/stacked_gpt --db /tmp/practice/f.db --facts-show "How old are you?"         # preview what the question pulls in
```
Train on that data mixed with your other dialogue, then use `--talk --facts --db ...`.

### 6.10 Compare models
```bash
python3 tools/retention_test.py start.bin plain.bin lora.bin distill.bin        # one column per model
python3 tools/retention_test.py start.bin lora.bin --verbose                    # show the answers
```
(Replace the names with your own files.)

### 6.11 Other options
| Goal | Flag |
|---|---|
| try the Muon optimizer | `--optim muon` |
| full attention instead of sparse | `--dense` (new models only) |
| six mixed activations | `--mixed-act` (new models only) |
| bigger effective batch | `--batch 8 --accum 4` |
| see which hidden units matter | `bin/stacked_gpt --load M.bin --data FILE --analyze` |

---------------------------------------------------------------------------------------------------

## Part 7. The text interface (TUI)

```bash
bin/stacked_gpt --tui
```
Lines starting with `/` are commands. Other lines go to the current mode (talk, complete or train).

### 7.1 Create, train, talk, save
```
/new layers=2 embd=32 heads=2 seq=64 vocab=300
/set answeronly 1
/set steps 200
/train /tmp/practice/farm_small.txt
/talk
What does a cow say?
/save /tmp/practice/tui.bin
/quit
```

### 7.2 Correct an answer while talking
```
/load /tmp/practice/tiny.bin
/replay /tmp/practice/farm_small.txt
/talk
What is your cat called?
/teach My cat is called Pip.
/reset
What is your cat called?
/save /tmp/practice/taught.bin
```
`/replay` mixes in the original text while teaching, to reduce forgetting. Nothing is kept until you `/save`.

### 7.3 LoRA in the TUI
```
/load /tmp/practice/tiny.bin
/lora 4
/set steps 40
/train /tmp/practice/farm_small.txt
/lora save /tmp/practice/tui.lora
/lora off
/lora load /tmp/practice/tui.lora
```
`/lora off` restores the original weights. `/lora merge` makes the change permanent.

### Common commands
`/help`, `/status`, `/load F`, `/save F`, `/new`, `/train F [hours]`, `/talk`, `/complete`, `/reset`, `/teach`, `/replay F`,
`/set NAME VALUE`, `/distill L`, `/curriculum F1 F2 F3`, `/fact`, `/lora`, `/grow N [copy]`, `/quit`.

---------------------------------------------------------------------------------------------------

## Part 8. Troubleshooting

| What you see | Likely cause and fix |
|---|---|
| `unknown or incomplete argument` | a mistyped flag, or a flag with no value |
| training is very slow | a Debug build; rebuild with `-DCMAKE_BUILD_TYPE=Release` |
| "no database support" | rebuild with `-DUSE_DB=ON` |
| training text too short | you need at least `seq + 2` tokens: add text or lower `--seq` |
| `cannot load` | wrong path, or an unreadable file |
| `embd`/`heads` rejected | `embd` must divide by `heads`, and `embd/heads` must be even |
| loss falls but `val` rises | memorizing: add varied data or train less |
| gibberish replies | not enough training, data or size; check that `val` fell |
| does not act like a chat partner | train on `User:` / `Assistant:` text, or use `--complete` |
| loss jumps after resuming | add `--start-frac` |
| old answers lost after new training | go back to the backup; mix in old data, lower `--lr`, try `--distill` or `--lora-r` |

---------------------------------------------------------------------------------------------------

## Part 9. Newer features

### Build options
```bash
cmake -S . -B build                        # as before: 64-bit, up to 256 layers
cmake -S . -B build -DUSE_BLAS=ON          # needs cblas.h (for example libopenblas-dev); time it both ways
cmake -S . -B build -DUSE_FLOAT32=ON       # 32-bit: less memory. Models from a 64-bit build will NOT load
cmake -S . -B build -DMAX_LAYERS=512       # raise the layer limit
```
CMake remembers these settings in `build/`. Turn one off again with `=OFF`.

### Keep the optimizer's memory across a resume
```bash
bin/stacked_gpt --data data/child_farm.txt --stages 4 --steps 500 --opt-state --checkpoint 100 --save m.bin
bin/stacked_gpt --load m.bin --data data/child_farm.txt --stages 4 --steps 500 --opt-state --start-frac 0.5 --save m.bin
```
This writes `m.bin.opt` beside the model (about twice its size). Command line only, not the TUI or LoRA.

### Bits per byte
Validation lines also show `bpb`: lower is better. Unlike loss, it can be compared between vocabulary sizes, on the same text and settings.

### Lessons that are too long
`/teach` now refuses a lesson that does not fit in the model's context. Shorten the question or the answer.

---------------------------------------------------------------------------------------------------

## Part 10. Per-node activations (`--auto-act`)

```bash
# command line: every 200 steps, let each node of each layer pick its own function
bin/stacked_gpt --data data/child_farm.txt --answer-only --stages 4 --steps 2000 --auto-act 200 --save models/auto.bin
```

```text
# TUI
/set autoact 200     turn it on for the next /train (0 = off)
/train data/child_farm.txt
/acts                how many nodes of each layer use each function
```

Start with a copy of your model and compare the `val` numbers with the same run without the option.

Things to know:

- It works on a new model (with or without `--mixed-act`) and on a loaded one.
- Choices are saved in the model file, one byte per node. Older builds of the program cannot load such a model, so keep a copy of the original.
- It only changes layers that are being trained, stops at 75% of a run, and does nothing during LoRA training.
- If a run is shorter than the number of steps you give (plus that last quarter), no selection happens.
- **It is not guaranteed to help.** In a small test (3 layers, width 32, 600 steps, on the project's own documents) validation loss was 3.583 with `--auto-act 200` and 3.587 with plain GELU: no real difference. Switching every 25 steps was worse (3.627). Always compare against a run without it.

---------------------------------------------------------------------------------------------------

## Part 11. Speed

Rebuild and run `bin/stacked_gpt_selftest --selftest`. Nothing else changes, and existing models load as before.

**Measured** on one CPU core (4 layers, width 128, context 256, batch 8, 20 steps): grouping made 64-bit training about 1.2 times faster and 32-bit about 1.4 times. Timings varied from run to run, and other computers will differ.

More ways to go faster:

- `-DUSE_FLOAT32=ON`: faster still, and half the memory. Models made with a 64-bit build will not load, so use it for a new model.
- `-DUSE_BLAS=ON`: uses a library instead of these loops. Time it, because a basic BLAS can be slower.
- `OMP_NUM_THREADS=4` or `8`: try both and time them.

To compare two settings, time the same short command twice each:
```bash
time bin/stacked_gpt --data data/child_farm.txt --stages 4 --steps 20 --val-batches 0 --len 1
```

---------------------------------------------------------------------------------------------------

## Part 12. Looking inside, better replies

### Show your work (`--explain`, `/explain`)

This runs the model once over your text and prints what happens inside. Nothing is trained or changed.

```bash
bin/stacked_gpt --load model.bin --explain "User: hi" --temp 0.8
```
```text
/explain User: hi          (in the TUI)
```

| Section | What it shows | How to read it |
|---|---|---|
| 1. TOKENS | how your text was cut up | many tiny pieces mean the tokenizer has not seen this kind of text much |
| 2. ATTENTION | which earlier tokens the last token looks at, per layer | `' hi'@2 24%` means 24% of its attention goes to the token at position 2 |
| 3. GUESS AFTER EACH LAYER | what the model would say if it stopped there | watch the guess sharpen layer by layer |
| 4. NEXT TOKEN | the top five, with scores and probabilities | the last column shows the effect of your temperature |

Attention shows where the model looked, not why it answered. Treat it as a clue rather than an explanation.

### Better replies: sampling controls

The model produces a probability for every token. These options decide which ones may be picked. All are off unless you set them.

| Command line | TUI | What it does | A starting value |
|---|---|---|---|
| `--top-k 20` | `/set topk 20` | only the 20 likeliest tokens can be picked | 20 to 50 |
| `--top-p 0.9` | `/set topp 0.9` | only the likeliest tokens adding up to 90% | 0.9 |
| `--repeat-penalty 1.2` | `/set repeat 1.2` | tokens already used in the reply become less likely | 1.1 to 1.3 |

Example of top-k 2: with probabilities moo 72%, baa 21%, oink 6%, the 1%, only moo and baa remain and are rescaled to 77% and 23%.

A strong repetition penalty can spoil text that should repeat, such as code, names or facts copied from a Facts line.

```bash
bin/stacked_gpt --load model.bin --talk --temp 0.7 --top-p 0.9 --repeat-penalty 1.2
```

### Faster prompt reading

A prompt is now processed 32 tokens at a time (chunked prefill). The results are the same as one at a time. In a one-core test with a long prompt, a full run was about 1.5 times faster; writing the reply is about the same speed.

### Optimizer state in the TUI

`/set optstate 1` keeps the optimizer's memory between `/train` runs and writes `model.bin.opt` when you `/save`. Set it before training.

### 32-bit self-test

The gradient checks now ignore differences too small for 32-bit numbers to measure, so `--selftest` passes in a 32-bit build. The 64-bit self-test remains the stricter one.

---------------------------------------------------------------------------------------------------

## Part 13. Seeds, stop rules, preference training

### Seeds (`--seed N`, `/seed N`)

The seed sets the starting point of the random numbers: initial weights, which text goes into each batch, and sampled replies. The default is 1337.

```bash
bin/stacked_gpt --data data/mix.txt --seed 7 --stages 2 --steps 300 --save run7.bin
```

The same seed, settings, build and thread count repeat a run (timed runs with `--hours` can differ, because the number of steps depends on the machine's speed). To tell a real improvement from luck, run each setting with three seeds and compare all the results.

### Stop rules (`--stop`, `--keep-blank-lines`, `/stop`)

A chat reply normally ends at a blank line or at the next `User:`. For code with blank lines, end each reply in your training data with a marker:

```text
User: Write a C function that adds two integers.
Assistant: int add(int a, int b) {

    return a + b;
}<end>
```

Training treats everything up to `<end>` as the reply, blank lines included. Then tell the program the same thing:

```bash
bin/stacked_gpt --load code.bin --talk --stop "<end>" --keep-blank-lines
```

In the TUI: `/stop add <end>`, `/stop blank off`, `/stop list`, `/stop clear`. `\n` and `\t` work in a stop string, and `User:` always ends a reply.

### Preference training

See `TRAINING_GUIDE.md` section 12, including the test results, before using it. In the TUI: `/prefer pairs.txt 100 data/mix.txt`.

---------------------------------------------------------------------------------------------------

## Part 14. Learning report

### Learning report: charts and an attention heatmap

`tools/learn_report.py` makes one HTML page from training logs and from what `--explain` sees. It opens in any browser, with no server or internet connection.

```bash
mkdir -p logs
# 1. keep a log while training (tee shows it and saves it)
bin/stacked_gpt --data data/mix.txt --answer-only --stages 2,3 --steps 200,200 --save m.bin | tee logs/run1.log
# 2. save what the model does with one sentence
bin/stacked_gpt --load m.bin --explain "User: hi" --explain-json logs/hi.json
# 3. make the page
python3 tools/learn_report.py logs/run1.log --explain logs/hi.json -o report.html
```

In the TUI, step 2 is `/explainsave logs/hi.json User: hi`.

| On the page | Try asking |
|---|---|
| Loss, training and validation | Where do the two lines start to separate? |
| Confidence | How sure is the model at the end? |
| Learning rate and gradient size | What happens to the loss when a new stage starts? |
| Attention heatmap (pick a layer and a head) | Do different heads look at different things? |
| Guess after each layer | At which layer does the answer appear? |

**To compare runs,** give several logs: `python3 tools/learn_report.py logs/run1.log logs/run2.log`. Train them with different `--seed` values to see how much of a difference is luck.

The charts have one point per printed log line, so very short runs look coarse. The heatmap uses at most the newest 64 tokens.
