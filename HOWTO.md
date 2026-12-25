# stacked_gpt how-to guide

> Want to understand HOW the code works and WHY (tokenizer, attention, backpropagation, optimizers, LoRA, facts, curriculum, distillation)? Read [GUIDE.md](GUIDE.md). This file is the usage manual.

> **Copy-and-paste training recipe for the farm child (age 5 then age 6), with the reason for every flag: [RUNBOOK.md](RUNBOOK.md).**

## 1. What this is

`stacked_gpt` is a small GPT language model written in C. It trains on plain text on your own CPU (no network, no
Anthropic tokens, no API calls), and can grow its depth in stages ("progressive stacking": train 2 layers, add layers,
train more). You can then chat with it, and even teach it new facts while you talk.

Build (the default build has no database; the fact table `/fact`, `--fact` and the model database need `-DUSE_DB=ON`, see section 2.6):

```bash
cd /home/sudocpp/Desktop/SML
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build      # programs go to bin/ (not build/): bin/stacked_gpt
# add -DUSE_DB=ON for the SQLite features. Always Release: a Debug (-O0) build trains about 7x slower.
# Do not rebuild while a long training run is using bin/stacked_gpt; build into another folder (cmake -B /tmp/b) and copy.
./bin/stacked_gpt --selftest                  # consistency / gradient checks, then exits
# the double-precision test binary is also built:  ./bin/stacked_gpt_selftest --selftest
# or: scripts/build.sh   (builds, fails on warnings, runs the selftest)
```

Pictures: `docs/images/*.svg` (regenerate with `python3 tools/make_diagrams.py`). Many runnable examples with real output are in section 8.

Two ways to use it: the **command line** (one run, flags, section 2) and the **TUI** (`./bin/stacked_gpt --tui`,
an interactive prompt with `/slash` commands, section 3).

---

## 2. Command-line reference

General form: `./bin/stacked_gpt [flags]`. With no flags it trains on synthetic text, 2 -> 4 -> 8 layers, and prints a sample.
An unknown flag, or a flag missing its value, stops the program with an error.

### 2.1 Model shape (only used when creating a NEW model; `--load` ignores them)

| Flag | Meaning | Default |
|---|---|---|
| `--seq N` | context length in tokens (max 4096). Must fit a whole conversation | 64 |
| `--embd N` | model width | 64 |
| `--heads N` | attention heads. `embd` must divide by heads, and `embd/heads` must be even | 4 |
| `--vocab N` | tokenizer size: 256 = plain bytes, above 256 = 256 + learned BPE merges (max 65536) | 512 |
| `--window N` `--stride N` `--sink N` | sparse attention: last N tokens, plus the first `sink`, plus every `stride`-th token back | 32, 8, 2 |
| `--dense` | full attention (same as `--window 0`) | off |
| `--mixed-act` | use 6 different activation functions across hidden units instead of GELU | off |

### 2.2 Data

| Flag | Meaning | Default |
|---|---|---|
| `--data F` | training text file, or a FOLDER of `.doc .rtf .htm .txt .cha` files (converted in memory) | synthetic text |
| `--convert SRC DST` | convert folder SRC to clean `.txt` files in DST, then exit | |
| `--combine FILE` | with `--convert`: also write one shuffled training file | |
| `--min-chars N` | with `--convert`: skip documents shorter than N characters | 200 |
| `--boiler N` | with `--convert`: delete lines found in N or more documents (repeated headers/footers); 0 = keep all | 20 |
| `--reverse-roles` | CHILDES `.cha` transcripts: child = User, parent = Assistant (default: parent = User, child = Assistant) | off |

```bash
./bin/stacked_gpt --convert "/path/to/docs" corpus_txt --combine corpus.txt
```

`.cha` files (CHILDES transcripts) are turned into `User:` / `Assistant:` dialogue automatically.

### 2.3 Training schedule

![The training loop](docs/images/training_step.svg)

| Flag | Meaning | Default |
|---|---|---|
| `--stages 2,4,8` | layers in each stage; must not shrink. The model is allocated at the last (deepest) size | `2,4,8` |
| `--steps 300,300,600` | optimizer steps per stage; same number of entries as `--stages` | `300,300,600` |
| `--init copy` | when growing, copy the trained layers into the new ones (otherwise new layers start as no-ops) | off |
| `--freeze-layers` | when growing (e.g. `--stages 6,8`), train only the new layers and keep the old layers and the embedding frozen. Does nothing in a stage that does not add layers. (Old name `--freeze-old` still works.) | off |
| `--curriculum a.txt,b.txt,..` | curriculum: text tiers, coarse (simple) to fine (detailed), instead of `--data`. Section 2.4d | off |
| `--curriculum-ramp F` | the fraction of the run over which the tiers are introduced | 0.6 |
| `--distill L` | self-distillation weight (stay close to the model as it was when training began). Section 2.4d | off |
| `--lora-r N` | **LoRA**: freeze the whole model and train small low-rank adapters of rank N instead (try 4 to 16). Use with `--load`. See section 2.4b | off |
| `--lora-alpha F` | LoRA strength: the adapter is scaled by alpha / r | 2 x r |
| `--lora-load FILE` | start from a saved adapter (`.lora`) and keep training it (the model you `--load` must be the same base it was trained on) | off |
| `--lora-save FILE` | write the adapter (a small file) after training. `--save` then writes the MERGED model (base + adapter) | off |
| `--batch N` | sequences per batch | 8 |
| `--accum N` | gradient-accumulation micro-batches (effective batch = batch x accum) | 1 |
| `--lr F` | peak learning rate (50-step warm-up, then cosine decay to about 10%) | 3e-3 |
| `--hours H` | **timed run**: train for H hours (may be fractional), pass after pass. **Ignores `--steps`** (you must still give a matching `--steps`, e.g. `1`). Use ONE stage: the time applies to every stage. The learning rate follows elapsed time, and a **checkpoint is always written when time is up** | off |

### 2.4 Optimizer and training extras

| Flag | Meaning | Default |
|---|---|---|
| `--optim adam\|muon` | `adam`: AdamW for all weights. `muon`: Muon for hidden weight matrices, AdamW for the rest. Saved in the model file | adam |
| `--layer-decay F` | each layer below the top uses F x the learning rate of the one above (0.7 to 0.9 typical; 1 = off) | 1 |
| `--checkpoint N` | save the model every N steps to the `--save` file (or `checkpoint.bin` if no `--save`); resume with `--load` | 0 (off) |
| `--start-frac F` | begin the cosine learning-rate decay F (0 to <1) of the way along instead of at the top, so a resumed run does not jump back to the full learning rate. Use the `sched X%` printed in the log: F = X / 100. See "Reading the training log" and "Resuming a stopped run" below | 0 |
| `--val-frac F` | hold out this fraction of the tokens for validation | 0.01 |
| `--val-batches N` | batches per validation check (0 = no validation) | 4 |
| `--answer-only` | learn only the Assistant's replies in `User: ...` / `Assistant: ...` text (everything else gets no loss) | off |

#### Reading the training log

Every 50 steps the program prints one line, for example:

```
[d6] step 3351 (1:08:11 elapsed, 0:51:49 left) sched 56.8% lr 1.37e-03 loss 0.0530 (conf 94.8%, acc 97.1%)  val 0.0636 (conf 93.8%)  gnorm 1.21 (max 1.9, clipped 70%)
```

| Part | Meaning |
|---|---|
| `[d6]` | layers active (depth) |
| `step`, `elapsed`, `left` | progress; in a timed run, time elapsed and remaining |
| `sched 56.8%` | how far along the learning-rate decay (the cosine curve) this step is. 0% = full learning rate, 100% = the 10% floor. This is the number to use with `--start-frac` |
| `lr` | the learning rate used at this step |
| `loss` | the training loss on one batch (noisy). It is the average of `-ln(p)`, where `p` is the probability the model gave the correct next token |
| `conf` | `100 x exp(-loss)`: the loss as a percentage, i.e. the average probability the model gave the right token. Guessing at random gives `100 / vocab` (0.1% for a vocabulary of 1024). It is a geometric mean over the tokens that are trained on |
| `acc` | how often the model's single top choice was the correct token (training batch) |
| `val`, `conf` after it | loss and confidence on the held-out text (never trained on): the number to trust |
| `kl` (only with `--distill`) | how far the model has drifted from its teacher snapshot (0 = identical); inside the parentheses after `acc` |
| `tiers 2/3` (only with `--curriculum`) | how many curriculum tiers are unlocked so far; inside the `sched` part |
| `gnorm` | size of the gradient (before clipping), its largest value since the last line, and how many steps were clipped. Clipping is at a norm of 1.0 |

`conf` and `acc` can never both reach 100% on text where several answers are correct (the child can phrase things in more than one way), so a plateau below 100% is normal.

#### Resuming a stopped run (cosine learning-rate schedule)

The learning rate decays along a cosine curve from the base `--lr` down to 10% of it over the run. A new run always starts at the top of the curve, so after loading a checkpoint the rate jumps back to the full value, which can knock a nearly finished model off course. `--start-frac` fixes that:

1. Every checkpoint message says where the schedule was: `checkpoint: step 3000 saved to ... (schedule at 49.3%: resume with --load and --start-frac 0.493)`. You can also read `sched X%` in the log.
2. Resume at that point and give it the remaining time:

```
./bin/stacked_gpt --load ~/Desktop/child_model.bin --data data/child_train_age5.txt --answer-only \
  --stages 6 --steps 1 --hours 0.85 --lr 3e-3 --start-frac 0.493 --checkpoint 1000 --save ~/Desktop/child_model.bin
```

Keep `--lr` the same as the original run (3e-3 here). The run then starts at about 56% of it and decays to the floor. The short warm-up still applies, which keeps the restart gentle. Copy the model file first if you want a safe point to return to. In the TUI use `/set startfrac 0.493` before `/train`; it stays set for later runs, so `/set startfrac 0` when you want a normal run from the top. Without `--start-frac` the schedule always starts at the top. With more data for a new topic, a low `--start-frac` (or a lower `--lr`) is also a gentle way to continue.

### 2.4b Not forgetting: layer freeze, LoRA, replay

![Progressive stacking: new layers start as no-ops](docs/images/stacking.svg)

![How --freeze-layers works](docs/images/freeze_layers.svg)

Three tools against "catastrophic forgetting" (learning age-6 material overwrites age-5 knowledge):

| Tool | What it protects | How |
|---|---|---|
| **Replay** (mix old data in) | everything, cheaply | keep old topics in the new training file (`data/child_train_age6.txt` already does) |
| `--freeze-layers` | the old layers and the embedding | only works while GROWING: `--stages 6,8 --freeze-layers` trains just layers 6 and 7 |
| **LoRA** (`--lora-r`, `/lora`) | every original weight | the model is frozen; only two small matrices A and B per big weight matrix are trained, so W = W0 + (alpha/r) x B x A. B starts at 0, so the model starts exactly as it was. Works at ANY depth, no growing needed. `/lora off` gives the old model back |

![LoRA: a small trainable correction next to a frozen weight](docs/images/lora.svg)

LoRA example (continue a trained age-5 model into age 6 without touching its weights):

```bash
./bin/stacked_gpt --load ~/Desktop/child_model.bin --data data/child_train_age6.txt --answer-only \
    --stages 6 --steps 1500 --lr 1e-3 --lora-r 8 --lora-save ~/Desktop/age6.lora --save ~/Desktop/child_age6.bin
```
`--save` writes the merged model (a normal model file); `--lora-save` additionally keeps the adapter alone (about 1 MB at width 128, rank 8). LoRA trains only the big matrices (qkv, attention out, MLP up and down); the embedding, layernorms and biases stay frozen. A good first learning rate is 1e-3 to 3e-3 (adapters like higher rates than full training). LoRA learns somewhat less per step than full training and is not for building a model from scratch; it is for adding to one. Growing the model (`--stages` deeper than the loaded model) merges the adapter first.

**Check what was kept:** `tools/retention_test.py old.bin new.bin` asks both models the same 15 fixed questions (one fresh conversation each) and prints PASS/fail per question and a score per topic. A drop on the `core` or `math` questions after a new stage is forgetting. `--verbose` shows the answers. The `age5` questions (teacher, brother's age) are expected to change at age 6.

### 2.4c Facts database (retrieval): the model reads facts instead of memorizing them

![Facts retrieval](docs/images/facts.svg)

Needs a build with the database: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_DB=ON && cmake --build build`.

Facts (name, age, teacher, brother, pets, town ...) live in a SQLite table. In `/talk`, the facts whose keywords appear in your question (or the previous question) are put at the TOP of the prompt, and the model, trained on that format, copies the answer from there:

```
Facts: name=Mia; age=seven
User: What is your name?
Assistant: My name is Mia.
```
Change a fact and the very next reply uses it: no training, no forgetting. If the fact is missing the model should say "I do not know".

| Where | What |
|---|---|
| `--fact key=value` (repeatable) | store facts, e.g. `--fact name=Casey --fact teacher="Mr. Davis"`; uses the `--db` file (default `stacked_gpt.db`) and exits unless you also train / `--talk` |
| `--fact-del key`, `--facts-list`, `--facts-show "question" [--facts-prev "previous question"]` | delete a fact, list all, preview which facts a question would pull in (the previous question also counts, as in talk mode) |
| `--facts` | with `--talk`: switch the Facts line on |
| TUI `/fact set <key> <value>` | add or change (optionally `/fact set key value \| kw1,kw2` for custom keywords); `/fact del <key>`, `/fact list`, `/fact clear` |
| TUI `/fact on` / `/fact off` | use the facts in `/talk` (OFF by default: a model that was not trained on `Facts:` data gets confused by the extra line) |
| TUI `/fact test <question>` | show what a question would pull in |

Values are the words the child should SAY (`age=six`, not `6`), 1 to 80 characters, no `;`. Keys use `a-z 0-9 _`. Well-known keys have built-in keywords (`name, age, grade, teacher, town, state, brother, brother_age, mother, father, dog, cat, horse, favorite_food, best_friend`; see `src/facts.c`); other keys match their own name. The rule is simple on purpose: lowercase whole-word match, at most 6 facts, 240 bytes. It is imperfect: "How old is your brother?" also pulls in `age` and "Where do cows live?" pulls in `town`; the training data contains such cases so the model learns to ignore unneeded facts.

**Training data:** `python3 tools/gen_fact_dialog.py 3000 data/facts_dialog.txt 1` (random children, facts at the top, some facts left out so the answer is "I do not know"). It is a skill file: mix it into the other data and train with `--answer-only`. `tools/check_fact_match.py` verifies the generator and the C program pick the same facts. The older life-story files still hardcode Casey and age (see CLAUDE.md for the plan).

### 2.4d Curriculum (coarse to fine) and self-distillation

![Curriculum: tiers unlock over the run](docs/images/curriculum.svg)

![Self-distillation: a spring to your past self](docs/images/distill.svg)

**Curriculum: simple first, detail later.** Give the text as several TIERS, simplest first. Early in the run only tier 1 is sampled; the other tiers are unlocked one by one (by default over the first 60% of the run) and earlier tiers keep being sampled, so the simple material is rehearsed while detail is added. A child learns "a cow says moo" before "a cow has four stomachs"; the same ordering lets a tiny model fit basic structure before the harder text competes with it.

```bash
python3 tools/make_curriculum.py data/child_train_age5.txt 3 data/age5_tier      # -> data/age5_tier1.txt, tier2, tier3
./bin/stacked_gpt --curriculum data/age5_tier1.txt,data/age5_tier2.txt,data/age5_tier3.txt --answer-only \
    --embd 128 --heads 4 --seq 256 --vocab 1024 --stages 6 --steps 1 --hours 2 --save ~/Desktop/child_curriculum.bin
```
`make_curriculum.py FILE N PREFIX` sorts the conversations by a crude difficulty (average words per reply + half the number of turns) and cuts them into N tiers of equal size. You can also write the tiers yourself (for example one generator run with short answers, one with long). The log shows `tiers 2/3` (how many are open). Notes: the validation text is the END of the LAST tier, so early validation loss measures the finest tier and looks bad until it is unlocked; `--curriculum-ramp F` (TUI `/set curramp F`) changes how much of the run the tiers open over; `--curriculum` replaces `--data`.

TUI: `/curriculum tier1.txt tier2.txt tier3.txt`, then `/train`.

*How the tiers are used.* With K tiers, tier k (counting from 0) opens at `ramp x k / K` of the run (`--curriculum-ramp`, default 0.6): with 3 tiers they open at 0%, 20% and
40%. From then on batches come from all open tiers, the newest counting double. "Progress" is the same `sched` position the learning-rate curve uses, so `--start-frac` resumes a
curriculum at the right point. *Choosing tiers.* The helper tiers by reply length; better tiers are hand made: for example tier 1 = names, animals, colours, counting to ten;
tier 2 = sentences and addition; tier 3 = stories, subtraction, explanations (generate each with the `tools/gen_*.py` scripts and concatenate). Each tier should be at least a few
thousand tokens (a tier shorter than one context window is skipped). Whether a curriculum beats ordinary shuffled training for the child model has NOT been measured: compare with
`tools/retention_test.py` (example (g) in section 6).

*Curriculum and distillation together.* They answer different questions (what ORDER to learn new material in, and how far the model may DRIFT from what it knew), so they combine
naturally: curriculum on the new data, distillation against the model you started from (example (f) in section 6). Fresh model: curriculum only, because a random model has nothing worth distilling.

**Self-distillation: stay close to your past self.** `--distill L` snapshots the model when training starts (the TEACHER, frozen) and adds `L x KL(teacher || student)` to the loss, a spring that pulls the model back toward its old predictions on every batch. Use it when CONTINUING a trained model (a random model is a useless teacher). The log shows `kl X`: how far the model has drifted from the teacher (0 = identical). Costs about 30% more time and one extra copy of the weights.

```bash
./bin/stacked_gpt --load ~/Desktop/child_model.bin --data data/child_train_age6.txt --answer-only \
    --stages 6 --steps 1500 --lr 1e-3 --distill 0.5 --save ~/Desktop/child_age6.bin
```
Typical lambda 0.1 to 1 (bigger = remembers more, learns the new material less; measured on a tiny model: after 100 steps the drift `kl` was 0.25, 0.13 and 0.003 for lambda 0.01, 1 and 20). It also resists genuinely new facts where the old model was wrong, so combine it with replayed old text. TUI: `/distill 0.5`, `/distill off`; in `/teach` the lesson rows are NOT pulled toward the teacher, only the rehearsal rows.

### 2.5 Saving, loading and using a model

| Flag | Meaning | Default |
|---|---|---|
| `--save F` | save the model to file F after training | |
| `--load F` | load a model. Alone it just loads (no training). Give `--stages` AND `--steps` to continue training (stages default to its current depth; it grows if you ask for more layers) | |
| `--talk` | conversation loop in `User:` / `Assistant:` form; Ctrl-D quits. The model must have been trained on that layout. Add `--facts` to put matching facts from the fact table at the top of each prompt (section 2.4c) | |
| `--complete` (old name `--chat`) | prompt loop: each line is a fresh prompt and the model continues it (no memory between lines) | |
| `--temp F` | sampling temperature (lower = safer, higher = more random) | 0.8 |
| `--len N` | tokens to generate per reply | 200 |
| `--analyze [--eval-seqs N]` | ablation analysis of hidden units (needs the `--data` it was trained on); `--eval-seqs` default 4 | |
| `--tui` | start the text UI; `--script FILE` runs the commands in FILE first, then reads the keyboard | |
| `--selftest` | run consistency / gradient checks and exit | |

```bash
./bin/stacked_gpt --load ~/Desktop/child_model.bin --talk --temp 0.5 --len 120
```

### 2.6 Database (optional)

The default build has the database turned OFF (CMake option `USE_DB=OFF`; `CHANGES.md` explains it saves CPU). Build with
`cmake -S . -B build -DUSE_DB=ON` (needs libsqlite3-dev and libzstd-dev) to get: `--db F`, `--ingest FILES...`, `--db-stats`,
`--db-export F`, `--use-db` (train on text stored in the db), `--zstd-level 1..22` (default 10), and the fact table (`--fact`, `/fact`, section 2.4c, stored in the same `--db` file, default `stacked_gpt.db`). Database options need `--db`.
Without the database, use model files (`.bin`) everywhere.

---

## 3. TUI reference

Start: `./bin/stacked_gpt --tui` (flags `--batch`, `--accum`, `--lr`, `--temp`, `--len` set its starting values;
TUI defaults: steps 300, batch 8, lr 3e-3, temp 0.8, len 200). The prompt looks like `[talk | child_model.bin*] > `:
the mode, the model's file, and `*` if it has unsaved changes. Commands are case-insensitive. Lines not starting with `/`
go to the current mode: **chat** = a prompt to continue, **talk** = your turn in a conversation, **train** = a file path to train on.

**`--script FILE`**: runs the lines of FILE as if typed (echoed), then hands the keyboard to you. Example script: `sessions/train_dtsearch.txt`.

```bash
./bin/stacked_gpt --tui --script sessions/train_dtsearch.txt
```

| Command | What it does | Example |
|---|---|---|
| `/help` (`/?`) | list commands | `/help` |
| `/status` | model size, optimizer, tokens, save state, mode and all settings | `/status` |
| `/new [key=value ...]` | create a fresh model. Keys: `layers=4 embd=64 heads=4 seq=64 mixed=on vocab=512 window=32 stride=8 sink=2 optim=adam\|muon` (same rules as the flags; limit about 50M parameters) | `/new layers=6 embd=128 heads=4 seq=256 vocab=1024` |
| `/load <file.bin>` | load a model file | `/load ~/Desktop/child_model.bin` |
| `/save <file.bin>` | save to a file. With no argument and a model already tied to a file, saves there | `/save ~/Desktop/child_model.bin` |
| `/optim [adam\|muon]` | show or change the optimizer | `/optim muon` |
| `/grow <n> [copy]` | ADD n layers (no-ops, or copies of the old ones with `copy`) | `/grow 2 copy` |
| `/layers` | show the layer count | `/layers` |
| `/train [file\|folder] [hours]` | train on a file or folder now; with `hours`, keep going pass after pass until the time is up (then it checkpoints). With no argument it trains again on text already loaded; `/train 2` = 2 more hours on it. Without args and without loaded text it just enters train mode. Ctrl-C stops early | `/train "data/child_farm.txt" 2` |
| `/talk` | conversation mode: your line becomes `User: ...`, the model answers as `Assistant:`. Starts a fresh conversation | `/talk` |
| `/reset` | forget the conversation so far (talk mode) | `/reset` |
| `/complete` (old name `/chat`) | completion mode: the model continues whatever you type, with no User/Assistant and no memory between lines. Not a conversation: use `/talk` for that | `/complete` |
| `/replay <file>` | **new.** Load the original training text (and switch answer-only on) so `/teach` can rehearse on it and forget less. Use it **before** `/talk` | `/replay data/child_farm.txt` |
| `/distill <lambda>\|off` | **new.** self-distillation for the next `/train` and `/teach` (section 2.4d) | `/distill 0.5` |
| `/curriculum <f1> <f2> ..` | **new.** load text tiers, simplest first; `/train` then introduces them gradually (`/set curramp F`) | `/curriculum t1.txt t2.txt t3.txt` |
| `/fact set <key> <value>` and `/fact del\|list\|clear\|on\|off\|test` | **new.** the fact table (needs a `-DUSE_DB=ON` build, section 2.4c): `set` stores a fact (optionally `/fact set key value \| kw1,kw2` for custom keywords), `on` puts matching facts at the top of each `/talk` prompt (off by default), `test <question>` shows what would be pulled in | `/fact set name Casey` |
| `/lora <rank> [alpha]` | **new.** Freeze the model and train LoRA adapters: from now on `/train` and `/teach` change only the adapter. `/lora` alone shows the status; `/lora off` discards it and restores the base weights; `/lora merge` makes it permanent (then `/save`); `/lora save <file>` / `/lora load <file>` keep the adapter as a small file. `/save` while LoRA is on writes the merged model | `/lora 8` |
| `/teach <correct answer>` | **new.** The last reply was wrong: replace it with this answer and learn it | `/teach A cow says moo.` |
| `/teach <question> \| <answer>` | **new.** Teach a new pair directly (note the `\|` separator) | `/teach What is your cat called? \| My cat is called Pip.` |
| `/set <name> <value>` | change a setting (table below) | `/set temp 0.5` |
| `/quit` (`/exit`) | leave (asks first if there are unsaved changes) | `/quit` |

`/set` names: `steps N` (steps per `/train`, no hours), `lr F`, `batch N` (1..256), `temp F`, `len N` (1..5000),
`layerdecay F`, `checkpoint N` (0 = off), `val F` (0 to <0.5), `valbatches N`, `answeronly 0|1`, `reverse 0|1`,
`startfrac F` (0 to <1: begin the cosine learning-rate decay this far along, to resume without the full rate; 0 = off),
`curramp F` (0 to 1: the share of a run over which curriculum tiers are introduced, 0 = default 0.6).
Set `answeronly` and `reverse` BEFORE `/train`.

Database-only commands (only in a `-DUSE_DB=ON` build; otherwise they print "not available"): `/list-models` (also `/list`, `/models`), `/fact`, `/delete-model <id>`,
`/ingest <files>`, `/save [id] [name]`, `/load <id>`, `/train db`.

**How `/teach` works.** It really changes the weights. It builds a `User: q / Assistant: a` turn and takes up to 120 small
gradient steps (learning rate = 0.3 x your `lr`), showing that turn over and over, half of every batch. The rest of each
batch is rehearsal: windows of the original text if you used `/replay`, plus one earlier taught turn. Only the answer is
trained on. It stops early once the loss on the taught answer is under 0.1, and prints `learned: loss A -> B in N steps`.
The conversation history is updated to the corrected turn. `/save` keeps what was taught.

---

## 4. Talk mode walkthrough

**The format.** A base model only continues text. For `--talk` and `/talk`, your line is wrapped as

```
User: <what you typed>
Assistant:
```

and the model writes from there. It stops when it starts a new `\nUser:` or a blank line. Finished turns are kept as
history so later questions see earlier ones; the oldest turns are dropped to stay near the context length (`--seq`).

**Why training must use that layout.** The model has no idea it is an "assistant". It only does so if the training text
is full of `User:` / `Assistant:` lines. `data/child_farm.txt` is exactly that.

**Why `--answer-only`.** In the child data the parent is `User` and the child is `Assistant`. With `--answer-only` the loss
counts only the child's words, so the model learns to answer like the child instead of also learning to imitate the parent.

**Teach it something and check it stuck**

```text
./bin/stacked_gpt --tui
/load ~/Desktop/child_model.bin
/replay data/child_farm.txt
/talk
What is your cat called?              <- model answers something wrong or unsure
/teach My cat is called Pip.          <- fixes that reply (or: /teach What is your cat called? | My cat is called Pip.)
/reset
What is your cat called?              <- ask again in the same words; should now say Pip
/save ~/Desktop/child_model.bin
```

Check that it stuck by asking again in the same wording, then in a slightly different wording, then asking an unrelated
farm question to see whether old knowledge survived. After `/save`, `--load ... --talk` should still know it.

---

## 5. Example data and tools (what actually exists)

| Path | What it is |
|---|---|
| `data/child_farm.txt` | generated corpus (about 4.8 MB): a 5 to 6 year old on a farm talking with a parent: farm facts, basic math, honesty, admitting "I do not know", obedience and asking "why", first-grade grammar. Format: `User:` (parent) / `Assistant:` (child), blank line between conversations |
| `tools/gen_child_dialog.py` | regenerates that corpus. `python3 tools/gen_child_dialog.py N_CONVERSATIONS OUT_FILE SEED` (defaults 6000, `data/child_farm.txt`, 1). Math answers are computed so they are always right; the child says it does not know rather than invent |
| `data/life_story_age5.txt`, `data/life_story_age6.txt`, `data/life_story_age7.txt` | the child's "memories": the same fixed life story (name Casey, family, pets, 11 events at ages 3 to 5; age 6 adds 5 more, age 7 adds 6 more) told in many question styles, plus honest "I have never been there" and "I do not remember" answers |
| `tools/gen_life_story.py` | regenerates them. `python3 tools/gen_life_story.py AGE N_CONVERSATIONS OUT_FILE SEED` (AGE 5, 6 or 7; defaults 5, 3000, `data/life_story_age5.txt`, 1). To make the model "grow older": train on `data/child_farm.txt` plus the age-5 file, then continue the saved model (`--load`) on the age-6 file. Keep the facts unchanged between runs so a small model can remember them |
| `data/school_grade2.txt` (age 6), `data/school_grade3.txt` (age 7) | schoolwork: 2nd grade math (carrying and borrowing, place value, coins, clock) and grammar (sentence types, plurals, past tense, contractions, homophones); 3rd grade times tables, division, fractions, rounding, perimeter and area, change, grammar (subject and predicate, pronouns, tenses, prefixes), short reading passages, science, plus why-chains, honesty and "I do not know". Says nothing about the child's grade, teacher or age, so it can be replayed later |
| `tools/gen_school_dialog.py` | regenerates them. `python3 tools/gen_school_dialog.py GRADE(2 or 3) N_CONVERSATIONS OUT_FILE SEED` (defaults: 4000, `data/school_grade<GRADE>.txt`, 1) |
| `data/child_train_age6.txt`, `data/child_train_age7.txt` | ready-made mixes. age 6: life story (age 6) + 2nd grade + baseball + farm. age 7: life story (age 7) + 3rd grade + 2nd grade + baseball + farm. The age 5 life story is left out on purpose, because it says "I am five" |
| `data/baseball.txt` | baseball talk for the 5 year old (T-ball on Saturdays, team the Cedar Falls Hawks, Daddy helps coach, Sam pitches in Little League): rules, equipment, counting runs, outs and innings (computed), helmet and bat safety with the reason why, sportsmanship, honesty about misses and strikeouts, "I do not know" about baseball trivia |
| `tools/gen_baseball_dialog.py` | regenerates it. `python3 tools/gen_baseball_dialog.py N_CONVERSATIONS OUT_FILE SEED` (defaults 3000, `data/baseball.txt`, 1) |
| `data/child_train_age5.txt`, `data/child_train_stage2.txt` | ready-made training files: farm + age-5 life story (the 2-hour run), and baseball + life story + farm (stage 2: new topic plus a rehearsal of the old ones) |
| `data/facts_dialog.txt`, `tools/gen_fact_dialog.py` | training dialogue with a `Facts:` line (section 2.4c), one sample per conversation turn, built exactly like the run-time prompt; `tools/check_fact_match.py` compares the Python and C fact selection |
| `tools/make_curriculum.py` | `python3 tools/make_curriculum.py FILE N PREFIX`: split a dialogue file into N coarse-to-fine tiers (section 2.4d) |
| `tools/retention_test.py` | `tools/retention_test.py MODEL.bin [MORE.bin ...] [--verbose]`: fixed questions, scores a model (or several side by side) on whether it still knows the older material. See section 2.4b |
| `tools/qrun.sh` | `tools/qrun.sh [-n LINES] NAME command...` runs a command, keeps the whole output in `logs/NAME.log`, and prints only exit status, time, any errors, first/last loss line and the last 8 lines. Good for long training |
| `tools/budget_claude.py` | spending guard for Anthropic API calls (counts tokens first, refuses over-limit calls, caps reply length, keeps a ledger). Only matters if you make API calls; `--status`, `--dry-run` are free. Training itself never uses it |
| `corpus.txt` | about 141 MB of plain text, the combined shuffled output of converting `corpus_txt/` |
| `corpus_txt/` | the converted `.txt` files, one sub-folder per source collection (13 entries) |
| `scripts/` | helper scripts: `build.sh`, `smoke.sh` (about 10 s end-to-end check), `snapshot.sh`, `convert_corpus.sh`, `compare_optimizers.sh`, `profile.sh`; see `scripts/README.md` |
| `sessions/train_dtsearch.txt` | example TUI script for `--script` (staged training, then `/save`, `/chat`, which still works as an alias of `/complete`) |
| `models/` | currently empty; a place for saved `.bin` models |
| `logs/` | training logs (`child_run1.log`) |

Long run with a small log:

```bash
tools/qrun.sh child1 ./bin/stacked_gpt --data data/child_farm.txt --answer-only --hours 2 --stages 6 --steps 1 --save ~/Desktop/child_model.bin
grep -n "val" logs/child1.log | tail -5
```

---

## 6. Worked examples

Training is local CPU code: it uses **no Anthropic tokens**.

**(a) Train a small model from scratch on the child corpus**

```bash
./bin/stacked_gpt --data data/child_farm.txt --answer-only \
  --embd 128 --heads 4 --seq 256 --vocab 1024 --batch 8 \
  --stages 2,4,6 --steps 300,300,600 --init copy --save models/child_small.bin
```

**(b) A 2-hour timed run**

```bash
./bin/stacked_gpt --data data/child_farm.txt --answer-only --embd 128 --heads 4 --seq 256 --vocab 1024 \
  --batch 8 --stages 6 --steps 1 --hours 2 --checkpoint 1000 --save ~/Desktop/child_model.bin
```

One stage of 6 layers; `--steps 1` is only there to match `--stages` and is ignored; a checkpoint every 1000 steps and a
final one at the end go to `~/Desktop/child_model.bin`.

**(c) Chat with the saved model**

```bash
./bin/stacked_gpt --load ~/Desktop/child_model.bin --talk --temp 0.6
```

**(d) In the TUI: load, replay, talk, teach, save**

```text
./bin/stacked_gpt --tui
/load ~/Desktop/child_model.bin
/replay data/child_farm.txt
/talk
Do you like the ducks?
/teach Yes, I like the ducks. They splash in the pond.
/save ~/Desktop/child_model.bin
```

**(e) A fresh model with a curriculum (coarse to fine)**

```bash
python3 tools/make_curriculum.py data/child_train_age5.txt 3 data/age5_tier     # makes data/age5_tier1.txt .. tier3.txt
./bin/stacked_gpt --curriculum data/age5_tier1.txt,data/age5_tier2.txt,data/age5_tier3.txt --answer-only \
  --embd 128 --heads 4 --seq 256 --vocab 1024 --batch 8 --stages 10 --steps 1 --hours 2 --checkpoint 1000 \
  --save ~/Desktop/child_model_10L.bin
```
A new 10-layer model (all layers from the start, one stage because a timed run uses one stage). In the log, `tiers 1/3` becomes `2/3` at
20% of the run and `3/3` at 40% (`sched` 20% and 40%). Tier 1 holds the simplest conversations (short replies), tier 3 the most detailed. To keep a long run out of the way
of your terminal use `tools/qrun.sh NAME <command>` (section 5): the full log goes to `logs/NAME.log`.

**(f) Grow up: continue a trained model with curriculum + self-distillation**

```bash
python3 tools/make_curriculum.py data/child_train_age6.txt 3 data/age6_tier
./bin/stacked_gpt --load ~/Desktop/child_model.bin \
  --curriculum data/age6_tier1.txt,data/age6_tier2.txt,data/age6_tier3.txt --answer-only \
  --stages 6 --steps 1 --hours 1 --lr 1e-3 --distill 0.5 --checkpoint 1000 \
  --save ~/Desktop/child_model_age6_distill.bin
python3 tools/retention_test.py ~/Desktop/child_model.bin ~/Desktop/child_model_age6_distill.bin     # did it keep age 5?
```
Here the curriculum orders the NEW material (age 6) coarse to fine, and `--distill 0.5` keeps the model close to the age-5 model it started from (the teacher is
a snapshot taken when the run starts, so this only makes sense when continuing a trained model). Watch `kl` in the log: it starts at 0 and rises as the model
drifts from its teacher; if it rises fast and the retention test drops, raise `--distill`; if the new material is not learned, lower it. The same session in the TUI:

```text
./bin/stacked_gpt --tui
/load ~/Desktop/child_model.bin
/curriculum data/age6_tier1.txt data/age6_tier2.txt data/age6_tier3.txt
/set answeronly 1
/set lr 0.001
/distill 0.5
/train "" 1                 (train on the loaded tiers for 1 hour; or /set steps 3000 and /train)
/save ~/Desktop/child_model_age6_distill.bin
```

**(g) Compare ways of continuing (what the guide recommends measuring)**

Run the same age-6 data three or four ways from the same starting model (plain; `--lora-r 8 --lr 1e-3`; `--distill 0.5`; `--curriculum`), saving to different
files, then `python3 tools/retention_test.py start.bin plain.bin lora.bin distill.bin` prints PASS/fail per question and a score per topic for every model side by side.

**Continue training a saved model** (resume after a checkpoint or add more training):

```bash
./bin/stacked_gpt --load ~/Desktop/child_model.bin --data data/child_farm.txt --answer-only --steps 1 --hours 1 --save ~/Desktop/child_model.bin
```

---

## 7. Troubleshooting and tips

- **`--seq` must fit a whole conversation.** The model only sees the last `--seq` tokens; if conversations are longer, it never sees a question with its answer. The child corpus used `--seq 256`.
- **What do the percentages mean?** `conf` is `100 x exp(-loss)`, the average probability the model gave the right token, and `acc` is how often its top choice was right (see "Reading the training log"). They are easier to read than the raw loss, which is a natural-log number.
- **Loss vs val loss.** `loss` is noisy (one batch). `val` is held out text. If loss falls while val rises, the model is memorising; trust val. Very small data may be too short to hold out (set `--val-frac 0` or `--val-batches 0` to turn it off).
- **Training text too short** errors mean fewer than `seq + 2` tokens: use more text or a smaller `--seq`.
- **Temperature.** `--temp` / `/set temp`: lower (0.3 to 0.6) gives steadier answers, higher gives more varied and more wrong ones. Reply length is `--len` / `/set len`.
- **Not behaving like an assistant?** The model was not trained on `User:` / `Assistant:` text. Use `/complete` for plain continuation instead.
- **A tiny model forgets or mixes up facts after `/teach`.** Teach in one consistent wording, teach one thing at a time, `/replay` the original corpus first, and check older facts afterwards. Teaching the same thing in several different wordings costs extra memory the small model may not have.
- **Distill, LoRA and curriculum need a trained model or tiers.** `--distill` on a freshly created model uses a random model as its teacher (pointless); `--lora-r` is for adding to a trained model, not for training from scratch; `--curriculum` replaces `--data`, and early validation loss looks bad because it measures the last (finest) tier.
- **`/fact` or `--fact` says "no database support".** Rebuild with `-DUSE_DB=ON` (section 1). A model trained before the fact table existed should keep `/fact off` (the default), or the extra `Facts:` line confuses it.
- **Do not edit the model while training**: Ctrl-C in the TUI stops training cleanly (and checkpoints if checkpoints are on).
- **`--load` ignores shape and attention flags**, and a loaded model keeps its own optimizer unless you pass `--optim`.
- **Unsaved changes.** The TUI prompt shows `*`; `/save` before `/quit`, `/load` or `/new` (it asks for confirmation otherwise).

---

## 8. Cookbook: commands, TUI sessions, and what to expect

Every example below was RUN for this guide (tiny models so each takes seconds; the real child model where it matters), and the output is
copied from the run, with the long middle of training logs shortened to `...`. Your numbers will differ a little (random initialization), the
shape of the output will not. Paths are shortened (`tiny.bin` stands for any model file you saved). Lines starting with `$` are what you type in the shell;
lines starting with `[cmd | ...] >` are the TUI prompt followed by what you type.

A tiny model (width 32, 4 layers) trained for 100 steps on 300 KB of text produces gibberish: that is expected and is the point of the examples, they show the
MECHANICS. The real child model is used for the conversation examples.

![The training loop and where each idea plugs in](docs/images/ideas_map.svg)

### 8.1 Command line

**1. Check the build** (about a minute at full speed). Always run this after changing code or building:

```text
$ nice -n 19 bin/stacked_gpt --selftest
activation derivatives (6 types): worst relative error 5.84e-10, 0 bad
sparse pattern: 85150 (query, config) cases against brute force, 0 bad
tokenizer: 35 merges, 1852 bytes -> 539 tokens (3.44x), roundtrip ok, 0 bad
model file roundtrip (config + tokenizer + weights): ok
layer-wise lr: multipliers 0.0625 0.25 0.5 1 1 (want 0.0625 0.25 0.5 1 1), ok
answer mask: replies marked exactly, 0 bad
  ...
[mixed/sparse] kv-cache check: max relative logit difference vs full forward 0.00e+00
[mixed/sparse] rebase check:   11 tokens through a context of 8 (cache holds 7): relative logit difference 0.00e+00
[mixed/sparse] window=T check: |dense loss - window=T loss| = 0.00e+00
SELFTEST PASSED
```
It prints one line per check (gradients against finite differences, identity growth, KV cache, LoRA, distillation ...) and ends with `SELFTEST PASSED`. Anything else means do not trust the build.

**2. Train a tiny model in two stages (progressive stacking) and save it**

```text
$ nice -n 19 bin/stacked_gpt --data farm_small.txt --answer-only --embd 32 --heads 2 --seq 64 --vocab 300 --batch 4 --stages 2,4 --steps 100,100 --init copy --save tiny.b
model: 4 layers max, width 32, vocab 300, 0.06M params, 191390 tokens of data
=== stage 1: 2 layers active, 0.04M trainable params, 6.5 MB activations ===
  [d2] step 1/100 sched 0.0% lr 6.00e-05 loss 5.7073 (conf 0.3%, acc 3.0%)  val 5.7066 (conf 0.3%)  gnorm 2.21 (max 2.21, clipped 100%)
  [d2] step 51/100 sched 50.0% lr 1.65e-03 loss 4.0810 (conf 1.7%, acc 9.5%)  val 4.1101 (conf 1.6%)  gnorm 0.88 (max 2.54, clipped 28%)
  [d2] step 100/100 sched 99.0% lr 3.01e-04 loss 3.7939 (conf 2.3%, acc 18.8%)  val 3.8185 (conf 2.2%)  gnorm 1.02 (max 2.03, clipped 30%)
=== stage 2: 4 layers active, 0.06M trainable params, 9.2 MB activations ===
  ...
Useriht.
Userm.ssiaioteell.
User: Iank you fa?: itiit: _bok. nirleihe I fek, aoulln.
User::: I?M.
:heey tht me.Users Y pdee a ant der..User::: te. the aneeete st  isoe. I *?isll you.
User: I pt han.
User: tr at. an
 a t.d 
```
What to look for: `bpe: learned N merges` (the tokenizer is learned from your text first), then `=== stage 1: 2 layers ...` and `=== stage 2: 4 layers ...` (the model grew; with `--init copy` the new layers start as copies), loss lines every 50 steps that should fall, and `saved ...`. The `conf` column is `100 x exp(-loss)`: random guessing on this vocabulary is about 0.3%.

![Progressive stacking](docs/images/stacking.svg)

**3. Talk to the real child model** (questions piped in; interactively you type them and press Enter, Ctrl-D quits)

```text
$ bash -c printf 'What is your name?\nWhat does a cow say?\nWhat is the capital of France?\nGo clean your room.\n' | nice -n 19 bin/stacked_gpt --load ~/Desktop/child_mod
loaded ~/Desktop/child_model.bin: 6 layers, width 128, context 256, vocab 1024
Talk to the model (User:/Assistant: format). Ctrl-D quits.
You: Assistant: My name is Casey.
You: Assistant: A cow says moo!
You: Assistant: I do not know. I have not learned that yet. Do you know?
You: Assistant: Why do I have to growty.
You: 
```
Expect: training-style questions are answered fluently (`My name is Casey.`); a question it was never taught is the interesting case (the honest answer is `I do not know`, a wrong confident answer shows memorization); an instruction should draw a why-question. Lower `--temp` (0.2 to 0.5) gives steadier answers, higher gives more variety and more mistakes. Each `--talk` line is a turn of ONE conversation (earlier turns stay in the prompt).

**4. Plain text continuation** (`--complete`: no User/Assistant, no memory between lines)

```text
$ bash -c printf 'A cow says\n' | nice -n 19 bin/stacked_gpt --load ~/Desktop/child_model.bin --complete --temp 0.5 --len 40
loaded ~/Desktop/child_model.bin: 6 layers, width 128, context 256, vocab 1024
Type some text and press Enter; the model continues it. Ctrl-D quits.
>  maa!
User: Nana is a baby calf.
User: Can I will thirsty.
User: Yes, Daddy warm and had a baby c
> 
```
The model simply continues the text, in whatever style it was trained on. Use `--talk` for conversation.

**5. Resume without jumping back to the full learning rate** (`--start-frac`)

```text
$ nice -n 19 bin/stacked_gpt --load tiny.bin --data farm_small.txt --answer-only --stages 4 --steps 60 --start-frac 0.5 --lr 3e-3
loaded tiny.bin: 4 layers, width 32, context 64, vocab 300
model: 4 layers max, width 32, vocab 300, 0.06M params, 191390 tokens of data
=== stage 1: 4 layers active, 0.06M trainable params, 18.5 MB activations ===
  learning-rate schedule starts at 50.0% of the cosine decay (lr factor 0.550)
  [d4] step 1/60 sched 50.0% lr 1.03e-04 loss 3.2176 (conf 4.0%, acc 22.4%)  val 3.3526 (conf 3.5%)  gnorm 1.13 (max 1.13, clipped 100%)
  [d4] step 51/60 sched 91.7% lr 3.46e-04 loss 3.1998 (conf 4.1%, acc 22.9%)  val 3.2036 (conf 4.1%)  gnorm 1.36 (max 1.50, clipped 56%)
  ...
User: gorxouns sce ay.
,, Yrtt the a an.
User: User:
User: haShnnealke co woo mle cd,t nne.
User: Oas vay
User: Oorcc
```
The line `learning-rate schedule starts at 50.0% ...` and the first `lr` (about half of `--lr`) show the cosine curve began halfway. Without `--start-frac` the rate would restart at the top and could knock a nearly finished model off its minimum. Take the value from the `sched X%` in the old log (X / 100).

**6. LoRA: teach new text without touching the base weights**

```text
$ nice -n 19 bin/stacked_gpt --load tiny.bin --data base_small.txt --answer-only --stages 4 --steps 60 --lr 2e-3 --lora-r 4 --lora-save base.lora --save tiny_lora_merged.
loaded tiny.bin: 4 layers, width 32, context 64, vocab 300
LoRA on: rank 4, alpha 8, 16 matrices, 0.008M trainable adapter params (the base weights are frozen)
model: 4 layers max, width 32, vocab 300, 0.06M params, 159878 tokens of data
=== stage 1: 4 layers active, 0.01M trainable params, 18.5 MB activations ===
  [d4] step 1/60 sched 0.0% lr 1.25e-04 loss 3.3257 (conf 3.6%, acc 18.8%)  val 3.4201 (conf 3.3%)  gnorm 0.28 (max 0.28, clipped 0%)
  [d4] step 51/60 sched 83.3% lr 3.21e-04 loss 3.3146 (conf 3.6%, acc 19.4%)  val 3.4015 (conf 3.3%)  gnorm 0.19 (max 0.51, clipped 0%)
  ...
User: kr anld. lor Yc a nn.
 witeev. itrahal Iitu lce>iap you I? a Yho fre fll e.
User:
User::User: Ier d.
User: ay.
User:  sae wacgod is, ew. Ig.
User: Tak.
User:  wgot ? fe A A I
```
`LoRA on: rank 4 ... adapter params` is the small trainable part (a fraction of the model); the base weights stay frozen. Afterwards you have the small adapter file (`--lora-save`) and the merged model (`--save`). Because the adapter starts at zero, the very first loss equals the old model's loss.

![LoRA](docs/images/lora.svg)

![Which weights get adapters](docs/images/lora_where.svg)

**7. Self-distillation: stay close to the model you started from**

```text
$ nice -n 19 bin/stacked_gpt --load tiny.bin --data base_small.txt --answer-only --stages 4 --steps 60 --lr 2e-3 --distill 1.0
loaded tiny.bin: 4 layers, width 32, context 64, vocab 300
model: 4 layers max, width 32, vocab 300, 0.06M params, 159878 tokens of data
=== stage 1: 4 layers active, 0.06M trainable params, 18.5 MB activations ===
  self-distillation on: lambda 1, the teacher is a frozen copy of the model as it is now
  [d4] step 1/60 sched 0.0% lr 1.25e-04 loss 3.3164 (conf 3.6%, acc 17.4%) kl 0.000  val 3.4165 (conf 3.3%)  gnorm 1.09 (max 1.09, clipped 100%)
  [d4] step 51/60 sched 83.3% lr 3.21e-04 loss 3.1071 (conf 4.5%, acc 27.3%) kl 0.063  val 3.1248 (conf 4.4%)  gnorm 0.96 (max 1.85, clipped 54%)
  ...
User: Mae gs thcnm.
User: I. I gle qe t bet I belnay.  then,.
User: I. Iee.
User: I runn lt cod fapevore an, w whiocerer:
dein Ifa do do.
User: I ph air tlnk. I fhey yz t fall.
User: I.
User: I lte  theay vd ous. gt 
```
`self-distillation on: lambda 1 ...` appears at the start and every log line has a `kl` value: how far the model has drifted from its frozen teacher (0 = identical). Larger `--distill` keeps `kl` smaller and learns the new text less; on a tiny model, lambda 0.01 / 1 / 20 gave `kl` 0.25 / 0.13 / 0.003 after 100 steps.

![Self-distillation](docs/images/distill.svg)

**8. Curriculum: coarse to fine** (tiers made with `tools/make_curriculum.py`)

```text
$ nice -n 19 bin/stacked_gpt --curriculum t1.txt,t2.txt,t3.txt --answer-only --embd 32 --heads 2 --seq 64 --vocab 300 --batch 4 --stages 2 --steps 120
curriculum: 3 tiers, coarse to fine: t1.txt (79 KB) t2.txt (105 KB) t3.txt (107 KB)
curriculum tiers in tokens: 51412 69148 70832
model: 2 layers max, width 32, vocab 300, 0.04M params, 191392 tokens of data
=== stage 1: 2 layers active, 0.04M trainable params, 6.5 MB activations ===
  curriculum: 3 tiers, coarse to fine, introduced over the first 60% of the run
  [d2] step 1/120 sched 0.0% lr 6.00e-05 tiers 1/3 loss 5.7000 (conf 0.3%, acc 0.9%)  val 5.6842 (conf 0.3%)  gnorm 2.05 (max 2.05, clipped 100%)
  [d2] step 51/120 sched 41.7% lr 2.00e-03 tiers 3/3 loss 4.0385 (conf 1.8%, acc 10.2%)  val 4.0931 (conf 1.7%)  gnorm 0.64 (max 2.49, clipped 46%)
  [d2] step 101/120 sched 83.3% lr 4.81e-04 tiers 3/3 loss 3.7352 (conf 2.4%, acc 14.1%)  val 3.7500 (conf 2.4%)  gnorm 1.28 (max 2.28, clipped 48%)
  ...
Userw t Iores.haou.User:.User?
 Itvrtrouinee thellesode l w,g Tld aetoo a doto w l deye.
User?!emmo ntO anesea we.ooeneskyke o7dnin?ale.Netta }:evuls.qoe s cirt w l seo whhathemanites tort .
User: I.ateuchehnit.
Userl wititse fodk.
UserUser:
User: .
User:nlllsttr
```
Watch `tiers 1/3` become `2/3` and `3/3` as `sched` passes 20% and 40%. Validation loss measures the LAST tier, so it looks high at first. The tier sizes (in tokens) are printed once at the start.

![Curriculum](docs/images/curriculum.svg)

**9. The fact table from the command line** (needs a build with `-DUSE_DB=ON`)

```text
$ bash -c bin/stacked_gpt --db ex.db --fact name=Casey --fact age=six --fact teacher='Mr. Davis' --fact brother=Sam --fact brother_age=ten; bin/stacked_gpt --db ex.db --f
facts in ex.db:
  name           = Casey                        (keywords: name,called,who are you)
  age            = six                          (keywords: old,age,birthday)
  teacher        = Mr. Davis                    (keywords: teacher)
  brother        = Sam                          (keywords: brother)
  brother_age    = ten                          (keywords: brother)
Facts: name=Casey
Facts: name=Casey; age=six; brother=Sam; brother_age=ten
(no facts match this question: the prompt gets no Facts line)
facts in ex.db:
  name           = Casey                        (keywords: name,called,who are you)
  teacher        = Mr. Davis                    (keywords: teacher)
  brother        = Sam                          (keywords: brother)
  brother_age    = ten                          (keywords: brother)
```
The first call stores facts and lists them. `--facts-show` previews what a question pulls in: 'What is your name?' selects `name`; 'How old is he?' with the previous question 'What is your brother called?' selects `name`, `age`, `brother` and `brother_age`: `old` matches `age`, the previous question's `brother` matches two facts, and its word `called` also matches `name`, an accidental extra match that shows how crude keyword matching is (the training data contains such cases so the model learns to ignore unneeded facts); a farm question selects nothing, so the prompt gets no Facts line. To use facts in a conversation: `--load model.bin --talk --facts` (the model must have been trained on `data/facts_dialog.txt`).

![Facts retrieval](docs/images/facts.svg)

**10. Did the model keep what it knew?** (`tools/retention_test.py`, one column per model)

```text
$ python3 tools/retention_test.py ~/Desktop/child_model.bin tiny.bin --set core | tail -12
PASS  fail   [core] What is your name?
PASS  fail   [core] Where do you live?
PASS  fail   [core] What does a cow say?
PASS  fail   [core] How many legs does a cow have?
PASS  fail   [core] Where do potatoes grow?
PASS  fail   [core] What is your brother's name?
child_model.bin: 6/6   (core 6/6)
tiny.bin: 0/6   (core 0/6)
```
`PASS`/`fail` per question, one column per model file, and a score per topic at the end. Run it on the model before and after a new stage: a drop on `core` or `math` means forgetting. `--verbose` shows the answers.

**11. A mistyped flag stops immediately**

```text
$ bin/stacked_gpt --bogus
unknown or incomplete argument: --bogus
```
Unknown flags and flags missing their value are errors, never silently ignored.

### 8.2 The text UI (`--tui`)

Start it with `./bin/stacked_gpt --tui --db models.db` (the `--db` file is only used for the model database and the fact table). Everything below was typed into it.

**A. Create, train, talk, save**

```text
stacked_gpt text UI. Models are stored compressed in ex.db. Type /help for commands.
[cmd | no model] > /status
Type a command (try /help). Use /talk to talk to the model or /train to teach it.
[cmd | no model] > /new layers=2 embd=32 heads=2 seq=64 vocab=300
database: ex.db
model: none (use /new or /load <id>)
mode: command
settings: steps=300 lr=0.003 batch=8 temp=0.8 len=200
training extras: layerdecay=1 checkpoint=0 val=0.01 valbatches=4 answeronly=0 reverse=0 startfrac=0 distill=0 curriculum_tiers=0
[cmd | no model] > /status
new model: 2 layers, width 32, 2 heads, context 64 tokens, vocab 300, sparse attention, activations gelu, 0.04M params.
optimizer: AdamW
BPE merges are learned from the first text you /train on. /train it, then /save.
[cmd | unsaved*] > /train farm_small.txt
database: ex.db
model: 2 layers, width 32, 2 heads, context 64 tokens, activations gelu, 0.04M params
optimizer: AdamW
tokens: vocab 300, 0 BPE merges (learned from the first text you /train on)
attention: sparse, window 32 + sink 2 + every 8-th token
saved as: not saved yet
mode: command
settings: steps=300 lr=0.003 batch=8 temp=0.8 len=200
training extras: layerdecay=1 checkpoint=0 val=0.01 valbatches=4 answeronly=0 reverse=0 startfrac=0 distill=0 curriculum_tiers=0
[cmd | unsaved*] > /set steps 80
training on 191390 tokens for 300 steps (Ctrl-C stops early)...
=== train: 2 layers active, 0.04M trainable params, 13.0 MB activations ===
  [d2] step 1/300 sched 0.0% lr 6.00e-05 loss 5.7067 (conf 0.3%, acc 1.8%)  val 5.6968 (conf 0.3%)  gnorm 1.79 (max 1.79, clipped 100%)
  [d2] step 51/300 sched 16.7% lr 2.82e-03 loss 3.9636 (conf 1.9%, acc 10.0%)  val 3.9671 (conf 1.9%)  gnorm 1.13 (max 1.95, clipped 20%)
  [d2] step 101/300 sched 33.3% lr 2.33e-03 loss 3.2570 (conf 3.9%, acc 22.1%)  val 3.2248 (conf 4.0%)  gnorm 1.16 (max 3.83, clipped 22%)
  [d2] step 151/300 sched 50.0% lr 1.65e-03 loss 2.9676 (conf 5.1%, acc 24.4%)  val 2.8851 (conf 5.6%)  gnorm 0.95 (max 1.97, clipped 60%)
  [d2] step 201/300 sched 66.7% lr 9.75e-04 loss 2.7488 (conf 6.4%, acc 24.4%)  val 2.7549 (conf 6.4%)  gnorm 1.02 (max 1.77, clipped 82%)
  [d2] step 251/300 sched 83.3% lr 4.81e-04 loss 2.7671 (conf 6.3%, acc 27.7%)  val 2.7062 (conf 6.7%)  gnorm 2.36 (max 2.36, clipped 96%)
  [d2] step 300/300 sched 99.7% lr 3.00e-04 loss 2.5881 (conf 7.5%, acc 28.3%)  val 2.6652 (conf 7.0%)  gnorm 1.63 (max 1.89, clipped 100%)
trained 300 steps. Use /save to keep this model.
[train | unsaved*] > /train
steps = 80
[train | unsaved*] > /talk
training on 191390 tokens for 80 steps (Ctrl-C stops early)...
=== train: 2 layers active, 0.04M trainable params, 13.0 MB activations ===
  [d2] step 1/80 sched 0.0% lr 1.43e-04 loss 2.5693 (conf 7.7%, acc 29.5%)  val 2.6642 (conf 7.0%)  gnorm 1.12 (max 1.12, clipped 100%)
  [d2] step 51/80 sched 62.5% lr 1.13e-03 loss 2.6416 (conf 7.1%, acc 27.3%)  val 2.6271 (conf 7.2%)  gnorm 1.71 (max 2.82, clipped 100%)
  [d2] step 80/80 sched 98.8% lr 3.01e-04 loss 2.4782 (conf 8.4%, acc 31.8%)  val 2.5682 (conf 7.7%)  gnorm 1.15 (max 2.03, clipped 100%)
trained 80 steps. Use /save to keep this model.
[train | unsaved*] > What does a cow say?
talk mode: each line you type is sent as 'User: ...' and the model answers as 'Assistant:'.
It only behaves like an assistant if it was trained on text in that layout. /reset forgets the conversation.
[talk | unsaved*] > /save tui_model.bin
Assistant: A fond is it dite a tound a peing wor a barn Itt giming qrakanf.
[talk | unsaved*] > /quit
saved tui_model.bin (0.3 MB)
[talk | tui_model.bin] > 
```
`/new` makes an untrained model (`*` in the prompt means unsaved changes). `/train FILE` learns the tokenizer from the text, trains `steps` steps and prints the same log as the command line; `/set steps N` changes how long. After `/talk` your lines become `User: ...` and the model answers as `Assistant:`. `/save FILE.bin` clears the `*`.

**B. Teach it during a conversation** (`/replay`, `/teach`)

```text
stacked_gpt text UI. Models are stored compressed in ex.db. Type /help for commands.
[cmd | no model] > /load tiny.bin
Type a command (try /help). Use /talk to talk to the model or /train to teach it.
[cmd | no model] > /replay farm_small.txt
loaded tiny.bin: 4 layers, width 32, context 64, activations gelu
[cmd | tiny.bin] > /talk
replay text loaded: /teach will now rehearse on it so old knowledge is kept
[cmd | tiny.bin] > What is your cat called?
talk mode: each line you type is sent as 'User: ...' and the model answers as 'Assistant:'.
It only behaves like an assistant if it was trained on text in that layout. /reset forgets the conversation.
[talk | tiny.bin] > /teach What is your cat called? | My cat is called Pip.
Assistant:  wa'ieee:User: o a: I seo cain toirl.
[talk | tiny.bin] > What is your cat called?
learned: loss 3.247 -> 0.889 in 120 steps. Ask again to check; /save keeps it.
[talk | tiny.bin*] > /teach My cat is named Pip, and she is orange.
Assistant:  matht pite?it Piae ce My cap.
[talk | tiny.bin*] > /status
learned: loss 2.474 -> 0.330 in 120 steps. Ask again to check; /save keeps it.
[talk | tiny.bin*] > /quit
database: ex.db
model: 4 layers, width 32, 2 heads, context 64 tokens, activations gelu, 0.06M params
optimizer: AdamW
tokens: vocab 300, 44 BPE merges
attention: sparse, window 32 + sink 2 + every 8-th token
saved as: file tiny.bin (changed since saving)
mode: talk
settings: steps=300 lr=0.003 batch=8 temp=0.8 len=200
training extras: layerdecay=1 checkpoint=0 val=0.01 valbatches=4 answeronly=1 reverse=0 startfrac=0 distill=0 curriculum_tiers=0
[talk | tiny.bin*] > 
The current model has unsaved changes that quitting will discard. Continue? (y/N)
```
`/replay FILE` loads the original training text so teaching can rehearse on it (less forgetting). `/teach Q | A` (or `/teach A` to correct the last reply) really changes the weights: `learned: loss 5.x -> 0.0x in N steps` shows the loss on the taught answer falling until it is under 0.1. Ask the question again: the answer should now be the taught one. Nothing persists until `/save`; quitting with unsaved changes asks first (`y` quits).

**C. The fact table**

```text
stacked_gpt text UI. Models are stored compressed in ex.db. Type /help for commands.
[cmd | no model] > /fact set name Casey
Type a command (try /help). Use /talk to talk to the model or /train to teach it.
[cmd | no model] > /fact set teacher Mr. Davis
name = Casey
[cmd | no model] > /fact set brother Sam
teacher = Mr. Davis
[cmd | no model] > /fact set brother_age ten
brother = Sam
[cmd | no model] > /fact list
brother_age = ten
[cmd | no model] > /fact test What is your name?
facts (off, /fact on to use them):
  name           = Casey                        (keywords: name,called,who are you)
  teacher        = Mr. Davis                    (keywords: teacher)
  brother        = Sam                          (keywords: brother)
  brother_age    = ten                          (keywords: brother)
[cmd | no model] > /fact test How old is your brother?
Facts: name=Casey
[cmd | no model] > /fact test What do cows eat?
Facts: brother=Sam; brother_age=ten
[cmd | no model] > /fact on
(no facts match: the prompt gets no Facts line)
[cmd | no model] > /fact del teacher
facts on: matching facts now go at the top of each /talk prompt
[cmd | no model] > /fact list
deleted teacher
[cmd | no model] > /fact set Bad-Key x
facts (ON):
  name           = Casey                        (keywords: name,called,who are you)
  brother        = Sam                          (keywords: brother)
  brother_age    = ten                          (keywords: brother)
[cmd | no model] > /fact
fact keys use only a-z, 0-9 and _ (e.g. teacher, brother_age)
[cmd | no model] > 
facts (ON):
  name           = Casey                        (keywords: name,called,who are you)
  brother        = Sam                          (keywords: brother)
  brother_age    = ten                          (keywords: brother)
[cmd | no model] > 
```
`/fact set key value` stores a fact (keys: lowercase letters, digits, `_`); `/fact list` shows them with their keywords; `/fact test QUESTION` shows exactly which facts that question would pull into the prompt; `/fact on` makes `/talk` use them (off by default). A bad key (`/fact set Bad-Key x`) prints the key rules, and a bare `/fact` lists the facts; mistakes never crash the program.

**D. LoRA in the TUI**

```text
stacked_gpt text UI. Models are stored compressed in ex.db. Type /help for commands.
[cmd | no model] > /load tiny.bin
Type a command (try /help). Use /talk to talk to the model or /train to teach it.
[cmd | no model] > /lora
loaded tiny.bin: 4 layers, width 32, context 64, activations gelu
[cmd | tiny.bin] > /lora 4
LoRA is off. /lora <rank> [alpha] turns it on (try /lora 8)
[cmd | tiny.bin] > /lora
LoRA on: rank 4, alpha 8, 16 matrices, 0.008M trainable adapter params (the base weights are frozen)
from now on /train and /teach change only the adapter; /lora off undoes it
[cmd | tiny.bin*] > /replay base_small.txt
LoRA is ON: rank 4, 0.008M adapter params (base weights frozen)
[cmd | tiny.bin*] > /set steps 40
replay text loaded: /teach will now rehearse on it so old knowledge is kept
[cmd | tiny.bin*] > /train
steps = 40
[cmd | tiny.bin*] > /lora save tui.lora
training on 159878 tokens for 40 steps (Ctrl-C stops early)...
=== train: 4 layers active, 0.01M trainable params, 18.5 MB activations ===
  [d4] step 1/40 sched 0.0% lr 2.73e-04 loss 3.3257 (conf 3.6%, acc 18.8%)  val 3.4198 (conf 3.3%)  gnorm 0.28 (max 0.28, clipped 0%)
  [d4] step 40/40 sched 97.5% lr 3.04e-04 loss 3.3365 (conf 3.6%, acc 21.2%)  val 3.4021 (conf 3.3%)  gnorm 0.22 (max 0.40, clipped 0%)
trained 40 steps. Use /save to keep this model.
[train | tiny.bin*] > /lora off
adapter saved to tui.lora
[train | tiny.bin*] > /lora load tui.lora
LoRA off: base weights restored, adapter discarded
[train | tiny.bin*] > /lora merge
LoRA on: rank 4, alpha 8, 16 matrices, 0.008M trainable adapter params (the base weights are frozen)
adapter loaded (rank 4)
[train | tiny.bin*] > /status
adapter merged into the weights (permanent; /save to keep)
[train | tiny.bin*] > /quit
database: ex.db
model: 4 layers, width 32, 2 heads, context 64 tokens, activations gelu, 0.06M params
optimizer: AdamW
tokens: vocab 300, 44 BPE merges
attention: sparse, window 32 + sink 2 + every 8-th token
saved as: file tiny.bin (changed since saving)
mode: train
settings: steps=40 lr=0.003 batch=8 temp=0.8 len=200
training extras: layerdecay=1 checkpoint=0 val=0.01 valbatches=4 answeronly=1 reverse=0 startfrac=0 distill=0 curriculum_tiers=0
[train | tiny.bin*] > 
The current model has unsaved changes that quitting will discard. Continue? (y/N)
```
`/lora 4` turns adapters on (rank 4); `/train` and `/teach` now change only the adapter. `/lora save FILE` keeps it, `/lora off` restores the original weights and discards the adapter, `/lora load FILE` brings it back, `/lora merge` makes it permanent.

**E. Self-distillation and a curriculum in the TUI**

```text
stacked_gpt text UI. Models are stored compressed in ex.db. Type /help for commands.
[cmd | no model] > /load tiny.bin
Type a command (try /help). Use /talk to talk to the model or /train to teach it.
[cmd | no model] > /distill 0.5
loaded tiny.bin: 4 layers, width 32, context 64, activations gelu
[cmd | tiny.bin] > /curriculum t1.txt t2.txt t3.txt
self-distillation on, lambda 0.5: the next /train and /teach keep the model close to how it is NOW (+30% time)
[cmd | tiny.bin] > /set steps 80
curriculum: 3 tiers, coarse to fine: t1.txt (79 KB) t2.txt (105 KB) t3.txt (107 KB)
curriculum tiers in tokens: 51412 69148 70832
curriculum loaded: /train now starts with the first tier and adds the others as it goes (/set curramp F: fraction of the run, default 0.6)
[cmd | tiny.bin] > /set answeronly 1
steps = 80
[cmd | tiny.bin] > /train
answeronly = 1
[cmd | tiny.bin] > /status
curriculum tiers in tokens: 51412 69148 70832
training on 191392 tokens for 80 steps (Ctrl-C stops early)...
=== train: 4 layers active, 0.06M trainable params, 18.5 MB activations ===
  self-distillation on: lambda 0.5, the teacher is a frozen copy of the model as it is now
  curriculum: 3 tiers, coarse to fine, introduced over the first 60% of the run
  [d4] step 1/80 sched 0.0% lr 1.43e-04 tiers 1/3 loss 3.2870 (conf 3.7%, acc 22.6%) kl 0.000  val 3.3727 (conf 3.4%)  gnorm 1.42 (max 1.42, clipped 100%)
  [d4] step 51/80 sched 62.5% lr 1.13e-03 tiers 3/3 loss 3.0724 (conf 4.6%, acc 25.6%) kl 0.092  val 3.1364 (conf 4.3%)  gnorm 0.92 (max 2.05, clipped 86%)
  [d4] step 80/80 sched 98.8% lr 3.01e-04 tiers 3/3 loss 2.7975 (conf 6.1%, acc 30.2%) kl 0.119  val 3.0670 (conf 4.7%)  gnorm 1.07 (max 1.61, clipped 55%)
trained 80 steps. Use /save to keep this model.
[train | tiny.bin*] > /distill off
database: ex.db
model: 4 layers, width 32, 2 heads, context 64 tokens, activations gelu, 0.06M params
optimizer: AdamW
tokens: vocab 300, 44 BPE merges
attention: sparse, window 32 + sink 2 + every 8-th token
saved as: file tiny.bin (changed since saving)
mode: train
settings: steps=80 lr=0.003 batch=8 temp=0.8 len=200
training extras: layerdecay=1 checkpoint=0 val=0.01 valbatches=4 answeronly=1 reverse=0 startfrac=0 distill=0.5 curriculum_tiers=3
[train | tiny.bin*] > /quit
self-distillation off
[train | tiny.bin*] > 
The current model has unsaved changes that quitting will discard. Continue? (y/N)
```
`/distill 0.5` and `/curriculum t1 t2 t3` prepare the NEXT `/train` (`/status` lists `distill=` and `curriculum_tiers=`); `/set curramp F` changes how long the tiers take to open; `/distill off` returns to normal training.

**F. Mistakes are explained, not fatal**

```text
stacked_gpt text UI. Models are stored compressed in ex.db. Type /help for commands.
[cmd | no model] > /grow 2
Type a command (try /help). Use /talk to talk to the model or /train to teach it.
[cmd | no model] > /load nothere.bin
no model: /new or /load first
[cmd | no model] > /new layers=2 embd=33
cannot load 'nothere.bin': missing or unreadable
[cmd | no model] > /foo
usage: /new [layers=4 embd=64 heads=4 seq=64 mixed=on vocab=512 window=32 stride=8 sink=2 optim=adam|muon]
  embd must divide by heads and embd/heads must be even (RoPE); layers <= 64, seq <= 4096, vocab 256..65536;
  window=0 gives dense attention; vocab=256 means plain bytes
[cmd | no model] > /set lr
unknown command /foo (try /help)
[cmd | no model] > /lora 4
usage: /set <steps|lr|batch|temp|len|layerdecay|checkpoint|val|valbatches|answeronly|reverse|startfrac> <value>
[cmd | no model] > /fact set onlykey
no model: /new or /load first
[cmd | no model] > /teach hello
usage: /fact set <key> <value>   e.g. /fact set teacher Mr. Davis
[cmd | no model] > /curriculum onlyone.txt
no model: /new or /load first
[cmd | no model] > /quit
no model: /new or /load first
[cmd | no model] > 
```
Commands that need a model say so, bad `/new` options print the rules, unknown commands point to `/help`, and incomplete arguments print the usage line.

### 8.3 Which example for which goal

| I want to ... | Do this |
|---|---|
| see whether the build works | example 1 |
| train a first model | example 2, then 3 to talk |
| continue training without forgetting | 5 (resume), 6 (LoRA), 7 (distill), then 10 (check) |
| order the material simple to detailed | 8 |
| change a fact without retraining | 9, C |
| correct one answer while talking | B |
| understand the pictures | the diagrams above and `GUIDE.md` |

![Where the training step spends its time and which file does what](docs/images/training_step.svg)

## Per-node activation functions (`--auto-act N`, `/set autoact N`)

Normally every node uses GELU, or with `--mixed-act` node `j` of every layer uses the same fixed function. This option lets each node in each layer have its own, chosen during training.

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

Things to know:

- It works on a new model (with or without `--mixed-act`) and on a loaded one.
- Choices are saved in the model file, one byte per node. Older builds of the program cannot load such a model, so keep a copy of the original.
- It only changes layers that are being trained, stops at 75% of a run, and does nothing during LoRA training.
- If a run is shorter than the number of steps you give (plus that last quarter), no selection happens.
- **It is not guaranteed to help.** In a small test (3 layers, width 32, 600 steps, on the project's own documents) validation loss was 3.583 with `--auto-act 200` and 3.587 with plain GELU: no real difference. Switching every 25 steps was worse (3.627). Always compare against a run without it.

## Speed

The matrix multiplies handle four rows at a time; there is nothing to switch on.

**Measured** on one CPU core (4 layers, width 128, context 256, batch 8, 20 steps): grouping made 64-bit training about 1.2 times faster and 32-bit about 1.4 times. Timings varied from run to run, and other computers will differ.

More ways to go faster:

- `-DUSE_FLOAT32=ON`: faster still, and half the memory. Models made with a 64-bit build will not load, so use it for a new model.
- `-DUSE_BLAS=ON`: uses a library instead of these loops. Time it, because a basic BLAS can be slower.
- `OMP_NUM_THREADS=4` or `8`: try both and time them.

## Looking inside, better replies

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

## Seeds, stop rules, preference training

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

`--prefer FILE` (with `--load`), `--prefer-steps` (100), `--prefer-lr` (1e-5), `--prefer-beta` (1). TUI: `/prefer FILE [steps] [anchor]`. Experimental: see `TRAINING_GUIDE.md` section 12.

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
