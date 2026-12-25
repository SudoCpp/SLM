# stacked_gpt, one file per task

Read in this order (each file only depends on the ones above it, plus `sgpt.h`):

| file | task |
|---|---|
| sgpt.h | shared types (Config, Model, Acts, KVCache...) and prototypes |
| rng.c | random numbers, hash |
| tokenizer.c | byte-level BPE: train merges, encode |
| blas_helpers.h | optional CBLAS calls, used only when built with `-DHAVE_BLAS` |
| auto_act.c | picks an activation function for every node during training (`--auto-act`) |
| model.c | parameter layout, initialization (identity init) |
| sparse_attention.c | which keys each query may attend to |
| activations.c | the 6 per-unit activation functions + derivatives |
| kernels_forward.c / kernels_backward.c | layernorm, matmul, RoPE, attention... and their gradients |
| acts_memory.c | activation buffer allocation |
| forward_backward.c | full network forward (loss) and backward (grads) |
| optimizer.c | AdamW, which parameters train |
| stacking.c | grow the network (2 -> 4 -> 8 layers) by copying |
| data.c | load text (a file or a whole folder), tokenize, batches |
| doc2txt.c | read .doc/.rtf/.htm/.txt, clean, drop duplicates and repeated headers/footers (`--convert`, `--data FOLDER`) |
| model_io.c, save_load.c | model <-> bytes / files, resize |
| database.c | SQLite + zstd storage (optional, `-DHAVE_DB`) |
| kv_generate.c | KV-cache decoding, generate, chat |
| train.c | one training stage |
| analyze.c | ablation analysis of activations |
| selftest.c | gradient and consistency checks |
| tui.c | interactive UI |
| main.c | CLI arguments and the stacking schedule |

Build: `cmake -S . -B build && cmake --build build` (CMakeLists.txt lists the sources).

## Training from a folder of documents

    # 1. (optional) look at what the converter produces: clean .txt files + one shuffled training file
    ./stacked_gpt --convert "/path/to/library" corpus_txt --combine corpus.txt

    # 2. train straight from the folder (converted in memory) ...
    ./stacked_gpt --data "/path/to/library" --stages 2,4,8 --steps 600,600,1500 --embd 128 --save models/m.bin

    # 3. ... or run a scripted session: new model, train on the folder, grow, save, then chat
    ./stacked_gpt --tui --script sessions/train_dtsearch.txt

`--boiler N` (default 20) deletes every line that appears in at least N different documents (copyright
notices, addresses, sign-offs); `--boiler 0` keeps everything. The most common removed lines are printed so you
can check them.

## Talking to the model (User / Assistant)

A trained model only continues text. `/talk` (TUI) or `--talk` (command line) wraps what you type as
`User: <your line>` + `Assistant:`, lets the model write the answer, and stops it at the next `\nUser:` or blank line.
The finished turns are kept as history, so later questions see the earlier ones (`/reset` clears it).
It only answers sensibly if the model was trained on text in that layout (see kv_generate.c, talk_turn).

## Training extras

| option (command line / TUI `/set`) | what it does |
|---|---|
| `--layer-decay F` / `layerdecay F` | layer-wise learning rates: the top layer uses the full lr, each layer below F times less (0.7..0.9). Older layers adapt gently instead of being frozen. 1 = off |
| `--checkpoint N` / `checkpoint N` | save the model every N steps (and when you press Ctrl-C) to the `--save` file or `checkpoint.bin`; continue later with `--load` / `/load` |
| `--val-frac F`, `--val-batches N` / `val F`, `valbatches N` | the last F (default 1%) of the tokens is never trained on; the loss on it is printed as `val` every 50 steps. Watch `val`, not `loss`: if loss keeps falling and val rises, the model is memorising |
| `--answer-only` / `answeronly 1` | for `User: ...` / `Assistant: ...` text, train only on the assistant's replies (set it before `/train`) |

Example conversation-tuning session (after pre-training on plain text):

    /load models/dtsearch.bin
    /set lr 0.0005
    /set layerdecay 0.8
    /set answeronly 1
    /set checkpoint 200
    /train "chat.txt"
    /talk

## Choosing the optimizer: AdamW or Muon

Chosen when the model is created, like the number of layers, and saved in the model file (so `--load` and `/grow` keep it):

    ./stacked_gpt --optim muon --stages 2,4,8 ...          # command line (default: adam)
    /new layers=2 embd=128 heads=4 seq=256 vocab=2048 optim=muon     # in the TUI
    /optim                  # show it;   /optim adam | /optim muon   changes it for the current model

With `muon`, the four big weight matrices of every layer are updated by Muon (orthogonalized momentum, optimizer.c);
embeddings, layernorm gains and biases still use AdamW. The same `lr` works for both. Whether it reaches a lower loss
in fewer steps on YOUR data is an experiment: train two copies with the same settings and compare the `val` numbers
at the same step and at the same elapsed time.

## Scripts

The `scripts/` folder has ready-made checks and workflows (build + selftest, end-to-end smoke test, "did only comments change?",
corpus conversion, AdamW-vs-Muon comparison, profiling). See `scripts/README.md`.

## Parent/child conversations (CHILDES) as User/Assistant training data

`.cha` transcripts (the CHAT format of CHILDES / TalkBank, from childes.talkbank.org) are converted by `childes.c`: the
adult speakers become `User:` and the target child becomes `Assistant:`. Annotations (pauses, retracing, unintelligible
words, gestures, timing marks) are removed, utterances get capital letters and punctuation. Siblings are skipped.

    ./bin/stacked_gpt --convert "/path/to/childes/Eng-NA" childes_txt --combine childes.txt     # inspect the result
    ./bin/stacked_gpt --tui
    /load models/base.bin
    /set answeronly 1
    /train "/path/to/childes/Eng-NA"                    # or train on the folder directly

**Reversed roles** (for a later training stage): `--reverse-roles` on the command line, or `/set reverse 1` in the TUI *before*
`/train "folder"`, makes the CHILD the `User:` and the parent the `Assistant:`. The model then learns how a parent answers a
child, and `--answer-only` trains on the parent's words. `/set reverse 0` switches back. The setting is applied when the folder
is read, so it needs a fresh `/train "folder"`, not a bare `/train`. A transcript is read the same way in both directions except
that the side that speaks first is the one that opens the pair (words before that are dropped).

A folder may mix `.cha` files with other documents. Lines starting `User:` / `Assistant:` are never removed as boilerplate.

## Timed training

    /train "corpus.txt"        train for `/set steps N` steps (one run)
    /train "corpus.txt" 3      keep training, pass after pass over the text, until 3 hours have passed
    /train "corpus.txt" 0.5    half an hour
    /train 2                   2 more hours on the text that is already loaded (e.g. after /grow)

In a timed run the step count is ignored; the learning rate warms up for 50 steps and then decays with elapsed TIME, reaching
its minimum when time is up. The limit ends the run the same way Ctrl-C does, and a final checkpoint is always written
(to the model file in use, else `checkpoint.bin`); progress and the time left are printed every 50 steps, together with the
validation loss. Ctrl-C ends a timed run early and also writes the checkpoint.

- `explain.c`: the `--explain` view of tokens, attention, per-layer guesses and probabilities.
- `preference.c`: preference training on Good/Bad pairs (`--prefer`).
