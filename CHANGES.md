# What changed (compared with your original source)

Fixes
- `/teach` refuses a lesson that does not fit the context, instead of reporting success without training.
- Saving writes a temporary file first and reports failures, so the old model survives a failed save.
- `--stages` / `--steps` lists that are too long are rejected instead of overflowing memory.

Additions
- Up to 256 layers (CMake `MAX_LAYERS`).
- Optional BLAS (`USE_BLAS`) and 32-bit build (`USE_FLOAT32`), both off by default.
- `--temp 0` picks the top token; invalid scores stop generation with a message.
- `--opt-state` saves and restores the optimizer's averages. Validation lines show bits per byte.

- Per-node activation selection: `--auto-act N`, `/set autoact N`, `/acts` (new file `src/auto_act.c`). Off by default.

- Faster matrix multiplies: four rows per pass, checked by a new self-test. No change to model files.

- `--explain` / `/explain` shows tokens, attention, per-layer guesses and probabilities (new file `src/explain.c`).
- `--top-k`, `--top-p`, `--repeat-penalty` (TUI: `/set topk|topp|repeat`). Off by default.
- Chunked prefill and faster single-row multiplies.
- `/set optstate 1` in the TUI; the 32-bit self-test now passes.

- `TRAINING_GUIDE.md` and `CONSTITUTION.md`; `tools/make_training_data.py` and `tools/constitution_test.py`; starter data in `data/examples/`.
- Answer-only training now covers replies of several lines (code) up to the blank line or next label.

- `--seed`, stop rules (`--stop`, `--keep-blank-lines`, `<end>` replies), experimental preference training (`--prefer`, new file `src/preference.c`).
- `tools/paraphrase.py`, `tools/holdout_test.py`, `tools/make_preference_pairs.py`.

- Learning report: `--explain-json`, `/explainsave`, and `tools/learn_report.py` (charts and attention heatmap).

Readability
- Longer variable and field names (see RENAMES.md). `childes.c` and `doc2txt.c` (file converters) keep most of their short local names.
- Loop counters such as `i`, `j` and small conventional names remain.

Note: new files `src/blas_helpers.h` and `src/auto_act.c`.
