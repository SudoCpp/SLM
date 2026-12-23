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

Readability
- Longer variable and field names (see RENAMES.md). `childes.c` and `doc2txt.c` (file converters) keep most of their short local names.
- Loop counters such as `i`, `j` and small conventional names remain.

Note: new `.c`/`.h` file `src/blas_helpers.h`. HOWTO.md is not changed.
