# How this language-model framework works (and why)

A guided tour of the code in `src/`, written for someone learning how language models work. Nothing here is a black box:
the whole system (tokenizer, transformer, backpropagation, optimizer, text generation, even the self-test) is plain C
in about 6,000 lines, and every idea below can be found in a specific file.

The project's goal is to train a **tiny model that behaves like a child on a farm**, taught by "parents" in
`User:` / `Assistant:` dialogue. That goal drives many design choices (small width, dialogue format, growing the model
over time, remembering vs. looking things up), so the guide keeps coming back to it.


## Contents

* [Start here](#start-here-if-ai-source-code-is-new-to-you): the math toolkit and a tiny model worked by hand
* [Part 0: Big picture, vocabulary, one step end to end](#how-this-language-model-framework-works-and-why) (this page)
* Part A: From text to a model in memory (tokens, BPE, the flat weight array, initialization, RoPE, files)
* Part B: How the model computes, learns from error, and speaks (forward, backpropagation, KV cache, selftest)
* Part C: Learning, growing, remembering (optimizers, schedule, stacking, LoRA, /teach, facts)
* Part C2: Two more ways to protect and order learning (curriculum, self-distillation)
* Part D: Putting it together (the life of the child model, design choices, limits, experiments)

## How to read this guide

New to all this? Read [Start here](#start-here-if-ai-source-code-is-new-to-you) first.

| If you want to understand... | Read |
|---|---|
| the big picture, vocabulary | this part (Part 0) |
| how text becomes numbers, what the model's memory looks like | **Part A** |
| what happens inside the model for one token, how errors flow backwards, how it speaks | **Part B** |
| how it learns, grows, avoids forgetting, and looks facts up | **Part C** |
| how to run everything | `HOWTO.md` (commands) and the "Try it" boxes in each part |
| project rules and measured facts | `CLAUDE.md` |

Each section answers three questions: **what** the code does, **how** (file and function names so you can read along),
and **why it works** (intuition first, then the math). "Try it" boxes are small experiments you can run.

## Start here if AI source code is new to you

You do not need any AI background. You need arithmetic, powers, and the idea of a graph. Everything else is built up below.

**The one idea.** The program plays a guessing game: given the text so far, which piece comes next? It starts out guessing at random. Each time it guesses, it checks the real text and adjusts its numbers a little, so the right answer would have scored higher. Repeat this many thousands of times and the guesses start to look like language.

A **model** is a very long list of numbers (the **weights**) plus a fixed recipe for combining them with the input. The recipe is the C code. Training changes the numbers, never the recipe.

![From text to the next token](docs/images/manual/pipeline.svg)

**Reading order.** First the math toolkit, then the tiny example worked by hand, then Part 0. After that, Parts A to D follow the real code. Each harder section opens with a short "In plain words" note. On a first reading you can skip file names and code.

## The math toolkit (high school level)

### 1. A vector is a list of numbers

`[2, 0]` is a vector. You can draw it as an arrow: 2 to the right, 0 up. The model describes each token with 128 numbers. That is an arrow in 128 dimensions, which nobody can picture, but the arithmetic is the same as with 2.

### 2. The dot product asks "do these agree?"

Multiply matching entries and add:

```
[2, 1] . [3, 4] = 2*3 + 1*4 = 10
[1, 0] . [0, 1] = 1*0 + 0*1 = 0
[1, 0] . [-1, 0] = -1
```

![Dot product of arrows](docs/images/guide/dot_product.svg)

A dot product also grows when the arrows are longer, not only when they line up.

### 3. A matrix is a table that turns one list into another

Each row of the table is dotted with the input to make one output. A **bias** is a number added afterwards.

```
table W = [1  2]     input x = [3, 4]     bias b = [1, 0]
          [0 -1]

output 1 = 1*3 + 2*4    + 1 = 12
output 2 = 0*3 + (-1)*4 + 0 = -4
```

Most of the model's weights sit in tables like this.

### 4. Turning scores into probabilities (softmax)

`e^x` (also written `exp(x)`) means the number e, about 2.718, raised to the power x. It is always positive and grows fast. Softmax takes any scores, applies `exp`, and divides each by the total:

```
scores          2       1       0
exp(score)      7.389   2.718   1.000     total 11.107
probability     0.665   0.245   0.090     total 1
```

### 5. Measuring surprise (the logarithm)

`ln` undoes `exp`: `ln(e^x) = x`. The **loss** is `-ln(p)`, where `p` is the probability given to the correct answer.

| p (how sure, and right) | loss = -ln(p) |
|---:|---:|
| 1.0 | 0 |
| 0.5 | 0.69 |
| 0.1 | 2.30 |
| 0.001 | 6.91 |

Confident and right costs almost nothing. Confident and wrong leaves little probability for the right answer, so it costs a lot.

### 6. Slope, also called gradient

The slope tells you how much the output changes when the input changes a little. Take a "model" with one weight: `prediction = w * x`, with input `x = 2`, correct answer `6`, and `loss = (prediction - 6)^2`.

At `w = 1` the prediction is 2 and the loss is 16. Nudge `w` to 1.001 and the loss becomes about 15.984. So the slope is about `-0.016 / 0.001 = -16`. A negative slope means "increase w".

The rule for learning is: **new w = old w - learning rate * slope**. With learning rate 0.05:

| Step | w | prediction | loss | slope | new w |
|---:|---:|---:|---:|---:|---:|
| 0 | 1.00 | 2.00 | 16.00 | -16.0 | 1.80 |
| 1 | 1.80 | 3.60 | 5.76 | -9.6 | 2.28 |
| 2 | 2.28 | 4.56 | 2.07 | -5.76 | 2.57 |

![Three steps downhill](docs/images/guide/gradient_descent.svg)

That is training. The real program does this for over a million weights at once. A **gradient** is simply the list of all those slopes.

### 7. The chain rule: slopes multiply

Suppose `a = 3w` and then `loss = a^2`. A small change in `w` changes `a` three times as much. A change in `a` changes the loss `2a` times as much. Together: `3 * 2a`. At `w = 1`, `a = 3`, so the slope is `3 * 6 = 18`.

A neural network is a long chain of simple steps. **Backpropagation** applies this rule from the last step back to the first.

### 8. Mean and variance

For `[2, 4, 6, 8]` the **mean** (average) is 5. The **variance** is the average squared distance from the mean: `(9 + 1 + 1 + 9) / 4 = 5`. Its square root, about 2.236, is the **standard deviation**, a typical distance from the middle.

### Symbols used in this guide

| Symbol | Read it as |
|---|---|
| `sum` | add them all up |
| `sqrt` | square root |
| `x_i` | the i-th number in the list x |
| `x^2` | x times x |
| `W^T` | table W flipped so rows become columns |
| `<-` | "becomes": replace the left side with the right |
| `+=` | add this onto what is already there |

## A tiny model worked entirely by hand

This toy has four tokens and only 2 numbers per token. It is simpler than the real program: there are no query, key or value tables, no layer normalization and no MLP. It keeps the main chain of **look up, attend, add, score, measure, correct**.

**The embedding table** (in a real model these start random and are learned):

| Token | Vector |
|---|---|
| cow | [2, 0] |
| says | [0, 1] |
| moo | [1.5, 1] |
| baa | [-1, 1.5] |

The input is "cow says" and the correct next token is "moo".

**Step 1, look up.** cow = [2, 0], says = [0, 1].

**Step 2, attention.** "says" looks at both words. Its score for each is a dot product divided by `sqrt(2)` (2 is the vector length):

```
score for cow  = [0,1].[2,0] / 1.414 = 0
score for says = [0,1].[0,1] / 1.414 = 0.707
softmax -> cow 0.33, says 0.67
mix = 0.33*[2,0] + 0.67*[0,1] = [0.66, 0.67]
```

**Step 3, add.** Keep the original and add what was gathered: `x = [0,1] + [0.66,0.67] = [0.66, 1.67]`.

**Step 4, score every token** with a dot product between `x` and each row of the table, then softmax:

| Token | Score | Probability |
|---|---:|---:|
| cow | 1.32 | 12.6% |
| says | 1.67 | 17.9% |
| moo | 2.66 | 48.2% |
| baa | 1.84 | 21.3% |

**Step 5, measure.** `loss = -ln(0.482) = 0.730`.

**Step 6, find the slope.** For the output vector `x`, the slope is the probability-weighted average of all token vectors minus the vector of the correct token. It comes out as `[-0.74, -0.02]`. To check the first number, nudge `x` by 0.001 each way and compare losses: the result is also -0.74.

**Step 7, correct.** With learning rate 0.2: `x = [0.66, 1.67] - 0.2*[-0.74, -0.02] = [0.81, 1.67]`. Recalculating gives moo **53.1%** and loss **0.634**.

The model got better. One difference matters: here we nudged `x` directly to keep it short. Real training uses the chain rule to carry that slope further back and changes the **weights** that produced `x`, so the improvement lasts.

## The whole system on one page

![Where each idea plugs in](docs/images/ideas_map.svg)


```
 raw text ──► data.c ──► tokenizer.c ──► integer ids ─┐
 (dialogue)   load,       BPE: bytes →                │
              mask        ~1000 tokens                ▼
                                          ┌────────────────────────────┐
  model.c / sgpt.h: ONE flat array of     │  forward_backward.c        │
  numbers (weights) laid out as           │   embeddings               │
  embedding + N blocks + final norm  ───► │   N × [attention + MLP]    │ ──► loss
                                          │   logits → softmax         │      │
                                          └────────────────────────────┘      │
                                                       ▲                       │ backward()
                       optimizer.c (AdamW / Muon) ◄──── gradients ◄───────────┘
                       lora.c (small adapters instead)
                       train.c: the loop, schedule, validation, checkpoints
                                  │
        stacking.c: start small, add layers later          kv_generate.c: sampling, KV cache, talk_turn
        data.c tiers: simple text first (curriculum)        distill.c: a frozen copy of the model as a spring
        facts.c: look facts up in SQLite at run time  ──►  "Facts: name=Casey" at the top of the prompt
```

The program has three front doors, all in files that mostly just call the pieces above:

* **`main.c`**: the command line (`--data`, `--stages`, `--load`, `--lora-r`, `--fact`, ...). Parses options, then
  runs a *staged schedule* (`run_stages`) and saves.
* **`tui.c`**: an interactive shell with slash commands (`/new /train /talk /teach /lora /fact ...`), one small
  function per command (`cmd_*`), and the same engine underneath.
* **`selftest.c`**: `bin/stacked_gpt_selftest --selftest` runs every correctness check. Run it after any code change.

## Source map

| Layer | Files | Job |
|---|---|---|
| Data | `data.c`, `tokenizer.c`, `childes.c`, `doc2txt.c`, `database.c` | load text, learn and apply the tokenizer, convert documents, SQLite storage |
| Model definition | `sgpt.h`, `model.c`, `model_io.c`, `save_load.c`, `activations.c`, `rng.c` | structs, parameter layout, initialization, saving, growing |
| Computation | `kernels_forward.c`, `kernels_backward.c`, `forward_backward.c`, `sparse_attention.c`, `acts_memory.c` | the math of one forward pass and its exact gradient |
| Learning | `optimizer.c`, `train.c`, `stacking.c`, `lora.c`, `distill.c` | optimizers, the training loop, growing, low-rank adapters, self-distillation (teacher snapshot) |
| Using the model | `kv_generate.c`, `facts.c`, `analyze.c` | generation, conversation, retrieval, ablation analysis |
| Front ends | `main.c`, `tui.c` | command line and interactive shell |
| Proof | `selftest.c` | finite-difference gradient check and other invariants |
| Data generators | `tools/gen_*.py`, `tools/retention_test.py`, `tools/check_fact_match.py` | build the curriculum, measure forgetting, check fact lookup |

## Vocabulary you will meet

| Term | Meaning in one line |
|---|---|
| **token** | an integer id standing for a chunk of text (a byte or a merged pair of earlier tokens) |
| **vocabulary (V)** | how many different tokens exist (here about 1,000) |
| **context (T)** | how many tokens the model can see at once (here 256) |
| **width (C)** | the length of the vector that represents one token inside the model (here 128) |
| **layer / block** | one repeat of "attention then MLP"; stacking more of them makes the model deeper |
| **parameter / weight** | one learned number; the model is just all of them (a few million here) |
| **logits** | one raw score per vocabulary entry for "what comes next"; softmax turns them into probabilities |
| **loss** | average `-ln(probability given to the correct next token)`; lower is better |
| **gradient** | for each weight, how much the loss changes if that weight changes slightly |
| **backpropagation** | computing all gradients in one backward sweep using the chain rule |
| **optimizer** | the rule that turns gradients into weight changes (AdamW, Muon) |
| **learning rate** | how big a step the optimizer takes |
| **overfitting** | memorizing the training text instead of learning something that generalizes |
| **catastrophic forgetting** | new training overwrites old knowledge |
| **LoRA** | freeze the weights, learn a small low-rank correction instead |
| **retrieval (RAG)** | fetch facts from a database at run time instead of storing them in weights |

## One training step, end to end

![One training step](docs/images/training_step.svg)


1. `get_batch` cuts `B` random windows of `T+1` tokens from the tokenized text (`data.c`). The input is tokens
   `0..T-1`, the targets are tokens `1..T`: the model must predict each next token. With `--answer-only`, targets
   that are not part of an `Assistant:` reply are set to `-1` and ignored by the loss.
2. `forward()` runs the transformer and returns the average cross-entropy loss (`forward_backward.c`).
3. `backward()` walks the same computation in reverse and *adds* every gradient into `M->grads`.
4. `adamw_step()` (or `lora_step()` when LoRA is on) clips the gradient's global norm to 1.0 and updates the
   weights (`optimizer.c`, `lora.c`).
5. The learning rate follows a warm-up then cosine curve; every 50 steps a log line prints loss, confidence, accuracy
   and validation loss (`train.c`).

## One conversation turn, end to end

1. You type a question. If facts are on, `facts_select` finds the facts whose keywords appear in it and builds
   `Facts: k=v; ...` (`facts.c`).
2. `talk_turn` builds the prompt `Facts line + history + "User: question\nAssistant:"`, trimmed to the context size
   (`kv_generate.c`).
3. The model generates one token at a time: run the network on the last token (using cached keys/values), turn logits
   into probabilities with a temperature, sample, append, repeat until it writes `\nUser:` or a blank line.
4. The finished reply is appended to the history.

---

# Part A: From text to a model in memory

This chapter follows your text from a file on disk to the moment it is a set of numbers a model can learn from, and then
looks at the model itself: one big array of numbers, how it is created, how it is saved, and why the random numbers
are home-made. Nothing here involves "learning" yet (that is the next part); this is the stage and the actors.

Files covered: `src/data.c`, `src/tokenizer.c`, `src/rng.c`, `src/model.c`, `src/activations.c`, `src/model_io.c`,
`src/save_load.c`, `src/database.c` (briefly) and the type definitions in `src/sgpt.h`.

A few words used throughout, defined once:

- **Parameter / weight**: one number inside the model that training is allowed to change. "A 1.32M model" has 1.32
  million of them.
- **Tensor**: a block of numbers with a shape (a list = 1-D, a table = 2-D). Here every tensor is just a slice of one array.
- **Token**: the unit of text the model reads and writes: a small integer id that stands for a piece of text.
- **Loss**: how surprised the model was by the right answer (lower is better). Defined fully in the training chapter.
- **Real**: the C type `real` in `sgpt.h`; it is `double` in this build (`USE_FLOAT32` would make it `float`).

---

## 1. From raw text to numbers

### 1.1 The overall pipeline

A neural network can only do arithmetic on numbers, so text has to become numbers, and the numbers have to be arranged
so the model can practice "guess the next piece". `data.c` describes the whole chain in its header:

```
 file / folder / database / synthetic      (try_load_file, make_synthetic)
        |
        v
   raw   : the text as bytes (unsigned char *raw, size text_length)
        |   tokenizer.c: tok_encode
        v
   data  : the text as token ids (int *data, size token_count)      + answer_mask (answer-only flags, optional)
        |   get_batch: pick random windows
        v
   x, y  : B windows of T tokens (inputs) and the same shifted by one (targets)
```

These are plain global variables (`raw`, `data`, `answer_mask`, `val_token_count` are declared `extern` in `sgpt.h`), so any file can see
the current training text. `raw_set()` replaces the text and frees the stale token stream, because tokens made from the
old text would no longer match.

**`try_load_file(path)`** reads the file whole with `fopen/fread`. If the path is a directory it calls
`corpus_from_dir` (in `doc2txt.c`, a later chapter) to convert every document in it. It returns `-1` on failure instead
of exiting so the interactive TUI can recover; `load_file` is the version for the command line that prints an error and
exits.

**`make_synthetic(n)`** is a fake corpus ("the cat sat on the mat.") built from 6 subjects x 6 verbs x 6 objects, for
demos and tests when you give no `--data`. It is very repetitive, so even a tiny model can nearly solve it.

### 1.2 Why not feed bytes directly? Why tokens?

> **In plain words.** Computers store text as one number per character. Reading letter by letter is slow and wasteful, so common letter groups get a single number of their own.

Every character is a byte (a number 0..255), so the simplest possible approach is "the model reads bytes". It works, and
`--vocab 256` does exactly that. But there is a cost. In a transformer, every position looks at earlier positions
(attention), so the work grows roughly with the square of the sequence length `T`. With bytes, a context of `T = 256` holds
only 256 characters, about one short paragraph. And the model wastes capacity learning to spell "the" one letter at a time
millions of times.

The idea of **tokenization** is: give frequent groups of bytes their own id. The tokenizer measures this itself on the
training run (`tokenized 6320562 bytes into 1984305 tokens (3.19 bytes/token)` in `logs/child_run2.log`): the same
256-token window now holds about 3.2x more text. The price is a bigger lookup table at the start of the model (one row per
possible token), which we compute in section 2.

### 1.3 Byte-pair encoding (BPE), the algorithm used here

> **In plain words.** Find the pair of neighbouring symbols that shows up most often, glue it into one new symbol, and repeat. It is like inventing your own shorthand by noticing what you write most.

`tokenizer.c` implements **byte-level BPE**. "Byte-level" means ids 0..255 always exist and are the raw bytes, so
*any* text (any language, even binary junk) can be encoded; there is never an "unknown word" token. Everything else is
built on top: **merge number `m` creates token id `256 + m`**, defined as "token `a` followed by token `b`" (arrays `ma[m]`,
`mb[m]` in the `Tokenizer` struct). So the vocabulary size is `V = 256 + number_of_merges`.

#### Step 0: pre-tokenization into chunks (`chunk_end`, `cclass`)

Before any merging, the text is cut into **chunks**: a run of letters/digits, a run of punctuation, or a run of
whitespace. One space directly in front of a word stays glued to it (the GPT-2 convention). So

```
"the cat, sat"   ->   "the"  " cat"  ","  " sat"
```

Bytes >= 128 count as word characters so UTF-8 letters stay together. Merges never cross a chunk border. Reasons: tokens
stay word-like (no junk such as "e t" from "the time"), chunks are short (max `MAXCHUNK` = 128 bytes) so encoding is
cheap, and identical chunks can be counted once (that is the trick that makes training fast).

#### Step 1: learning the merges (`tok_train`)

1. Cut the text (at most `BPE_SAMPLE` = 4 MiB of it) into chunks and count how often each *distinct* chunk occurs, using a
   hash table keyed by `fnv1a` (see section 5). Each distinct chunk is a "word": a list of symbols, at first its bytes.
   In the child corpus the 4 MiB contains only **1042 distinct chunks** (the log line says so): the text is very templated.
2. Count every adjacent pair of symbols over all words, weighting each pair by how many times its word occurs.
3. Pick the most common pair. Ties go to the numerically smaller pair key (`a<<32 | b`), so the result is
   deterministic.
4. Record it as merge `m` and replace that pair by the new id everywhere.
5. Repeat until `max_merges` is reached, or the best pair occurs fewer than 2 times (`if (bc < 2) break;`): merging
   something seen once only memorizes the text.

A tiny worked example (the one in the file's header, which I checked against the code logic). The text is
`low lower lowest`; with the space convention the chunks are `low`, ` lower`, ` lowest` (`_` below means a space):

```
start        l o w        _ l o w e r        _ l o w e s t
pair counts  (l,o)=3 (o,w)=3 (_,l)=2 (w,e)=2 (e,r)=1 (e,s)=1 ...

merge 0: l + o      -> "lo"    id 256     (tie with (o,w); smaller key (l,o) wins)
         lo w       _ lo w e r       _ lo w e s t
merge 1: lo + w     -> "low"   id 257
         low        _ low e r        _ low e s t
merge 2: _ + low    -> "_low"  id 258
merge 3: _low + e   -> "_lowe" id 259
         low        _lowe r          _lowe s t
stop: every remaining pair has count 1
```

Notice merge 2 uses id 257, which merge 1 created. A merge can only use ids that already exist (`< 256 + m`);
`tok_finalize` checks this and rejects invalid merge lists.

The real first merges the program learned on the child corpus (printed in the log):
`"an"  " t"  "is"  "er"  " a"  "he"  "ou"  " w"`. Those are exactly the most frequent letter pairs of English; later
merges build whole words like " the", " Mama", " farm".

![Merging pairs into tokens](docs/images/manual/bpe_merges.svg)

#### Step 2: encoding new text (`tok_encode`)

For each chunk: start from its bytes, then repeatedly find, among all adjacent pairs, the one with the **lowest
merge number** (the one learned earliest = most frequent) and merge it; stop when no adjacent pair is in the merge list.
This replays the training in the same order, so the same text always gives the same tokens. For `_lowe` + `s` + `t`
above, encoding " lowest" goes `_ l o w e s t` -> `_ lo w e s t` -> `_ low e s t` -> `_low e s t` -> `_lowe s t`.

The lookup "is (a, b) a merge, and what is its rank?" must be fast because it runs for every adjacent pair in the whole
corpus. `tok_finalize` builds an **open-addressing hash table** (`hk` = key, `hv` = rank; `tok_rank` does the lookup):
the key is `pair_key(a,b)`, the slot is chosen by a multiplicative hash, collisions step to the next slot, the table is
always at most half full, and an empty slot is marked with all-ones. You do not need to know hash tables deeply: it
is "a dictionary from pair to rank, written by hand".

Only `ma`/`mb` (the merge list) are saved in a model file. `tok_finalize` rebuilds the byte string of each token
(`str`, `slen`, used to turn ids back into text) and the hash table from them at load time. That keeps files small and
makes it impossible for the saved strings and the saved merges to disagree.

`ensure_tokenizer` in `data.c` ties training to usage: if the model's vocab is above 256 and it has no merges yet, the
first text it sees is used to learn them (`tok_train(&M->tok, raw, text_length, M->c.V - 256, 1)`).

### 1.3b Speed: four rows at a time

Matrix multiplication is where nearly all training time goes (about 89% in a profile of a 4-layer, width-128 model). The program now works on **four rows at a time** (`ROWS_PER_PASS` in `src/sgpt.h`).

Think of cooking four dishes that all need the same chopped onion. You could fetch the onion four times, once per dish, or fetch it once and use it in all four. Here the "onion" is the input row:

```
before:  sum_0 = input . weight_row_0      (reads the whole input row)
         sum_1 = input . weight_row_1      (reads it again)
         ...

after:   for each i:
             input_value = input[i]        (read once)
             sum_0 += input_value * weight_row_0[i]
             sum_1 += input_value * weight_row_1[i]
             sum_2 += input_value * weight_row_2[i]
             sum_3 += input_value * weight_row_3[i]
```

The number of multiplications is the same. The saving comes from moving numbers between memory and the processor less often. Rows left over (when the count does not divide by four) are done one at a time. The same idea is used in both halves of `matmul_backward`.

`--selftest` compares the grouped routines with plain one-at-a-time loops, including sizes that do not divide by four.

**Measured** on one CPU core (4 layers, width 128, context 256, batch 8, 20 steps): grouping made 64-bit training about 1.2 times faster and 32-bit about 1.4 times. Timings varied from run to run, and other computers will differ.

More ways to go faster:

- `-DUSE_FLOAT32=ON`: faster still, and half the memory. Models made with a 64-bit build will not load, so use it for a new model.
- `-DUSE_BLAS=ON`: uses a library instead of these loops. Time it, because a basic BLAS can be slower.
- `OMP_NUM_THREADS=4` or `8`: try both and time them.

### 1.4 Why vocab 1024 for this model?

`--vocab 1024` means 768 merges. The trade-off:

- **Bigger vocabulary**: shorter token sequences (more text per context window, faster per byte of text), but the
  embedding table grows (V x C numbers) and each token is seen less often, so rare tokens are learned poorly.
- **Smaller vocabulary**: more tokens per sentence, more spelling work for the model.

With only 1.3M parameters, the table already takes 131,072 of them (10%) at V = 1024. Our corpus is simple farm talk
with a small number of distinct words, so 768 merges is enough to give nearly every common word its own token while
keeping the table cheap. Compare the tiny test I ran: `--vocab 512` (256 merges) gave 2.41 bytes/token; `--vocab 1024`
gave 3.19. One more detail: the loss at step 1 of the real run was 6.937, and `ln(1024) = 6.931`. An untrained model
guessing uniformly among 1024 tokens has loss `ln(1024)`: a handy sanity check that the whole pipeline is wired right.

### 1.5 Next-token prediction windows (`get_batch`)

> **In plain words.** Cut out a random stretch of text. The question is the text; the answer key is the same text moved along by one. Every position is its own little quiz.

A language model's only job: given tokens `0..t`, predict token `t+1`. One training example is a window of `T+1`
consecutive tokens, seen as two views:

```
tokens :   the  farm  has  cows  and  pigs
x (in) :   the  farm  has  cows  and
y (out):        farm  has  cows  and  pigs        <- y[t] is "what follows x[t]"
```

Because attention is *causal* (position `t` may only look at positions `<= t`, enforced in the kernels), a single window
of `T` tokens provides `T` separate prediction exercises at once. `get_batch(x, y, B, T)` picks `B` random start offsets
`o = rnd32() % (token_count - val_token_count - T - 1)` and fills `x[b*T+t] = data[o+t]`, `y[b*T+t] = data[o+t+1]`. Sampling with
replacement and overlapping windows is fine: cheap and unbiased.

Note `token_count - val_token_count`: the last `val_token_count` tokens are the **validation set**. `data_split` sets `val_token_count` to `val_frac` (default
1%) of the tokens; training windows never reach into that tail. `get_val_batch` reads the same evenly spaced windows
every time, so validation losses from different moments are comparable. Validation = "text the model has never trained
on", the only honest measure of whether it generalizes rather than memorizes.

### 1.6 The chat format and answer-only masking

The child's training text is conversation, one turn per line:

```
User: Why is the sky blue?
Assistant: I am not sure. I know it is blue on sunny days. Do you know why?
User: That is a fine answer. Nobody knows everything.
Assistant: Yes. I will ask questions when I do not know.

User: ...           <- a blank line separates conversations
```

`User:` is the parent, `Assistant:` is the child. To the model this is only text with those words in it; there is no
special "speaker" mechanism. At chat time the program writes `User: <your words>\nAssistant:` and lets the model continue.

![Targets and the answer-only mask](docs/images/manual/targets_mask.svg)

With `--answer-only`, the loss counts only the child's lines. Why? If the model were also scored on predicting the
parent's lines, it would spend its small capacity learning to write parent questions, and might answer a question with
another question. We want it to learn to *reply*.

How it is implemented (`build_answer_mask`, then `get_batch`):

1. Scan the raw bytes for the literal string `Assistant:`. A reply starts right after it and runs to the end of that line.
   Then it also includes either the following blank line (the conversation ended) or the next `User:` label (5 bytes).
   Those extra bytes matter: they teach the model *when its reply is over* (it must predict the newline and the `User:`
   that follows).
2. These flags are first set **per byte**, then copied **per token**: `answer_mask[k]` is the flag of the byte at running position
   `pos`, and `pos += tk->slen[data[k]]` moves by the byte length of each token. This works because tokens are
   consecutive pieces of the text. (BPE chunks never cross line breaks inside a merge in a way that would split this
   assumption; flags are by the token's first byte.)
3. In `get_batch`, if `mask_answers` is on and the *target* token is not in a reply, the target is set to **`-1`**:

```c
y[b * T + t] = data[o + t + 1];
if (train_options.mask_answers && answer_mask && !answer_mask[o + t + 1]) y[b * T + t] = -1;   /* not part of a reply: no loss here */
```

`forward()` and `backward()` skip targets of -1. The model still *reads* the parent's words as input (it must, to answer
them); it just is not graded on producing them. The log for the child corpus says `60337 replies, 53.8% of the tokens are
trained on`. If no `Assistant:` is found at all, the code prints a message and falls back to training on everything.

**Try it.** This works and prints the tokenizer and masking lines in a few seconds (tiny model, one step, nothing
important is overwritten):

```bash
cd /tmp && OMP_NUM_THREADS=1 /home/sudocpp/Desktop/SLM/bin/stacked_gpt \
  --data /home/sudocpp/Desktop/SLM/data/child_train_age5.txt --answer-only --vocab 512 \
  --embd 32 --heads 2 --seq 64 --stages 2 --steps 1 --batch 2 --save /tmp/tiny_try.bin
```

Look for `bpe: learned 256 merges`, the `first merges:` line, `bytes/token`, and `answer-only loss: ... % of the tokens`.
Re-run with `--vocab 1024` and watch bytes/token rise. Run without `--answer-only` and notice the line disappear.

**Common misunderstandings.**
(a) "Tokens are words": they are frequent byte groups; "farm" may be one token, a rare word several. (b) "Answer-only means
the model cannot see the questions": it sees everything; only the *grading* is limited to replies. (c) "`-1` is a token":
it is a marker for "no target here".

---

## 2. The model as ONE flat array of numbers

> **In plain words.** Picture one enormously long row of numbered boxes, each holding one weight. A separate map says "boxes 0 to 131,071 are the word table", and so on. Saving the model means writing out the boxes.

### 2.1 The structs (`sgpt.h`)

**`Config`** fixes the shape of everything:

```c
typedef struct { int V, T, C, NH, L, win, stride, sink; } Config;
```

- `V` vocabulary size, `T` context length (max tokens it sees at once), `C` **width** (every token inside the model is a
  vector of `C` numbers, also called "channels" or `n_embd`), `NH` number of attention heads (head size is `C/NH`),
  `L` the maximum number of layers the array has room for.
- `win`, `stride`, `sink` describe sparse attention (which earlier positions a token may look at); the attention chapter
  covers them.

**`Ptrs`** is a set of *named pointers* into the flat array: `token_embedding`, `final_norm_gain`, `final_norm_bias`, and for each layer `l[i]` the 12 tensors
`attn_norm_gain attn_norm_bias qkv_weight qkv_bias attn_proj_weight attn_proj_bias mlp_norm_gain mlp_norm_bias mlp_up_weight mlp_up_bias mlp_down_weight mlp_down_bias`. A `Ptrs` allocates nothing; each pointer is just
`base + offset`.

**`Model`** holds `Config c`, the count `n`, and four arrays each of length `n`:

```
params   the weights
grads    gradient of the loss with respect to each weight (backward() ADDS into it, so it is zeroed before each step)
m, v     AdamW's two running averages per weight (optimizer memory)
```

plus `P` and `G` (two `Ptrs` views of `params` and `grads`), the tokenizer, the RoPE tables (`rope_cos`, `rope_sin`), the activation
id table (`act`), the `mixed` and `optim` flags, and an optional `lora` adapter (a later chapter).

Training options (`TrainOpts train_options`, one global defined in `train.c`) hold layer-wise learning-rate decay, checkpoint
interval, `val_frac`, `val_batches`, `mask_answers` (the flag from 1.6), timed-run seconds, `reverse_roles`, and
`start_frac`. They are the knobs shared by the command line and the TUI.

### 2.2 `layout()`: the one place that defines the order

```c
#define TAKE(ptr, len) do { if (base) (ptr) = base + n; n += (len); } while (0)
TAKE(p->token_embedding, (size_t)c->V * C);
for (int l = 0; l < c->L; l++) { TAKE(attn_norm_gain, C); TAKE(attn_norm_bias, C); TAKE(qkv_weight, 3*C*C); ... }
TAKE(p->final_norm_gain, C); TAKE(p->final_norm_bias, C);
```

Called with `base == NULL` it only counts; with a base pointer it also assigns every pointer. `model_init` calls it once to
count, allocates, then calls it again for `P` (over `params`) and `G` (over `grads`): **same offsets, different arrays**.

Memory order:

```
| token_embedding (V*C) | layer 0 | layer 1 | ... | layer L-1 | final_norm_gain (C) final_norm_bias (C) |
              ^ attn_norm_gain attn_norm_bias qkv_weight qkv_bias attn_proj_weight attn_proj_bias mlp_norm_gain mlp_norm_bias mlp_up_weight mlp_up_bias mlp_down_weight mlp_down_bias  (contiguous)
```

Why ONE flat array? (the file header gives the reasons; I checked they hold in the code)
- The optimizer is a loop over index ranges, no special cases per tensor.
- Saving is a single `memcpy`/`fwrite` of `n` numbers (`model_to_buf`).
- Growing copies a whole layer with one `memcpy` (`layer_size` reals; see `model_resize`, `grow_copy`).
- "Train only these layers" is just a list of `Range{off,len}` slices (the `--freeze-layers` option).
- `grads`, `m`, `v` having the **same layout** means that index `i` in all four arrays refers to the same weight, so the
  update for weight `i` needs only `params[i], grads[i], m[i], v[i]`.

### 2.3 What each tensor is

Inside the network, each token position carries a vector of `C` numbers called the **residual stream** (think of it as
the running "notes" about that token). Each layer reads it and adds to it. (The forward-pass chapter shows this in action;
here is just what the parameters are.)

| Tensor | Shape | Role |
|---|---|---|
| `token_embedding` | `[V][C]` | Token embedding: row `i` is the vector for token id `i`. Also reused as the output head (below) |
| `attn_norm_gain, attn_norm_bias` | `[C]`, `[C]` | LayerNorm before attention: rescales each position's vector to mean 0 / variance 1, then multiplies by gain `w`, adds shift `b` |
| `qkv_weight, qkv_bias` | `[3C][C]`, `[3C]` | One matrix producing the **query, key and value** vectors of each head, stacked (3C outputs) |
| `attn_proj_weight, attn_proj_bias` | `[C][C]`, `[C]` | Attention output projection: mixes the heads' results back into the stream |
| `mlp_norm_gain, mlp_norm_bias` | `[C]`, `[C]` | LayerNorm before the MLP |
| `mlp_up_weight, mlp_up_bias` | `[4C][C]`, `[4C]` | MLP "fully connected" up-projection to 4C hidden units |
| `mlp_down_weight, mlp_down_bias` | `[C][4C]`, `[C]` | MLP down-projection back to C |
| `final_norm_gain, final_norm_bias` | `[C]`, `[C]` | Final LayerNorm before producing scores |

There is **no position table**. Position is injected by RoPE inside attention (section 3.2), so no parameters are needed.

**Weight tying.** At the end, the model must turn a `C`-vector into `V` scores (one per possible next token). The program
reuses `token_embedding`: score of token `i` = dot product of the final vector with row `i` of `token_embedding`. Reason: "token `i`" has one
meaning both when read and when predicted, so one table serves both jobs, and it saves `V*C` parameters (131,072 here;
without tying the model would be ~10% bigger).

### 2.4 Why `[out][in]` storage

A matrix with `Co` outputs and `Ci` inputs is stored row-major as `W[o*Ci + i]`, so row `o` holds all the weights that
produce output `o`:

```
y[o] = bias[o] + sum over i of  W[o*Ci + i] * x[i]
```

Computing `y[o]` therefore walks a contiguous stretch of memory: fast (cache friendly). It is the same as PyTorch's
`nn.Linear`. So `qkv_weight` has 3C rows of C inputs: `3*C*C` numbers.

### 2.5 Parameter count by hand for the child model

Child model: `C = 128`, `NH = 4` (head size 32), `L = 6`, `V = 1024`, `T = 256`.

Per layer, from the `TAKE` lines:

```
attn_norm_gain + attn_norm_bias     = 128 + 128                  =     256
qkv_weight            = 3 * 128 * 128 = 49,152
qkv_bias            = 3 * 128                    =     384
attn_proj_weight             = 128 * 128                  =  16,384
attn_proj_bias             = 128
mlp_norm_gain + mlp_norm_bias     = 128 + 128                  =     256
mlp_up_weight             = 4 * 128 * 128              =  65,536
mlp_up_bias             = 4 * 128                    =     512
mlp_down_weight             = 128 * 4 * 128              =  65,536
mlp_down_bias             = 128
                                             ----------
                                              198,272
```

Closed form `layer_size = 12 C^2 + 13 C = 12*16384 + 13*128 = 196,608 + 1,664 = 198,272`. Matches.

```
token_embedding         = 1024 * 128             =   131,072
6 layers    = 6 * 198,272            = 1,189,632
final_norm_gain + final_norm_bias = 2 * 128                =       256
                                     -----------
TOTAL                                = 1,320,960
```

`logs/child_run2.log` prints `model: 6 layers max, width 128, vocab 1024, 1.32M params`. It matches.
In memory that is `1,320,960 * 8` bytes = 10.6 MB for the weights, and the same again for each of `grads`, `m`, `v`
(about 42 MB for the four arrays; `real` is `double`).

I also verified the formula on the tiny model from the Try-it above (V=512, C=32, L=2): `512*32 + 2*(12*1024 + 13*32) + 64 =
16,384 + 25,408 + 64 = 41,856` parameters; the saved file was 336,948 bytes = header (8 + 44 + 2*256*4 = 2,100) +
41,856 * 8. Exactly.

Notice where the parameters are: each layer is ~198K, mostly the two MLP matrices (131K) and the attention matrices
(65K). The embedding is a big, but not dominant, chunk. For small models the embedding table is a large fraction; that is
why vocabulary size is a real design decision.

**Try it.** Read the line `model: ... params` in any run's output, and compare with `V*C + L*(12*C*C+13*C) + 2*C` on a
calculator. Try `--embd 64 --heads 4 --stages 4 ...` and predict the number first. Note `--embd` must divide by `--heads`
and `embd/heads` must be even (RoPE rotates pairs).

**Common misunderstandings.** (a) "The model has an `attn_proj_weight` per head": no, `attn_proj_weight` is one `[C][C]` matrix applied after the
heads are joined. (b) "More layers = bigger embedding": no, the embedding depends on `V` and `C` only. (c) "The gradient
array is something extra to store in the file": it is scratch; only `params` is saved.

---

## 3. Initialization, identity blocks, RoPE and activations

### 3.1 Initialization (`model_init`) and why identity blocks matter

> **In plain words.** Weights start as small random numbers so that they can grow different from each other. The last table of each layer starts at zero, so a new layer adds nothing until it has learned something useful.

`model_init(M, &c, sd)` allocates (`calloc`: everything starts at 0), lays out, then fills:

| Tensors | Initial value |
|---|---|
| `token_embedding`, every `qkv_weight`, every `mlp_up_weight` | random normal, mean 0, standard deviation `sd` (0.02 everywhere in this program, GPT-2 style) |
| every `attn_norm_gain`, `mlp_norm_gain`, `final_norm_gain` (LayerNorm gains) | 1 |
| **`attn_proj_weight`, `mlp_down_weight`, and all biases** | **0** |

Why random at all? If all weights were equal, every hidden unit would compute exactly the same thing and receive exactly
the same gradient, so they would stay identical forever (the "symmetry problem"). Random values break the tie. Why small?
Large initial values would give wild outputs and huge gradients; 0.02 keeps the early signals tame.

**The key trick.** Each block (layer) computes, with `x` the residual stream:

```
x = x + Attention( LN1(x) )          <- ends with the attn_proj_weight matrix
x = x + MLP( LN2(x) )                <- ends with the mlp_down_weight matrix
```

If `attn_proj_weight`/`attn_proj_bias` and `mlp_down_weight`/`mlp_down_bias` are all zero, the two added terms are exactly zero and the block computes
`x -> x`: the **identity function**. A fresh model is therefore `embedding -> (nothing happens in L layers) -> final norm
-> output`, a (useless) very shallow model, and it is a valid starting point.

Why this makes growing possible. Suppose you trained 2 layers and now want 4. `model_resize` (in `save_load.c`) creates a
bigger model, copies the trained weights in, and leaves the new layers at their identity init. The grown model computes
**exactly** the same function as before: the loss does not jump. In contrast, adding randomly initialized layers would
inject noise into the stream and damage what was learned. After growing, training continues with the extra capacity
available to be used.

"But if the outputs are zero, can the new layer ever learn?" Yes, and this is a subtle point. Let `out = attn_proj_weight * h` where
`h` is the attention result. The gradient with respect to `attn_proj_weight` is `(gradient arriving at out) * h`, and `h` is non-zero
because `qkv_weight` is random (this is why `qkv_weight` and `mlp_up_weight` are *not* zero). So `attn_proj_weight` moves away from zero at the very first
step. The gradient for `qkv_weight` itself is initially exactly zero (it must flow through `attn_proj_weight` = 0), but becomes non-zero
right after `attn_proj_weight` has moved. The same reasoning holds for the MLP: `mlp_down_weight` learns first, then `mlp_up_weight` follows. If *everything*
were zero, nothing would ever move; that is why only the output projections are zeroed. (I derived this from the layout
and the residual structure; the code comment states the first half of it.)

Layer copy (`--init copy`, `grow_copy` in `stacking.c`) is the alternative: new layers become copies of trained ones. The
function changes a little, but since residual blocks only add small refinements, the copy is a decent starting point.
Both choices exist because they behave differently; identity is the safe one.

**Try it.** The built-in consistency tests exercise this: `bin/stacked_gpt_selftest --selftest` must print
`SELFTEST PASSED`. For a hands-on view, train a small model with `--stages 2,4 --steps 100,100` and look at the log: the
loss at the first step of stage 2 should be about the loss at the end of stage 1 (no jump). Add `--init copy` and compare.

**Common misunderstandings.** (a) "Identity layers do nothing, so they are wasted": they do nothing *at first*; gradient
descent turns them into useful layers. (b) "Zero init everywhere is the simplest": it would freeze learning (symmetry).

### 3.2 RoPE: rotary position embedding

> **In plain words.** Word order matters. To mark position, the program turns parts of each query and key like clock hands: the later the word, the further they turn. Comparing two words then depends on the angle between their hands, which reflects how far apart they are.

**The problem.** Attention compares tokens by their content, but word order matters ("dog bites man" differs from "man
bites dog"). The model needs *some* way to know where a token is. Old GPT models added a learned position vector to each
token. This program uses **RoPE**, which needs no learned parameters.

**The intuition.** Take the query or key vector of one attention head (length `hs = C/NH`, 32 here). Think of it as
`hs/2 = 16` **pairs** of numbers; each pair is a point in a 2-D plane. For a token at position `t`, rotate pair `i` by the
angle `t * theta_i`. A token at position 0 is not rotated; position 5 is rotated by 5 steps; and so on.

Why this encodes *relative* position: attention scores come from the **dot product** of a query (at position `p`) and a key
(at position `q`). The dot product of two 2-D vectors depends on the angle between them, and rotating one by `p*theta` and
the other by `q*theta` leaves a difference of `(p-q)*theta`. So the score depends on the content of the two tokens and on
how far apart they are, `p - q`, but not on their absolute positions. Nothing has to be learned for that to work.

**With numbers.** Suppose a pair turns 30 degrees per position and both the query and key start as `[1, 0]`. A query at position 3 is turned 90 degrees and a key at position 1 is turned 30 degrees. The angle between them is 60 degrees and the dot product is `cos 60 = 0.5`. Move both four places later (210 and 150 degrees) and it is still 0.5.

![Rotating queries and keys](docs/images/guide/rope_rotation.svg)

The formula as implemented in `model_init`:

```c
double ang = t * pow(ROPE_BASE, -2.0 * i / hs);        /* ROPE_BASE = 10000 */
M->rope_cos[t*h2 + i] = cos(ang);   M->rope_sin[t*h2 + i] = sin(ang);
```

so `theta_i = 10000^(-2i/hs)`. Pair 0 rotates fastest (`theta_0 = 1` radian per position), the last pair slowest
(`10000^(-30/32)`, about 0.0002). Fast pairs distinguish neighbouring positions; slow pairs distinguish distant ones, like
the hands of a clock (seconds, minutes, hours). The tables are computed once for every position `t < T` and every pair
`i`, laid out `[T][hs/2]`. Applying the rotation to a pair `(x0, x1)` is the usual 2-D rotation:

```
x0' = x0*cos - x1*sin
x1' = x0*sin + x1*cos
```

(done by `rope_head` / `rope_rows` in `kernels_forward.c`; those functions take a sign `sgn` so the backward pass can
rotate the other way.) The rotated queries and keys are what is stored afterwards (`qkv` in `LayerActs`, and the KV
cache keeps keys *after* rotation).

This is also why `C/NH` must be even: you cannot form pairs from an odd count, and `model_from_buf` rejects such a header.
It also explains why the context length `T` is both a config value and the RoPE table length: the table has exactly `T`
rows.

**Try it.** `--seq 256` is the default for the child model; try `--seq 128` and notice the activation memory in the log
(`MB activations`) drop. Positions beyond `T` do not exist in the tables, so the model can never be asked to read more
than `T` tokens at once.

**Common misunderstandings.** (a) "RoPE adds a vector to the token": it *rotates* queries and keys inside attention; the
residual stream itself carries no position. (b) "The model knows absolute position": it mostly knows relative offsets.

### 3.3 Activation functions (`activations.c`)

> **In plain words.** An activation is a bend applied to each number. Without a bend, two tables in a row could be multiplied into one table, so extra layers would add nothing. For example, with "keep positives, zero negatives", the list `[-2, 0.5, 3]` becomes `[0, 0.5, 3]`.

The MLP is `fc (C -> 4C)`, then an **activation function** applied to each of the 4C numbers, then `fp (4C -> C)`. Without
the activation in the middle the two matrices would collapse into one linear map, and a deep network would be no more
expressive than one layer. The nonlinearity is what lets the network compute anything interesting.

By default every unit uses **GELU** (id 0), `x * Phi(x)` where `Phi` is the normal CDF, approximated as
`0.5 x (1 + tanh(0.79788 (x + 0.044715 x^3)))`. Intuitively it is a smooth version of "pass positive values through, mostly
suppress negative ones" (ReLU), without ReLU's hard corner.

![The six activation curves](docs/images/manual/activations.svg)

Six functions exist (`ACT_NAMES`, `act_f`, `act_d`):

| id | name | f(x) | derivative |
|---|---|---|---|
| 0 | gelu | tanh approximation above | product and chain rule (in the file) |
| 1 | relu2 | `x>0 ? x^2 : 0` | `x>0 ? 2x : 0` |
| 2 | tanh | `tanh(x)` | `1 - tanh^2` |
| 3 | silu | `x * sigmoid(x)` | `s (1 + x (1-s))` |
| 4 | linear | `x` | 1 |
| 5 | sigmoid | `1/(1+e^-x)` | `s (1-s)` |

Each function has a derivative because training needs `act_d`: backpropagation multiplies the incoming gradient by the
slope of each function at the input it saw. That is why the forward pass saves the pre-activation (`mlp_hidden`) as well as the
output (`mlp_activated`).

**Mixed mode** (`--mixed-act`, `set_act_mode`): hidden unit `j` uses function `j % 6`, so every group of 6 neighbours
covers all six types, and the table `M->act` (4C bytes) is shared by all layers. Because it is shared, layers can still
be copied freely when growing. The motivation (in the file's comment) is variety: different shapes act as different
building blocks, including a pure `linear` pass-through that keeps a straight path, and the analysis tool can ablate units
by type. Whether it actually helps a model this small is an open experiment; the default is plain GELU. The mode is stored
in the model file's flag bits, so it survives save/load.

**Try it.** Train two identical tiny runs, one with and one without `--mixed-act`, same seed (the seed is fixed at 1337
unless changed) and compare the validation loss at the end. At this scale, expect small differences. (I have not run this
comparison; it is a suggested experiment.)

**Common misunderstandings.** (a) "Activations are applied between layers": here they are only inside the MLP; the
residual stream between layers is not passed through one. (b) "Mixed activations make the model smarter automatically": it
is a variation to experiment with.

### 3.3b The math of each activation, and which shapes it suits

**The building-block idea.** Follow one number `x` into the MLP. Each hidden unit computes `f(w*x + b)`, and the output is a weighted sum of all the units:

```
output = v1*f(w1*x + b1) + v2*f(w2*x + b2) + ... + d
```

`w` squeezes or flips the curve of `f`, `b` slides it sideways, and `v` stretches it up or down. The network builds a shape by adding these copies together, so the shape of `f` decides which targets are easy to build. In the real model `x` is a list of numbers, but the idea is the same.

**Values and slopes.** The slope matters because it is what carries the learning signal back.

| Function | f(-2) | f(0) | f(2) | slope at -2 | slope at 0 | slope at 2 |
|---|---:|---:|---:|---:|---:|---:|
| gelu | -0.05 | 0 | 1.95 | -0.09 | 0.50 | 1.09 |
| relu2 | 0 | 0 | 4 | 0 | 0 | 4 |
| tanh | -0.96 | 0 | 0.96 | 0.07 | 1.00 | 0.07 |
| silu | -0.24 | 0 | 1.76 | -0.09 | 0.50 | 1.09 |
| linear | -2 | 0 | 2 | 1 | 1 | 1 |
| sigmoid | 0.12 | 0.50 | 0.88 | 0.10 | 0.25 | 0.10 |

**What each one is naturally good at**

| Function | Shape | Natural fit | Weakness |
|---|---|---|---|
| gelu | smooth ramp with a small dip | general purpose; bends and corners that are slightly rounded | little signal for very negative inputs |
| silu | much like gelu, with a wider dip | general purpose, smooth curves | much like gelu |
| relu2 | flat, then a parabola | squares, curves that speed up | no signal at all for negative inputs; large values grow very fast |
| tanh | S from -1 to 1 | on/off switches, S-bends, things with a positive and a negative side | almost no slope far from 0 |
| sigmoid | S from 0 to 1 | gates ("how much, from none to all") | same flat ends, and its steepest slope is only 0.25 |
| linear | straight line | copying or rescaling a value unchanged | can only ever make straight lines |

**Some exact identities** show the building blocks at work:

```
relu2(x) + relu2(-x) = x^2          two units make a perfect parabola
gelu(x)  - gelu(-x)  = x            two units make a perfect straight line
silu(x)  - silu(-x)  = x            the same for silu
sigmoid(x) = (tanh(x/2) + 1) / 2    sigmoid is a squeezed, shifted tanh
tanh(x+1) - tanh(x-1)               a bump centred on 0
```

Because `v` and `d` can rescale and shift any output, the last-but-one line means tanh and sigmoid can build the same shapes. They differ in how easily training finds them.

**Why linear alone cannot bend.** `v*(w*x + b) + d` multiplies out to `(v*w)*x + (v*b + d)`, which is a straight line again. Adding more linear units only adds more straight lines, and the sum is still straight.

**A measured comparison.** I wrote a small separate test, `docs/activation_fit.py` (Python with NumPy, not your C program). One input, 8 hidden units, one output, 4,000 training steps, inputs from -2 to 2. The numbers are the mean squared error (lower is better), taking the middle result of 7 random starts.

| Target shape | gelu | relu2 | tanh | silu | linear | sigmoid |
|---|---:|---:|---:|---:|---:|---:|
| straight line | <0.0001 | <0.0001 | <0.0001 | <0.0001 | <0.0001 | <0.0001 |
| parabola x^2 | <0.0001 | <0.0001 | <0.0001 | <0.0001 | 1.47 | <0.0001 |
| corner abs(x) | 0.0001 | 0.0006 | 0.0001 | 0.0002 | 0.34 | <0.0001 |
| S-bend tanh(3x) | <0.0001 | 0.005 | <0.0001 | <0.0001 | 0.12 | <0.0001 |
| wave sin(3x) | <0.0001 | 0.134 | <0.0001 | 0.0001 | 0.43 | <0.0001 |
| sharp step | 0.005 | 0.019 | 0.0001 | 0.0064 | 0.063 | 0.001 |

What this shows:

- Every bending function can approximate most smooth shapes, so no activation is tied to one type of function.
- Linear fails on everything except the line.
- tanh did best on the sharp step, with sigmoid next.
- relu2 had the most trouble with the wave and the step in this setup, even though it can build a parabola exactly.

This is a one-number toy. It does not tell you which activation is best for language in your model. For that, train with and without `--mixed-act` and compare validation loss, then use `--analyze` to see which units the model relies on.

**Try it.** Run `python3 docs/activation_fit.py`, then change the number of hidden units `H` from 8 to 2 and see which shapes become hard.

---

### 3.3c Choosing an activation for every node (`src/auto_act.c`)

Picture a layer with 512 nodes. Instead of giving all of them the same curve, each one can use whichever of the six curves lowers the loss most. Trying every choice by brute force would be far too slow, so the program estimates first and checks afterwards.

**1. Estimate.** Backpropagation already tells us, for each node and token, the slope `g` of the loss with respect to the node's output. If we switch functions, the output changes by `d = new(x) - old(x)`. The estimated change in loss is:

```
estimate = sum(g * d) + 1/2 * N * sum((g * d)^2)        N = number of scored tokens
```

A negative estimate means the switch should help. The second term is a penalty for big changes, because a slope is only trustworthy for small ones.

**A small example** with two tokens, so `N = 2`. A node has slopes `g = [0.2, -0.1]`, and a new function would change its outputs by `d = [-0.3, 0.1]`:

```
g * d            = [-0.06, -0.01]
sum              = -0.07
sum of squares   = 0.0037
estimate         = -0.07 + 0.5 * 2 * 0.0037 = -0.066      (negative: worth trying)
```

**2. Verify.** The best candidates are applied a few at a time and the network is run again. A group is kept only if the measured loss really fell; otherwise it is undone and retried in smaller groups. There are at most 20 such measurements per pass.

The weights are not touched by a selection pass. Training carries on afterwards and adapts them to the new functions.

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

## 4. Saving and loading

> **In plain words.** A model file is a label saying what shape the model is, then the tokenizer's list of merges, then all the weights in order.

### 4.1 The buffer format (`model_io.c`)

A saved model is exactly one byte buffer, written to disk with no extra framing (`save_load.c: save_model`) or compressed
into a database row (`database.c`). `model_to_buf` builds it:

```
offset 0     8 bytes   magic "SGPT3" padded with zeros
offset 8     11 ints   header:  V, T, C, NH, L, sizeof(real), flags, win, stride, sink, nm
then         2*nm ints the merge list: (a,b) for merge 0, 1, ...
then         n reals   all parameters in layout() order
```

`flags` packs two settings in one int: `mixed | optim << 1` (bit 0 = mixed activations, bit 1 = Muon optimizer). The
header size depends on `nm` (merges), but the rest is exactly `n * sizeof(real)` bytes where `n` follows from the config. So
the total length of a valid file is *computed*, and `model_from_buf` insists on an exact match
(`len != hb + n * sizeof(real)` gives "model data has the wrong size"). Check with the example in section 2.5: 336,948
bytes = 2,100 header + 41,856 * 8.

The data is written in the machine's native byte order and `real` size (4 or 8 bytes, recorded in the header and checked
at load: "saved with a different float size"). So a file is not portable across architectures, and a `float` build
cannot read a `double` file. Fine for a single-machine learning project.

### 4.2 Loading defensively (`model_from_buf`)

The buffer is data from outside, so it is validated before it is trusted:
- Magic `SGPT1`/`SGPT2` gives a specific message "older version, please retrain"; anything not starting with `SGPT3`
  gives "not a model from this program".
- `buf_hdr_bytes` checks the buffer is long enough to hold the merge list it declares.
- The sanity limits: `V` in 256..65536, `T` 2..4096, `C` up to 4096, `C % NH == 0`, head size even, `L` 1..64,
  `nm <= V - 256`.
- The merge list goes through `tok_finalize`, which verifies each merge refers to existing ids.
- Only then `model_init` allocates the model (random init, immediately overwritten by `memcpy` of the stored
  parameters), `set_act_mode` and `optim` are restored, and the tokenizer is attached.

A corrupt file therefore yields an error message rather than a crash or a giant bogus allocation. `load_model` (command line)
prints it and exits; the TUI calls `model_from_buf` directly so it can show the message and carry on.

### 4.3 What is NOT saved

- **Gradients**: scratch, recomputed every step.
- **Adam's `m` and `v`** (the optimizer's running averages): not saved. On load they start at zero. In practice a resumed
  run takes a few steps to "warm up" the optimizer again; the weights themselves are exact. That is why
  `CLAUDE.md` calls this harmless.
- **The learning-rate position**: also not saved, which is why `--start-frac` exists.
- **RoPE tables, token byte strings, the hash table**: derived data, rebuilt on load from config and merges.
- **A LoRA adapter** (when active) is not part of this buffer; it has its own `.lora` file (a later chapter). `model_free`
  and `model_resize` deal with it; `model_resize` merges it into the weights first (the code prints a note).

### 4.4 `model_resize` (growing)

```c
Model N; Config c = M->c; c.L = newL; model_init(&N, &c, 0.02);       /* new model: identity layers */
memcpy(N.P.wte, M->P.wte, V*C*sizeof(real));
for (int l = 0; l < M->c.L; l++) memcpy(N.P.l[l].ln1w, M->P.l[l].ln1w, ls*sizeof(real));
memcpy(N.P.lnfw, M->P.lnfw, 2*C*sizeof(real));
```

That is the entire idea: a new, bigger model whose extra layers are at identity init; copy the embedding, each old layer (a
layer is contiguous in memory, so one `memcpy` per layer), and the final LayerNorm (`final_norm_gain` and `final_norm_bias` are adjacent). The
old layers keep their numbers, and the new layers sit on top, just before the final norm. The tokenizer pointers are
moved (ownership transfers; the old struct is zeroed). Gradients and Adam state restart at zero.

Important detail of when the model is allocated: in a multi-stage run (`--stages 2,4,8`) `main.c` allocates once at the
*final* depth and "growing" only changes how many layers are active during that stage. `model_resize` is for the other
case: loading a saved 6-layer file and asking for more (`--load` plus `--stages` larger than the file).

### 4.5 The database, briefly (`database.c`)

Only built when SQLite and zstd are found (`HAVE_DB`; otherwise stubs print how to enable it). One SQLite file with two
kinds of tables:
- `docs`: training text, compressed with zstd in ~1 MiB chunks, de-duplicated by a unique FNV-1a hash of each chunk
  (ingesting the same text twice stores nothing new).
- `models`: whole saved models (the same buffer as section 4.1, after a byte-shuffle of the float weights, which makes
  zstd compress better), with name, layers, width, heads, context and save date columns, used by the TUI's `/save` and
  `/load`.

The facts feature (`facts.c`, another chapter) is also stored in SQLite. This file is only about text and models.

**Try it.** After the tiny run in section 1, load it back and generate to see that the file round-trips:
`bin/stacked_gpt --load /tmp/tiny_try.bin --stages 2 --steps 1 --batch 2 --data <file> --save /tmp/tiny_try2.bin`, then
compare sizes with `ls -l` (they should be identical). Flip one byte or truncate the file with `head -c 1000
/tmp/tiny_try.bin > /tmp/bad.bin` and try `--load /tmp/bad.bin`: you should get "model data has the wrong size", not a crash.
(I verified the first file size; the truncation test is the expected behaviour from reading the code.)

**Common misunderstandings.** (a) "Saving stores the training state, so resuming is seamless": only weights, tokenizer and
config. (b) "The tokenizer is a separate file": it is inside the model file, so a model always travels with the tokenizer
it was trained with (the embedding rows only make sense with it).

---

## 5. The random-number generator and determinism

> **In plain words.** A computer's "random" numbers come from a formula with a starting value, the seed. The same seed gives the same sequence, so you can rerun an experiment exactly.

`rng.c` is a custom generator, not C's `rand()`. State: one global `uint64_t rng_state = 1337`.

```c
uint32_t rnd32(void)
{
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    return (uint32_t)((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
}
```

This is **xorshift64***: three xor-shifts scramble the bits of the state, a multiplication fixes up the weak low bits, and
the best (top) 32 bits are returned. The period is 2^64 - 1 (the state must never be 0). It is not cryptographic, only
well mixed and fast.

- `rnd_uniform()` returns `(r + 1) / (2^32 + 1)`: a number strictly between 0 and 1, never exactly 0 or 1, so `log()`
  below is safe.
- `rnd_normal()` uses the **Box-Muller transform**: for two uniform numbers `u1, u2`, `sqrt(-2 ln u1) * cos(2 pi u2)` is
  normally distributed (the bell-curve numbers used for weight init).
- `fnv1a(bytes, n)` is the FNV-1a hash: start from a constant, for each byte `h = (h xor byte) * prime`. Used for the
  chunk hash table in the tokenizer and for the database dedupe hash.

Who uses randomness: weight init (`rnd_normal`), batch offsets (`rnd32` in `get_batch`), text sampling in `generate`,
synthetic data.

**Why our own, and why determinism matters.** `rand()` differs between platforms and library versions. With a home-made
generator, "same seed" means "same numbers" everywhere. Then:
- The **selftest** can compare against expectations, and numerical gradient checks are reproducible, so a failure is a real
  bug, not bad luck.
- You can **change one thing at a time** (say `--mixed-act`) and know any difference in the loss curve comes from that
  change and not from a different random start or different batches. Machine learning results vary run to run enough that
  comparing experiments without fixed randomness is guesswork.
- Bug reports are reproducible: a crash at step 4000 can be replayed.

One caveat I found while reading: the seed is the compile-time default 1337 (I grepped `main.c` and `selftest.c`, no
`--seed` flag exists), so *every* run starts identically unless the code seeds `rng_state` itself. Also, OpenMP threads
may sum floating-point numbers in a different order if the thread count changes, so bit-exact equality across different
`OMP_NUM_THREADS` is not guaranteed; the tests use `OMP_NUM_THREADS=1` when exactness matters.

**Try it.** Run the same tiny command from section 1 twice with `--steps 3` and diff the printed loss lines: they should be
identical (with the same thread count). That identity is the point of this file.

**Common misunderstandings.** (a) "Random means unpredictable, so tests cannot depend on it": pseudo-random numbers are a
deterministic function of the seed. (b) "A different seed is a different model architecture": same architecture, different
starting weights and batch order, and so a slightly different result.

---

## Summary of Part A

```
text file --try_load_file--> raw bytes --tok_train (BPE merges, once)--> tokenizer
                                  \--tok_encode--> token ids (data) [+ answer_mask: reply flags]
                                                     |
                  get_batch: x = window, y = x shifted by 1, y = -1 where not graded
                                                     v
Model = Config + ONE flat params array  (token_embedding | layer0 .. layerL-1 | lnf)   [grads, m, v: same layout]
        + RoPE tables + activation table + tokenizer
 identity init (attn_proj_weight = mlp_down_weight = 0) -> layers can be added without changing the output
 file = "SGPT3" + header + merges + params   (no Adam state, no LR position)
```

Part B takes this model in memory and walks through the forward and backward passes.

---

# Part B: How the model computes, learns from error, and speaks

This chapter follows one piece of text through the machine in three acts:

1. **Forward pass** - numbers go in, a prediction comes out (`kernels_forward.c`, `forward_backward.c`, `sparse_attention.c`).
2. **Backward pass** - the prediction is compared with the truth and we work out which weights to blame (`kernels_backward.c`, `forward_backward.c`, `acts_memory.c`).
3. **Generation** - the trained model writes text, one token at a time, and gets wrapped into a chatbot (`kv_generate.c`).

The last section explains why you can trust the hand-written math (`selftest.c`).

Throughout, the "tiny real shapes" are the ones from the first real run in CLAUDE.md:

| Symbol | Meaning | Value in the child run |
|---|---|---|
| `V` | vocabulary size (number of distinct tokens) | 1024 |
| `T` | context length (positions per sequence) | 256 |
| `B` | batch (sequences processed together) | 8 |
| `C` | width: numbers per token in the residual stream | 128 |
| `NH` | attention heads | 4 |
| `hs` | head size = `C / NH` | 32 |
| `N` | rows = `B * T` | 2048 |

A **tensor** is just a block of numbers in memory. Here every one is a row-major array of `real` (which is `double` in this repo), laid out as `(B, T, features)`: one row of numbers per token position.

---

## 1. The forward pass, one token through one layer

### 1.0 The big picture: the residual stream

Each token position owns a vector of `C = 128` numbers called the **residual stream** `x`. Think of it as a whiteboard that travels up through the network. Every layer (a "block") reads the whiteboard, computes a small update, and **adds** it back:

```
x  ->  x + Attention(LN1(x))   ->  that + MLP(LN2(that))
```

This "x + f(x)" shape is the single most important design choice, for two reasons:

* **The identity path stays open.** If `f(x)` is zero, the block does nothing. A newly added layer whose output projection is initialised to zero is *exactly* the identity (selftest check 4 proves it). That is what lets this project grow a model layer by layer without wrecking what it already knows.
* **Gradients flow straight down.** In backward, the "+" copies the incoming gradient unchanged to both inputs, so error signals reach the bottom layers without being squashed by a long chain of multiplications. This is why deep networks are trainable at all.

Data flow through one block (file: `forward()` in `forward_backward.c`; the names in `[]` are the buffers in `LayerActs`, see `sgpt.h`):

![One transformer block](docs/images/manual/transformer_block.svg)

The diagram below shows the same thing with the names used in the code.

```
 inp (x entering layer)  [N][C]
   |
   +-----------------------------------------+
   |                                         | (skip: x is carried along)
   v                                         |
 layernorm_forward -> [ln1]                  |
   v                                         |
 matmul_forward (Wqkv) -> [qkv]  [N][3C]     |
   v                                         |
 rope_rows (rotate q and k in place)         |
   v                                         |
 attention_forward -> [attn_mix] [N][C]          |
   v                                         |
 matmul_forward (Wap) -> [ap]                |
   v                                         |
 residual_forward:  [after_attn] = inp + ap  <-----+
   |
   +-----------------------------------------+
   v                                         |
 layernorm_forward -> [ln2]                  |
   v                                         |
 matmul_forward (Wfc) -> [mlp_hidden]  [N][4C]      |
   v                                         |
 act_forward (GELU etc.) -> [mlp_activated]           |
   v                                         |
 matmul_forward (Wfp) -> [fp]  [N][C]        |
   v                                         |
 residual_forward:  [block_out] = after_attn + fp <-----+
   |
   v   = input of the next layer
```

### 1.1 Embedding lookup (`encoder_forward`)

> **In plain words.** Each token number is a row number in a table. Looking it up gives the list of numbers that stands for that token.

A token id (e.g. 417) is just a number. The model needs a vector. `token_embedding` ("word token embedding") is a table with `V = 1024` rows of `C = 128` numbers; the embedding of token 417 is simply row 417 copied out:

```c
for (int i = 0; i < C; i++) o[i] = e[i];   /* e = token_embedding + tok * C */
```

No arithmetic at all, a table lookup. At the start of training the rows are random; training slowly moves them so that tokens used in similar ways end up with similar vectors. There is **no position embedding** added: position is injected later by RoPE (1.4).

### 1.2 LayerNorm (`layernorm_forward`)

> **In plain words.** Before each sub-step, re-centre and re-scale the list so its average is 0 and its typical size is 1. It is like grading on a curve.

For one row `x` of `C` numbers:

```
mean = (1/C) * sum x_i
var  = (1/C) * sum (x_i - mean)^2
rstd = 1 / sqrt(var + 1e-5)
out_i = (x_i - mean) * rstd * w_i + b_i
```

**With numbers.** For `[2, 4, 6, 8]`: mean 5, variance 5, so divide each distance from 5 by 2.236:

```
[2, 4, 6, 8]  ->  [-1.34, -0.45, 0.45, 1.34]
```

With `w = 1` and `b = 0` this is the output.

**What:** rescale the row so it has mean 0 and variance 1, then apply a learned per-channel scale `w` and shift `b`.
**Why:** as layers keep adding to the residual stream its numbers can drift big or small. Every matmul after that would then see wildly different input scales, and training becomes unstable. LayerNorm gives each sub-layer a well-behaved input regardless of how large the stream has grown. `w` and `b` let the network undo the normalisation if it needs to. The `1e-5` just prevents dividing by zero on a constant row. The code saves `mean` and `rstd` per row because backward needs them.

This model is **pre-LN**: the norm is applied to the *input of each branch* (`ln1` before attention, `ln2` before the MLP), and the residual stream itself is never normalised until the very end (`lnf`).

### 1.3 The QKV projection (`matmul_forward`)

> **In plain words.** From each token's list, three tables make three new lists: what it is looking for (query), what it offers (key), and what it passes on (value).

A **matmul** (matrix multiply) here is: for each row, `out[j] = sum_i inp[i] * W[j][i] + bias[j]`. `W` is stored `[out][in]` so each output is a dot product of two contiguous arrays (fast, and the compiler can vectorise it with `#pragma omp simd`).

The first matmul turns the normalised row `h1` (128 numbers) into 384 numbers, `[q | k | v]`, 128 each. Then each of the three is cut into `NH = 4` heads of `hs = 32` channels (head `h` owns channels `h*32 .. h*32+31`). No data is copied for the split, the code just indexes with `h * hs`.

### 1.4 RoPE: giving q and k a sense of position (`rope_head`, `rope_rows`)

Attention by itself is order-blind: it compares vectors and has no idea which came first. We need to inject position.

RoPE (rotary position embedding) does it by **rotating** the q and k vectors. The 32 channels of a head are grouped into 16 pairs (channel `i` is paired with channel `i + 16`, the "split-half" layout). Pair `i` at position `pos` is rotated by the angle `pos * 10000^(-2i/hs)`:

```c
x[i] = a*c - b*s;   x[i+h2] = a*s + b*c;     /* a 2x2 rotation */
```

Pairs with small `i` spin fast (fine position), large `i` slowly (coarse position), like the hands of a clock.

**Why this works:** rotations compose by adding angles. Rotate q by the angle for position `t` and k by the angle for position `j`; their dot product becomes `q . R(j - t) . k`, which depends only on the **distance** `j - t`, not on the absolute positions. So the model learns "what was said 3 tokens ago" rather than "what is at slot 83". Only q and k are rotated, not v (the content that gets carried).

### 1.5 Causal attention (`attention_forward`)

> **In plain words.** Each token asks the earlier tokens, and itself, "how relevant are you to me?", turns the answers into percentages, and takes that mix of their information.

This is the one place where positions talk to each other. Intuition:

> Every position writes three things. A **query** ("here is what I am looking for"), a **key** ("here is what I contain, as an index card"), and a **value** ("here is what I will hand over if you pick me"). The query asks, the keys answer by how well they match, and the values carry the information that actually flows.

![Which tokens can see which](docs/images/guide/causal_mask.svg)

![Attention as a weighted mix](docs/images/manual/attention_example.svg)

Per (batch, position `t`, head `h`) the code does exactly this:

1. **Scores:** `score_j = q_t . k_j / sqrt(hs)` for each allowed earlier position `j <= t`. The dot product is large when query and key point the same way. Dividing by `sqrt(32) = 5.66` keeps scores in a sane range: a sum of 32 products has a variance about 32 times larger than one product, and huge scores would make the softmax saturate (one weight 1.0, the rest 0, and no useful gradient).
2. **Softmax:** turn scores into weights that are positive and add to 1.
3. **Weighted sum:** `y_t = sum_j weight_j * v_j`, a blend of the values, mostly from whichever keys matched best.

**Causal** means `j <= t`: a position may look back, never forward. This is what makes next-token training honest (position 5 may not peek at the answer in position 6). The restriction is built into the key list (`sparse_keys`), not applied as a mask afterwards.

**A complete attention example with numbers.** Head size is 2, the query is `[1, 0]`, and there are three earlier positions:

| Position | Key | Value | query . key / sqrt(2) | Weight |
|---|---|---|---:|---:|
| 0 | [1, 0] | [10, 0] | 0.707 | 0.40 |
| 1 | [0, 1] | [0, 10] | 0 | 0.20 |
| 2 | [1, 1] | [5, 5] | 0.707 | 0.40 |

The output is `0.40*[10,0] + 0.20*[0,10] + 0.40*[5,5]`, which is about `[6.0, 4.0]`.

**A numeric softmax example.** Suppose a query has three scores `[2, 1, 0]`.

```
exp:     e^2 = 7.389   e^1 = 2.718   e^0 = 1.000      sum = 11.107
weights: 0.665         0.245         0.090            (sum = 1.000)
```

The best match gets 66.5% of the attention, not 100%: softmax is a soft, differentiable "pick the biggest". Note the code first subtracts the largest score (`a[ci] = exp(a[ci] - mx)`). Subtracting a constant from all scores does not change the result (the factor cancels in the division) but stops `exp()` overflowing for big scores.

The four heads each do this independently with their own slices of q/k/v, so different heads can learn different "where to look" habits (the previous word, the subject of the sentence, ...). Their 32-channel outputs are concatenated back to 128 channels in `attn_mix`.

### 1.6 Output projection and the first residual

`matmul_forward(L->ap, L->attn_mix, Wap, ...)` mixes the four heads' outputs (128 to 128). Then `residual_forward` computes `after_attn = inp + ap`. The attention block's job is done: the stream now contains information gathered from earlier positions.

### 1.7 The MLP (feed-forward) block

> **In plain words.** After gathering information from neighbours, each token thinks on its own: widen the list, bend each number, narrow it again, and add the result back.

Attention moves information *between* positions. The MLP processes each position *on its own*, like individual thinking:

```
ln2 -> matmul to 4C = 512 numbers -> activation -> matmul back to 128 -> add to the stream
```

* **Why 4x wider:** the wide middle layer gives room for many "feature detectors" (each hidden unit is one question about the token, e.g. "is this a farm animal?"). The usual transformer choice is 4x.
* **Why an activation function:** without a non-linearity, two matmuls in a row collapse into one matmul, and no amount of depth would help. The activation (`act_forward`, definitions in `activations.c`) is GELU by default: roughly "pass positive values, squash negative ones, smoothly". In `mixed` mode each hidden unit `j` uses activation `j % 6` from a set of six. The code is the same, `act[j]` picks the function per column.
* The result is added to the stream: `block_out = after_attn + fp`. `block_out` feeds the next layer.

(`M->ablate_layer`/`ablate_unit` is an analysis hook that zeroes one hidden unit to see what it did; ignore it normally.)

### 1.8 After the last layer: final norm, logits, softmax, loss

> **In plain words.** Compare the finished list with every token's row in the table. Higher dot product means "more likely next". Softmax turns those scores into probabilities.

```
xf     = LayerNorm(x_L)                          [N][C]     (lnf)
logits = xf . token_embedding^T                              [N][V]     (no bias)
```

**Weight tying.** The output layer reuses the *same* `token_embedding` table as the input embedding: logit `i` is the dot product of the final vector with the embedding of token `i`. Intuition: "the model emits a vector, and the token whose embedding points most the same way wins". It saves `V*C` parameters (131k here, a large share of a tiny model) and forces input and output meanings to agree.

The `V = 1024` logits per position are raw scores. A softmax (same trick as in attention, in `forward()`) turns them into probabilities `p_i`, which sum to 1.

**Cross-entropy loss.** The targets `tgt` are the *next* token at each position (the input shifted by one). The loss at one position is `-ln(p[target])`: how surprised the model was by the truth. Probability 1 gives loss 0; probability near 0 gives a huge loss. The returned loss is the mean over all counted positions.

### Try it (section 1)

```bash
# what a never-trained model does (random weights): it is just a clean-room forward pass
./bin/stacked_gpt --selftest | grep -E "identity|kv-cache"
# watch the loss (log line: "loss (conf %, acc %)") in a short real run
```

(HOWTO.md lists complete training commands; every log line prints the loss this section computes.)

**Common misunderstandings:** "Attention looks at the whole text at once" - no, each position looks only backward, and in this repo only at a *selected subset* of earlier positions (section 4). "Position is added to the embedding" - not here; it lives in the q/k rotation. "The MLP sees other tokens" - it never does; all mixing between tokens happens in attention.

---

## 2. Loss, ln, and the percentages

* **loss = mean over positions of `-ln(p[target])`.** `ln` is the natural logarithm; the unit is "nats". Why a log? Probabilities of a whole sentence *multiply* (p1 x p2 x p3...). Logs turn products into sums, and averaging a sum gives a per-token number comparable across texts.
* **conf = 100 * exp(-loss)** is the log line's "conf %": undoing the log, it is the geometric-mean probability the model gave to the right token. Loss 0.693 means conf 50%; loss 0.05 means conf 95%.
* **Random-guess baseline = ln(V).** A model with no knowledge gives every token `1/V`, so loss = `-ln(1/V) = ln V`. For `V = 1024`, `ln 1024 = 6.93`. A fresh model should start near 6.9; if the first step prints something far from `ln V`, the init is wrong. (conf at baseline = 100/1024 = 0.1%.)
* **acc %** is simpler: how often the single highest-probability token was the target.
* **Masked targets (-1).** With `--answer-only`, positions that are part of the parent's `User:` line are given target `-1`. In `forward()` those rows are skipped (`if (tgt[n] < 0) continue;`) and the mean is taken over only the `nv` counted positions. In `backward()` their gradient rows are set to zero. The model still *reads* the parent's words as context, it just is not graded on predicting them, so capacity is not spent learning to imitate the parent.

A worked example: for the softmax above, if the correct token had weight 0.665 the loss for that position would be `-ln 0.665 = 0.408`, conf = 66.5%.

**Common misunderstandings:** "Loss 0.05 means the model understands." Not necessarily: a templated corpus is easy to memorise (CLAUDE.md warns about this). Test on unseen phrasings. "conf is a calibrated certainty" - it is only a re-expression of the loss.

---

## 3. Backpropagation by hand

> **In plain words.** The model was wrong by some amount. Working backwards, each step passes along "how much did my input contribute to that error?", until every weight has its own share.

### 3.1 The chain rule in one paragraph

Training needs `dLoss/dw` for every weight `w`: "if I nudge this weight up a tiny bit, how much does the loss go up?". The loss is a long chain of simple steps `loss = f1(f2(f3(...w...)))`. The **chain rule** says the sensitivity of the whole chain is the product of the sensitivities of each link. **Backpropagation** is just doing this from the end towards the start so each link's result is reused: every kernel receives `dout` (the loss sensitivity of its *output*) and produces (a) `dinp`, the sensitivity of its input, passed backwards, and (b) the gradient of its own weights. `backward()` in `forward_backward.c` walks the forward steps in exactly reverse order.

**With numbers.** `a = w * x` and `loss = (a - y)^2`, with `w = 1`, `x = 2`, `y = 6`:

```
forward:   a = 2,  loss = 16
backward:  dLoss/da = 2*(a - y) = -8
           dLoss/dw = dLoss/da * x = -16
```

The code does the same, one kernel at a time, with lists and tables in place of single numbers.

### 3.2 Start of the chain: softmax + cross-entropy

Together, these have a delightfully simple gradient with respect to the logits:

```
dL/dz_i = p_i - [i == target]
```

Probabilities, minus 1 at the right answer. If the model gave the target 0.9, the push is `-0.1` on that logit; wrong tokens get pushed down in proportion to their probability. The code (`backward()`) overwrites `a->probs` in place with this, divided by the number of counted positions (because the loss is a mean) and multiplied by `gscale` (3.6).

**With numbers.** If the probabilities are `[0.665, 0.245, 0.090]` and the first token is correct, the slopes on the three scores are `[-0.335, 0.245, 0.090]`. Gradient descent moves against the slope: raise the first score, lower the other two. The slopes add to zero.

### 3.3 Each kernel's backward (`kernels_backward.c`)

**Matmul** (`out = inp . W^T + b`) gives two matmuls:

```
dinp = dout . W            (what the previous kernel needs)
dW   = dout^T . inp        (what the optimiser needs; sum over all rows)
dB   = sum over rows of dout
```

Intuition: `dW[j][i]` accumulates "how much output `j` was blamed" times "how big input `i` was". Weights attached to big, active inputs that caused big errors get big gradients. In the code, `dinp` is parallelised over rows `n` and `dW` over output units `j`, in each case choosing the split so that no two threads write the same memory. `dinp`, `dW`, `dB` may be `NULL` to skip them (frozen weights).

**LayerNorm.** The mean and variance themselves depend on every `x_i`, so each input affects the output through three routes. Working through it gives

```
dx_i = rstd * ( dn_i - mean(dn) - xhat_i * mean(dn * xhat) )     where dn = w * dout
dw_i = sum over rows of dout_i * xhat_i,     db_i = sum over rows of dout_i
```

In the code: `a` = mean(dn), `b` = mean(dn*xhat), then `di[i] += (dn - a - nm*b) * s`. The two subtracted means remove the gradient components along the two directions LayerNorm ignores (adding a constant to the row, scaling the row), which is why they must be there. `xhat` is *recomputed* from saved `inp`, `mean`, `rstd` instead of stored.

**Attention** (per query `t`, head `h`; `a_j` the saved softmax weights):

```
y = sum_j a_j v_j
dv_j += a_j * dy                              each value gets its weight times the incoming gradient
da_j  = dy . v_j                              how much would the output change if weight j grew
ds_j  = a_j * ( da_j - sum_k a_k da_k )       softmax backward
dq   += scale * ds_j * k_j,   dk_j += scale * ds_j * q
```

Softmax backward looks odd because every weight depends on every score (they must sum to 1); the `sum_k a_k da_k` term (`dot` in the code) is that coupling. The result is the gradient with respect to the *rotated* q/k, so `backward()` then calls `rope_rows(..., -1)`: the rotation is orthogonal, so its backward is the rotation by the opposite angle. Only keys in the sparse list received any weight, so only they get gradient.
A subtle point in the code: attention backward is parallel over `(b, h)` only, never over `t`, because many different queries write into the same `dk[j]`/`dv[j]`; splitting over `t` would be a data race.

**GELU / activation:** `dinp += f'(pre_activation) * dout`, element by element. That is why `mlp_hidden` (the pre-activation) is saved as well as `mlp_activated` (post). `act_d` in `activations.c` implements the product-rule derivative of the tanh-GELU formula.

**Embedding:** the forward pass copied row `tok` of `token_embedding`. The backward pass is the reverse: add each position's gradient into the row of the token that produced it (`encoder_backward`: `e[i] += d[i]`). If the token "the" appears 40 times in the batch, its row collects 40 contributions. It is deliberately serial (no `omp`): equal tokens write the same row.

### 3.4 Residual connections in backward

Because `x3 = x2 + fp`, the gradient at `x3` goes both straight to `x2` (the skip) *and* back through the MLP. The code keeps one buffer, `grad_residual`, holding "the gradient on the residual stream right now". Each branch computes its own gradient and its `layernorm_backward` call does `+=` onto `grad_residual`: the skip contribution is already sitting there, the branch adds to it. "Gradient splits at a fork and sums at the join, in reverse."

The two matmul calls on the tied `token_embedding` matter too: it gets gradient once from the output head (the first matmul in `backward`) and once from the embedding (the very last line). Both accumulate into `G->token_embedding`.

### 3.5 Why backward ACCUMULATES (`+=`), and why you must zero grads

Almost every kernel adds into its gradient buffer instead of overwriting it. Reasons:

* A tensor can be used twice (the stream, tied `token_embedding`), so contributions *must* sum.
* The same weight gets contributions from every one of the `B*T` positions.
* **Gradient accumulation** (`--accum N`): to simulate a bigger batch than memory allows, run `N` forward/backward micro-batches *without* clearing between them, then take one optimiser step. Each micro-batch is scaled by `gscale = 1/accum`, so the sum equals the gradient of the average loss over the big batch. Effective batch = `batch x accum`; memory is for only one micro-batch.

The flip side: the caller (the training loop) **must zero `M->grads` once per optimiser step**. If you forget, yesterday's gradient is silently added to today's and the model is pushed in a stale direction. (The selftest does this explicitly: `memset(M.grads, 0, ...)` before every `backward`.) Per-layer scratch gradients inside `backward` (`grad_mlp_activated`, `grad_attn_norm`, ...) are cleared with `memset` for each layer because they are overwritten-by-accumulation too.

### 3.6 Why activations are stored (`acts_memory.c`)

Backward needs the forward-pass intermediates: matmul-backward needs its input; layernorm-backward needs `inp`, `mean`, `rstd`; attention-backward needs `qkv` and the softmax weights `att`; the activation backward needs the pre-activation `mlp_hidden`. There are two options:

* **Store them** (what this code does): fast, but memory grows with depth and batch.
* **Recompute** them during backward (a.k.a. checkpointing): less memory, roughly 30% more compute. Not implemented here.

`acts_alloc` allocates, per layer, the 15 buffers listed in `LayerActs`, plus the big `logits` and `probs` (`B*T*V` = 2048 x 1024 doubles = 16 MB each, the largest buffers because `V` is big). The gradient scratch (`grad_residual`, `grad_final_norm`, `grad_mlp_activated`, ...) exists only when `training` is set and is **shared by all layers**: backward visits one layer at a time, so one set of scratch is enough.

**Frozen layers and the shared scratch.** In progressive stacking, layers below `first_trained_layer` are frozen: they still run forward, but backward never goes there, so their saved activations would never be read. All of them point (`a->la[l] = &a->scratch`) at **one** `LayerActs` that each frozen layer overwrites in turn. Memory then scales with the number of *trainable* layers, not total depth. It is safe because (see the comment in `forward()`) a layer's input is last used by `residual_forward` before the layer writes its own `block_out`, so the aliasing never clobbers live data. Backward for layer `first_trained_layer` reads its input from `la[l-1]->block_out`, which is the scratch buffer holding the last frozen layer's output, still intact, since nothing ran after it. The selftest "freeze check" proves the gradients of the trainable layers are identical with and without freezing.

### Try it (section 3)

```bash
./bin/stacked_gpt_selftest --selftest     # double-precision build, prints gradient check errors ~1e-9
./bin/stacked_gpt --selftest | grep "freeze check"
# accumulation: same effective batch of 16, half the memory
#   (see HOWTO.md for the full training command)  ... --batch 8 --accum 2
```

**Common misunderstandings:** "Backprop updates the weights" - it only computes gradients; the optimiser (a different file) updates. "`+=` is a bug-prone style" - it is required here, and the zeroing duty falls on the caller. "Frozen layers are skipped" - they run forward every step, they only skip backward.

---

## 4. Sparse attention: window + sink + stride (`sparse_attention.c`)

> **In plain words.** Looking back at every earlier word gets expensive. So each word looks at the recent ones, the first couple, and every eighth one further back.

**The problem.** Dense causal attention gives query `t` a score for every earlier position: `O(T^2)` work and an attention matrix of `T x T` per head per batch row. With `T = 256` that is fine; at 4096 it is painful.

**The pattern.** Query `t` may see key `j <= t` if *any* of these holds:

| Rule | Keys | Purpose |
|---|---|---|
| window | the last `win` positions | local context (like n-grams); needed for grammar |
| sink | the first `sink` positions | an always-there "dump" for softmax mass ("attention sinks") |
| stride | positions `t - k*stride` | sparse long-range links; information can hop far back in a few layers |

Defaults are `--window 32 --stride 8 --sink 2`. `--dense` (or `--window 0`) turns it off. For `T = 256`, query 255 attends to 62 keys (32 window + 2 sinks + 28 strided) instead of 256.

![Which positions are visible](docs/images/manual/sparse_attention.svg)

**How it is computed.** `sparse_keys(t, win, stride, sink, idx)` fills `idx[]` with the allowed key positions in increasing order and returns the count. It costs O(keys), not O(t): sinks first, then the strided positions found by arithmetic (not by scanning), then the window. The pattern depends only on `(t, win, stride, sink)`, never on the data, so forward, backward and the KV-cache decoder all regenerate the identical list. That is what lets them stay consistent.

**The `km` buffer idea.** `sparse_km()` returns the *worst-case number of keys* any query can have: `win + sink + T/stride + 1` (capped at `T`; dense gives `T`). The attention buffer is `att[B][NH][T][km]` instead of `[T][T]`, and query `t` uses the first `n <= km` slots of its row. For the child run: `km = 32 + 2 + 32 + 1 = 67`, so attention memory per layer is 67/256 = 26% of dense. A "slot" `ci` means "the `ci`-th allowed key", not "position `ci`"; that is why the kernels always go through `idx[ci]`. `sparse_of()` in `forward_backward.c` aborts if the buffers were allocated for a different pattern (stops silent buffer overruns).

The `Sparse` struct in `sgpt.h` (`win, stride, sink, km`) is passed by value into the attention kernels.

**Honest caveat:** at `T = 256` this is mostly a learning exercise, and the speed measured in CLAUDE.md is with it on. The selftest check 8 shows that `win = T` equals dense exactly, so the pattern is a restriction, never a different algorithm.

### Try it

```bash
./bin/stacked_gpt --selftest | grep -E "sparse pattern|window=T"
# train with the sparse pattern spelled out (default) or dense:
#   ... --window 32 --stride 8 --sink 2     vs     ... --dense
```

**Common misunderstandings:** "Sparse means the model can't see far back." Through stacking layers, information hops: layer 1 collects from the window, layer 2 reads positions that already hold that gathered information, etc. "The mask is learned" - it is fixed by formula.

---

## 5. Generation: from a text continuer to a chatbot (`kv_generate.c`)

> **In plain words.** To write, the model guesses one token, adds it to the text, and guesses again. "Chatting" means writing `User: your question` followed by `Assistant:` and letting it carry on.

### 5.1 The loop

A GPT only knows `p(next token | all earlier tokens)`. To write text:

1. run the model on the tokens so far, take the logits at the last position;
2. turn them into probabilities, **sample** one token;
3. append it and go to 1.

### 5.2 Sampling with temperature (in `generate_ex`)

```
p_i = exp((z_i - max z) / temp)  /  sum_j exp((z_j - max z) / temp)
```

Dividing the logits by `temp` before the softmax changes how peaked the distribution is. Take logits `[2, 1, 0]`:

| temp | probabilities |
|---|---|
| 1.0 | 0.665, 0.245, 0.090 |
| 0.5 | (scores 4, 2, 0) 0.867, 0.117, 0.016 |
| 2.0 | (scores 1, 0.5, 0) 0.506, 0.307, 0.186 |

![Temperature changes the odds](docs/images/manual/temperature.svg)

Low temperature sharpens (safe, repetitive), high flattens (creative, error-prone). In the limit `temp -> 0` it becomes "always pick the max" but `temp = 0` itself divides by zero and is **not** special-cased; use e.g. 0.1. The pick is made by **inverse-CDF sampling**: draw `u` uniformly in `[0, sum)` and walk the running total until it passes `u`. Only ids `< 256 + number_of_merges` (those with a real string) are eligible.

### 5.3 Why a KV cache is correct, and fast

> **In plain words.** Earlier words' keys and values never change, so work them out once and keep them, like notes you do not rewrite.

Because attention is causal, the key and value that a layer computes for position `i` depend only on tokens `0..i`. Once computed they never change. So we **cache** them (`kc->k`, `kc->v`, layout `[layer][T][C]`), and each new token needs only:

* its own embedding, per layer its own q, k, v (a matrix-*vector* product, `matvec`),
* a RoPE rotation at its own position,
* appending k and v to the cache,
* dot-products of its q with the cached keys the sparse pattern allows,
* the rest of the block, and at the end one `C x V` logits product.

Queries are not cached: a query is used only by its own position. Notice the cached keys were already rotated by *their* position; thanks to RoPE's relative-distance property (check 5 in the selftest), they stay valid for every future query.

**Cost.** Without a cache, producing token `t` re-runs all `t` positions, and attention inside costs `O(t^2)`: `O(T^3)` for a whole reply. With a cache, one step costs `O(1)` position-worth of weight multiplications plus attention over at most `km` cached keys, so a whole reply costs about `O(T)`. (`matvec` is memory-bound: every weight is read once per token, which is why generation of one token costs about as much as reading the whole model once.)

`kv_step` has a `want_logits` switch: for prompt tokens we only need to *fill the cache*, so the final layernorm and the `V`-wide matvec (the most expensive single product) are skipped for all but the last prompt token.

### 5.4 When the context is full: rebase

The model was only ever trained on positions `0 .. T-1`; going beyond would use untrained angles. When the cache is full, `kv_push` keeps the newest `T/2` tokens and **re-encodes them from position 0**. It cannot simply shift the cache: stored keys were rotated for their *old* positions, so shifting would give them wrong positions. Re-encoding costs `T/2` steps but only happens every `T/2` tokens. Selftest check 7 verifies the cache after a rebase equals a fresh full forward of the surviving tokens.

### 5.5 Stop strings and held-back text

A chat reply should end when the model starts writing the next `User:` turn. `generate_ex` takes a list of **stop strings** and watches the output. Complication: a stop string can arrive split over several tokens (`"\nUs"` now, `"er:"` next). So any trailing text that could still *become* a stop string is **held back** (kept in `pend`, not shown) until it is clear. When the full stop string appears, generation ends and the stop string is neither printed nor returned. Output also passes a small UTF-8 state machine (`u8_put`) because a token can end mid-character; anything invalid shows as `?`.

### 5.6 `talk_turn`: a chatbot is a text continuer with a layout

A base language model only continues text. The model was trained on dialogue files shaped like

```
User: What do cows eat?
Assistant: Cows eat grass and hay.

User: ...
```

so `talk_turn` simply *builds the beginning of that layout* and lets the model finish it:

1. Append `User: <your line>\nAssistant:` to the history string.
2. Generate with stops `"\nUser:"` and `"\n\n"` (the model's next turn begins, or the conversation ends).
3. Trim the reply and append it plus `\n` to the history, so the next turn sees the earlier ones.

There is no separate "chat mode" in the network, no special code in the model. The "chatbot" is entirely the training data layout plus this wrapper.

**History trimming.** The model only sees the last `T` tokens, so the history is capped at about `2*T` bytes (the comment says ~2.2 bytes per token). While it is over the limit, the oldest whole turn is cut at the next `"\nUser:"` boundary (`strstr(..., "\nUser:")`), so you never lose half a turn.

**The optional Facts line.** If facts are switched on (`--facts` with `--talk`), `talk_turn` calls `facts_select()` (`facts.c`) with the current question and the previous user line. It returns a single text line like

```
Facts: name=Casey; age=six; teacher=Mr. Davis
```

which is placed at the **top of the prompt** (`strcpy(prompt, fh); strcat(prompt, hist)`), *before* the history. Key design points, all visible in the code:

* The facts line is **not stored in the history**. It is looked up afresh each turn, so editing a fact applies immediately (no retraining).
* It uses context: the history limit is reduced by `strlen(fh)`.
* The model must have been trained to *copy answers from a Facts line* (and say "I don't know" if it is absent): the corpus from `tools/gen_fact_dialog.py` does this. The facts live in SQLite; the model learns the *skill* of reading them, rather than the facts.
* The line is shown to you as `[facts: ...]` for transparency.

### Try it

```bash
./bin/stacked_gpt --load ~/Desktop/child_model.bin --talk --temp 0.5 --len 120
./bin/stacked_gpt --fact name=Casey --fact teacher="Mr. Davis"      # store facts (HOWTO.md)
./bin/stacked_gpt --facts-show "Who is your teacher?"               # preview which facts would be pulled in
./bin/stacked_gpt --load ~/Desktop/child_model.bin --talk --facts   # conversation with the Facts line
./bin/stacked_gpt --load ~/Desktop/child_model.bin --complete       # raw continuation, no chat layout
```

Try the same question at `--temp 0.2` and `--temp 1.2` and compare.

**Common misunderstandings:** "The model remembers the conversation." It only re-reads the text in the prompt each time; drop old turns and it forgets them. "Temperature changes what the model knows" - it only changes how we pick from what it believes. "The KV cache is an approximation" - no, it is exact (check 6); it is just memoisation.

---

## Looking inside the model and choosing tokens (`src/explain.c`, `src/kv_generate.c`)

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

## Seeing it happen (`tools/learn_report.py`)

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

## 6. Why trust it: `selftest.c`

> **In plain words.** Check the clever calculation against the slow obvious one: nudge a weight, see how the loss really changes, and compare with what backpropagation claimed.

There is no autograd library here: every gradient was derived and typed by hand, and a single sign error would still "train" (loss might even fall) but badly. The self test proves correctness by comparing each fast hand-written thing to an independent, slower, simpler computation. It needs no training data: tiny models (width 16, context 8) with random weights. Every model check runs in 4 variants: GELU or mixed activations, dense or sparse attention.

**1. Finite-difference gradient check (the core idea).** The definition of a derivative gives an independent estimate that needs only `forward()`:

```
dL/dw  ~=  ( L(w + h) - L(w - h) ) / (2h)         (central difference)
```

Nudge one weight up, measure the loss; nudge it down, measure again; the slope is the gradient. The test does this for 90 random parameters (extra focus on the MLP and `qkv` weights, since the `qkv` gradient passes through attention *and* RoPE) and compares to `backward()`. Why `h = 1e-6` in the double build? Error from the approximation shrinks like `h^2`, but floating-point rounding error grows like `eps/h`; there is a sweet spot. In `float` only about 2-3 digits agree at `h = 1e-2`, so tolerances are loose; in `double` they agree to about 1e-9. That is why the double-precision binary `bin/stacked_gpt_selftest` exists. The error measure is relative, `|num - ana| / (|num| + |ana|)`, with an escape for gradients that are essentially zero. Random weights are used because the identity init would make most gradients zero and hide bugs. Some targets are `-1`, so the masked-loss path is checked too. The activation derivatives (`act_d`) are checked the same way, separately, at the top of `selftest()`.

**2. Freeze check.** With layers 0-1 and embeddings frozen, backward skips them; the gradients of layers 2-3 must be identical to the full backward pass. Proves the early stop and the shared scratch memory are harmless.

**3. Ablation check.** Silencing one hidden unit must change the loss; un-silencing must restore *exactly* the original (the hook leaves no residue).

**4. Identity growth.** A network whose first 2 layers are random and last 2 are zero-initialised must give the *same loss* with 2 or 4 layers. This is the property progressive stacking depends on: adding layers cannot damage the model.

**5. RoPE relative position.** Rotate a random q at position 3 and k at 1, and another pair at 7 and 5 (both distance 2). Their dot products must match. This is the algebraic fact that justifies both "no absolute position embedding" and "cached keys never need re-rotating".

**6. KV cache equals full forward.** Push tokens one at a time; at every position the logits must match a single full-sequence `forward()`. Proves the cache is exact.

**7. Rebase.** Push 11 tokens through a context of 8; the logits after the drop-half must equal a fresh forward over the surviving tokens.

**8. Window = T equals dense.** A window covering the whole context must give the same loss as `--dense`.

Plus: the **sparse pattern** is compared with a brute-force definition (`sk_allowed`) written separately from `sparse_keys()`, over 10 settings x every length 1..130 x every position; the **tokenizer** round trip (encode then decode reproduces any bytes); a **model file** round trip; layer-wise learning rates, the answer mask, Muon orthogonalisation, CHILDES conversion and the LoRA check (those belong to other chapters).

What a pass does *not* prove: that the model is *good* (that is data and training), only that the math computes what it claims. Run it after every code change: it must print `SELFTEST PASSED`.

### Try it

```bash
./bin/stacked_gpt_selftest --selftest    # precise (double) numbers: gradient errors ~1e-9
./bin/stacked_gpt --selftest             # same checks, looser tolerances
```

Experiment (do it on a copy!): flip a sign in `act_d` or drop the `- nm * b` term in `layernorm_backward`, rebuild in a separate directory (e.g. `/tmp/build_chk`, per CLAUDE.md), and watch the gradient check light up.

**Common misunderstandings:** "A test that passes means the model works." It means two independent computations of the same quantity agree. "Finite differences could replace backprop" - they cost two forward passes *per weight* (hundreds of thousands of passes for this model); backprop gets all the gradients for about the price of two passes.

---

## Quick reference: where things live

| Idea | File : function |
|---|---|
| embedding, RoPE, layernorm, matmul, attention, activation, residual | `kernels_forward.c` |
| their gradients | `kernels_backward.c` |
| whole network forward + loss; whole backward | `forward_backward.c` : `forward`, `backward` |
| which keys a query sees; `km` bound | `sparse_attention.c` : `sparse_keys`, `sparse_km` |
| activation memory, frozen-layer scratch | `acts_memory.c` : `acts_alloc` |
| KV cache, sampling, stop strings, chat wrapper | `kv_generate.c` : `kv_step`, `kv_push`, `generate_ex`, `talk_turn` |
| proofs | `selftest.c` : `selftest`, `selftest_one` |
| struct definitions (`Acts`, `LayerActs`, `Sparse`) | `sgpt.h` |

---

# Part C: Learning, growing, remembering

This part explains what happens while the model *learns*: the training loop, the optimizers that
turn gradients into weight changes, the learning-rate schedule, how we tell learning from
memorizing, how the network grows (stacking), how we try not to forget (replay, freezing, LoRA,
`/teach`), how facts can live in a database instead of in the weights, and how the training
data itself is designed. The last section looks at the ablation analysis tool.

Files covered: `src/optimizer.c`, `src/train.c`, `src/stacking.c`, `src/lora.c`, `src/facts.c`,
`src/analyze.c`, the generators in `tools/`, and the two checking scripts
`tools/retention_test.py` and `tools/check_fact_match.py`. `src/main.c` and `src/tui.c` are only
skimmed, to show how a run is started.

A note on honesty. Throughout, I separate three kinds of statement:

- **Measured**: a number that appears in a log or in CLAUDE.md as a result of a real run.
- **Read from the code**: what the C source does (I checked each claim against the source, not
  just the comments).
- **Assumed / not yet measured**: an expectation from the literature that has not been tested on
  this model. These are labelled clearly.

Words you will meet, defined once here:

- **Parameter / weight**: one learnable number. The child model has 1.32 million of them.
- **Token**: a chunk of text (a word piece) that the model reads as a single symbol. Here
  the vocabulary has 1024 tokens (256 bytes + 768 learned merges).
- **Loss**: a single number saying how wrong the model was. Lower is better.
- **Gradient**: for every parameter, "if I nudge you up a little, how much does the loss
  change?" A vector with one entry per parameter.
- **Step**: one update of all weights from one batch of text.
- **Epoch / pass**: one full read over the training text.

---

## 1. What training is

### 1.1 What it does

Training adjusts the parameters so the model gets better at one single task: **given the
tokens so far, give high probability to the token that actually comes next in the text.** Everything
the model "knows" (farm facts, arithmetic, how to say "I do not know") is a side effect of
getting very good at that one game on the training text.

### 1.2 How: the loop in `train_steps()`

> **In plain words.** Clear the old slopes, read some random snippets, guess, measure, work out the slopes, adjust. Then do it again.

`train_steps()` in `src/train.c` runs one *stage* of training. Each step does this (read from the
code, lines ~123-165):

```
repeat for each step:
    1. clear the gradient array            memset(M->grads, 0, ...)
    2. repeat `accum` times (default 1):
         a. get_batch(x, y, B, T)          pick B random windows of T tokens from the text
                                           x = inputs, y = the same text shifted by one token (targets)
         b. loss = forward(...)            run the network, compute the loss
         c. backward(...)                  compute the gradient of the loss for every weight
    3. adamw_step(...)                     clip the gradient, then change the weights
```

In plain words: take 8 random snippets of 256 tokens each, ask the model to predict the next
token at every position, measure how surprised it was, work out which direction to nudge each
weight to be less surprised, nudge, repeat. The "random windows" part matters: `get_batch` in
`src/data.c` picks a random start position inside the training region each time, so a "step" is
not a sequential walk through the file.

**Loss in numbers.** The loss is the average of `-ln(p)`, where `p` is the probability the model
gave to the *correct* next token. If the model puts probability 0.5 on the right token the
contribution is `-ln 0.5 = 0.69`; at probability 0.95 it is 0.05; at 0.001 it is 6.9. The unit
is called a *nat*. The log line also prints `conf = 100 * exp(-loss)`, which just turns the
loss back into a "typical probability given to the right answer" (a geometric mean, so it is
dominated by the worst predictions).

A model that knows nothing spreads its probability evenly over the vocabulary, so `p = 1/1024`
and the loss is `ln(1024) = 6.93`. That is exactly where the real run started (see below).

### 1.3 Real numbers from the child run (`logs/child_run2.log`)

Setup (printed at the top of the log): 6 layers, width 128, vocabulary 1024, 1.32M parameters,
a 6,320,562-byte corpus which became 1,984,305 tokens, answer-only loss (so 53.8% of tokens
are trained on, 60,337 replies), the last 19,843 tokens (1%) held out for validation, a timed
2-hour run, batch 8, sequence length 256.

| step | elapsed | train loss | val loss |
|---|---|---|---|
| 1 | 0:00 | 6.9373 | 6.8102 |
| 51 | 0:47 | 3.20 | 3.45 |
| 201 | 3:08 | 0.78 | 0.64 |
| 1001 | 19:16 | 0.114 | 0.113 |
| 3001 | 1:01:04 | 0.081 | 0.067 |
| 5001 | 1:42:38 | 0.057 | 0.054 |
| end (5923) | 2:00:01 | (noisy) | **0.0492** (conf about 95%) |

All of this is **measured** (copied from the log). Derived numbers I computed from it:

- Speed: 5923 steps in 7201 s is about **1.2 s per step** in this run. (CLAUDE.md quotes ~0.93
  s/step for 6 layers on an idle machine; this run was slower, probably because other things
  were using the CPU. I did not investigate which.)
- Each step sees 8 x 256 = 2048 tokens, so 5923 steps is 12.1M tokens, which is the "about 6.17
  passes over the training text" the program printed (12.1M / 1.96M).
- Loss falls from the "know nothing" value 6.93 to about 0.05 in two hours. Most of the drop
  happens in the first few hundred steps (the model first learns the format and common words),
  and the long tail is slow refinement.

### 1.4 Why low loss does not prove understanding

The corpus is **templated**: generators (section 8) pick sentences from a fixed list of
templates and fill in blanks. Many questions and answers literally repeat across the 60,337
replies. The model can reach a loss of 0.05 by memorizing templates. The validation text comes
from the *same* generators, so it contains the same templates; val loss being low only says "it
generalizes to more samples of the same templates." Whether it understands a new phrasing is a
separate question, tested in section 4: it did not.

### 1.5 Command line vs TUI

Both drive the same `train_steps()`:

- Command line: `main.c` parses flags (`--stages 6 --steps 1 --hours 2 --lr 3e-3 --load ...`)
  and calls `run_stages()`, which loops over the stages and calls `train_steps()` for each.
- TUI (`./bin/stacked_gpt --tui`): `/train FILE` calls the same function with settings you
  changed using `/set steps|lr|batch|startfrac|layerdecay|checkpoint|val|answeronly ...`.

One real difference: Ctrl-C is handled only in the TUI (`g_stop`). Stopping a command-line run
by killing it does **not** save a final checkpoint (this is why `--checkpoint N` and `--hours`
matter: a timed run always writes one when time is up).

### Try it

```bash
cd /home/sudocpp/Desktop/SML
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
grep CMAKE_BUILD_TYPE build/CMakeCache.txt          # must say Release (Debug is ~7x slower)
./bin/stacked_gpt_selftest --selftest               # must print SELFTEST PASSED
# a tiny throwaway run (a minute or two) on the age-5 data; watch the loss fall from ~6.9:
./bin/stacked_gpt --data data/child_train_age5.txt --answer-only --embd 64 --heads 4 --seq 128 \
    --vocab 512 --stages 2 --steps 300
```

**Common misunderstandings.** "Loss 0.05 means it is 95% right." No: conf 95% is the average
probability on *trained-on tokens of seen templates*. "One step = one pass through the data." No:
a step is one random batch (here 2048 tokens); a pass is about 930 steps.

---

## 2. Optimizers: turning gradients into weight changes

### 2.1 SGD intuition

The gradient points uphill (the direction that *raises* the loss), so we step the opposite way:

```
w  <-  w - lr * g
```

`lr` (learning rate) is how big a step we take. Too small: learning is slow. Too large: we
overshoot and the loss gets worse or explodes. Plain SGD has two weaknesses for networks like
this one:

1. **Noise.** Each batch gives a slightly different gradient. We would like to average.
2. **Scale.** Different weights have gradients of very different sizes (a weight in the
   output layer may see gradients 100x larger than one deep in the stack). One `lr` cannot suit
   all of them.

### 2.2 AdamW as implemented (`adamw_step` in `src/optimizer.c`)

> **In plain words.** Plain downhill stepping is jittery. AdamW remembers the recent direction (momentum) and the recent size of each weight's slopes, so each weight gets a sensibly sized step.

Adam fixes both problems by keeping two running averages **per weight**:

```
m = b1 * m + (1 - b1) * g           running mean of the gradient       ("momentum")
v = b2 * v + (1 - b2) * g * g       running mean of the squared gradient ("typical size")
mhat = m / (1 - b1^t)               bias correction
vhat = v / (1 - b2^t)
w   -= lr * ( mhat / (sqrt(vhat) + eps)  +  wd * w )
```

with `b1 = 0.9`, `b2 = 0.95`, `eps = 1e-8` (hard-coded in `adamw_step`). `t` is the step number
starting at 1.

**With numbers (first step).** Let the slope be `g = 4`:

```
m = 0.1*4 = 0.4          mhat = 0.4 / (1 - 0.9)  = 4
v = 0.05*16 = 0.8        vhat = 0.8 / (1 - 0.95) = 16
step = lr * 4 / sqrt(16) = lr
```

With `g = 0.004` the step is also almost exactly `lr`. On the first step the size of the slope cancels out and only its sign matters.

Intuition:

- **Momentum (`m`).** Averaging the last ~10 gradients (horizon `1/(1-0.9)`) cancels the
  random noise from batch to batch and keeps the consistent direction. Like a ball rolling
  downhill: it does not jerk around on every bump.
- **Per-weight scaling (`1/sqrt(v)`).** Dividing by the recent typical gradient size means each
  weight moves about `lr` per step *regardless of how big its gradient is*. A weight with
  huge gradients is slowed; one with tiny gradients is sped up. This is why one learning rate
  (3e-3) works for the whole network. `b2 = 0.95` gives a short memory of about 20 steps
  (the usual literature value is 0.999; the code comment says this was chosen for small runs. I did not
  test that choice).
- **Bias correction.** `m` and `v` start at zero, so in the first steps they are biased toward
  zero (after one step, `m = 0.1 g` and `v = 0.05 g^2`, so both averages badly understate the truth and their ratio is off).
  Dividing by `1 - b1^t` removes that bias. After a few dozen steps the correction is ~1 and
  harmless.
- **eps** prevents division by zero when `v` is tiny.
- **Weight decay `wd`** ("W" in AdamW) shrinks weights slightly each step, a gentle pull
  toward zero. "Decoupled" means it is added *outside* the adaptive scaling, not mixed into the
  gradient. **In this program it is switched off**: `train_steps` always passes `wd = 0`
  (`adamw_step(M, r, nr, cur_lr, step+1, 0, 1.0)`). So the "W" in AdamW is currently dormant
  code.

The state `m` and `v` (one number each per parameter) live in the Model. `train_steps` zeroes
them at the start of every stage (`memset(M->m,0,...)`) because they describe the old weights'
behaviour, and a stage may change which weights train. A consequence: every `train_steps`
call starts with cold Adam state, even when you resume a run from a checkpoint (checkpoints do
not save Adam state; CLAUDE.md says this is harmless, and the warm-up below softens the restart).

### 2.3 Which weights train: `trainable_ranges`

The flat parameter array is carved into **Ranges** (start, length, learning-rate multiplier,
and rows/cols for matrices). `trainable_ranges(M, ft, active_layers, train_emb, r)` lists the slices
that train in this stage: layers `[ft, active_layers)`, the final layernorm, and the embedding matrix if
`train_emb`. Anything not in the list is skipped entirely by `adamw_step`: no gradient norm
contribution, no moment update, no weight change. That is how freezing works (section 5). Under
AdamW one whole layer is *one* range (its 12 tensors are contiguous in memory); under Muon it is
split into 9 ranges so the four big matrices can be treated as matrices.

### 2.4 Layer-wise learning rate (`--layer-decay F`)

Each range has `lr_multiplier = F^(active_layers - 1 - layer)`: the top layer gets the full lr, the layer below
gets `F` times it, and so on down; the embedding is treated as one more layer below layer 0.
With `F = 0.8` and 6 layers, layer 0 gets `0.8^5 = 0.33` of the top rate. The idea (from
fine-tuning practice) is that lower layers hold general, reusable features and should change
more slowly, while upper layers are more task-specific. Default `F = 1` is off. This is
**not measured** on this model.

### 2.5 Muon (`--optim muon`)

> **In plain words.** A table of slopes pushes hard in a few directions and weakly in others. Muon evens them out, so every direction gets a push of similar strength.

Adam treats each weight independently. But a weight *matrix* is a transformation that stretches
space along various directions. Gradients of matrices tend to be dominated by a few strong
directions (they are nearly "low-rank"), so Adam's update spends most of its movement in
directions that are already learning fast and neglects the weak ones.

Muon replaces the gradient matrix `G` with the nearest matrix whose **singular values are all
1**. If `G = U S V^T` (a rotation, a stretch along axes, another rotation), Muon uses `U V^T`:
"keep the directions, throw away the differing strengths". Every direction then moves by the
same amount.

An exact singular-value decomposition would be slow, so `muon_orthogonalize()` does 5
**Newton-Schulz iterations**, which use only matrix multiplies:

```
Y = X / ||X||_F                       # shrink so all singular values are <= 1
repeat 5 times:
    A = Y Y^T
    Y = a*Y + (b*A + c*A*A) * Y       # (a, b, c) = (3.4445, -4.7750, 2.0315)
```

These coefficients push every singular value toward 1; after 5 rounds they land roughly in
[0.7, 1.15], which is good enough (the code comment states this range; I did not re-derive it). The
matrix is transposed first if needed so the small side is used for `A`.

`muon_matrix()` then does: momentum `buf = 0.95 buf + g`, Nesterov-style `u = g + 0.95 buf`,
orthogonalize `u`, and `w -= lr * 0.2 * sqrt(max(rows,cols)) * u`. The `0.2 sqrt(max(rows,cols))`
factor rescales the orthogonal matrix (entries about `1/sqrt(max dim)`) so each entry moves about
as much as an Adam update would, which lets the same `lr` serve both optimizers.

Which parameters use Muon: only the four big matrices of each layer (qkv, attention output,
MLP up, MLP down). Embeddings, layernorm gains and biases stay on AdamW. Muon re-uses `M->m` as
its momentum buffer and does not use `M->v`. The optimizer choice is stored in the model file.

What was measured: CLAUDE.md notes that "under Muon [clipping] hardly matters". That makes
sense mathematically: orthogonalization throws away the *scale* of `G`, so rescaling the gradient
by a clip factor changes almost nothing (only the momentum mix is affected). I have not seen a
measured Muon-vs-Adam comparison in the repository logs I read, so "Muon is better here" is
**not established**.

### 2.6 Global-norm gradient clipping

> **In plain words.** If the whole list of slopes is too long, shrink it to length 1 and keep its direction. For example `[3, 4]` has length 5 and becomes `[0.6, 0.8]`.

Before the update, `adamw_step` computes the global norm
`||g|| = sqrt(sum over all trainable weights of g^2)`. If it exceeds `clip` (hard-coded 1.0),
every gradient is multiplied by `clip/||g||`. The direction is kept, only the length is capped.
The purpose is to protect against a "loss spike" batch whose enormous gradient would kick the
weights far away.

The program logs `gnorm 1.21 (max 1.9, clipped 70%)`: the current norm, the biggest since the
last print, and the share of steps that were clipped. **Measured finding** (CLAUDE.md, on a
tiny model): the gradient norm sits at 1.0 to 1.4, so clipping triggers on 70-100% of steps.
When it clips *every* step, it is just a constant rescale of the gradient, and Adam divides
gradients by their own typical size anyway, so the rescale is undone. It cannot distinguish a
real spike from a normal step. The two-hour child log predates this logging (it has no `gnorm`
column), so this was not observed in that run. Untested follow-ups: a `--clip` flag
(0 = off), adaptive clipping (clip at 2-3x the recent average), and a comparison run.

LoRA's `lora_step` uses the same clip and the same constants.

### Try it

```bash
# same tiny run, but with Muon, to compare the printed loss curves
./bin/stacked_gpt --data data/child_train_age5.txt --answer-only --embd 64 --heads 4 --seq 128 \
    --vocab 512 --stages 2 --steps 300 --optim muon
# layer-wise lr on a deeper stack
./bin/stacked_gpt --data data/child_train_age5.txt --answer-only --stages 4 --steps 300 --layer-decay 0.8
```

Watch the `gnorm ... clipped N%` column to see how often clipping is active.

**Common misunderstandings.** "Adam's lr is the step size of each weight in the loss
landscape." Roughly each weight moves up to ~lr per step, but the *direction* is the smoothed
gradient sign, so it is not a step down the true gradient. "Weight decay is on because it is
AdamW." Not in this program (wd = 0). "Clipping protects against spikes." Here it clips almost
everything, so it mostly does not.

---

## 3. The learning-rate schedule

> **In plain words.** Start with tiny steps, speed up to full size, then slowly shorten them so the model can settle.

### 3.1 What and why

The learning rate is not constant. In `train_steps`:

```c
double warm = (step + 1.0) / warmup;  if (warm > 1) warm = 1;
double frac = timed ? el / secs : (double)step / steps;
double pos  = sf + (1 - sf) * frac;
double cs   = 0.1 + 0.9 * 0.5 * (1 + cos(PI_ * pos));
double cur_lr = lr * warm * cs;
```

So `lr_t = lr * warm * cs` with:

- **Warm-up** `warm`: climbs linearly from near 0 to 1 over `warmup` steps (50; or `steps/4 + 1`
  if the run is shorter than 100 steps). Why: Adam's `v` estimate is poor in the first steps (it
  has seen only a few gradients), so a full-size step could be wildly wrong. Start gentle.
- **Cosine decay** `cs = 0.1 + 0.45 (1 + cos(pi * pos))`: at `pos = 0` this is `0.1 + 0.9 = 1.0`;
  at `pos = 0.5` it is `0.55`; at `pos = 1` it is `0.1`. It never reaches 0 (floor = 10% of lr).
  Why decay: early in training big steps make fast progress; late in training the model sits in a
  narrow valley and big steps bounce around it, so we shrink the steps to settle in. The cosine
  shape is smooth, with slow changes at both ends.

![Warm-up and cosine decay](docs/images/manual/lr_schedule.svg)

| Position in run | 0% | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|---:|
| Fraction of peak rate (after warm-up) | 1.00 | 0.87 | 0.55 | 0.23 | 0.10 |

In a timed run (`--hours H`) `frac` is elapsed time over total time instead of step over steps,
so the lr is lowest exactly when time runs out. Timed runs also ignore `--steps`. The log prints
`sched X%`, which is `100 * pos`.

### 3.2 Why restarts at the top are a problem

Every call to `train_steps` begins at `pos = 0`, i.e. the full lr. Suppose a run is stopped at
`sched 56.8%` (lr about 45% of the peak) and you resume it. Without help, it jumps back to the
full rate, which can knock a nearly converged model out of its valley, and loss visibly rises
before it re-settles. (Cause explained from the schedule's definition; the size of the effect
on this model was not recorded.)

### 3.3 `--start-frac`: resuming mid-curve

`start_frac = s` replaces `pos = frac` by `pos = s + (1 - s) * frac`: the run starts at position `s`
on the cosine and travels to 1.0 by the end. So `--start-frac 0.493` starts at
`cs = 0.1 + 0.45 (1 + cos(pi * 0.493)) = 0.56`, about 56% of the peak lr, and decays to the
floor. The value is capped at 0.99. Where to get `s`: every checkpoint message prints it
(`schedule at 49.3%: resume with --load and --start-frac 0.493`), or use `sched X%` from the
log, `s = X / 100`. Keep `--lr` the same as in the original run, otherwise the position on the
curve means something different. The warm-up still applies, which makes the restart gentle even
though the Adam state is cold.

A second use: when continuing to a *new topic* with fresh data, a moderate `--start-frac` (or a
lower `--lr`) is a gentle way to learn without hammering old weights (a rule of thumb, not
measured here).

### Try it

```bash
# watch "sched X%" and lr fall together
./bin/stacked_gpt --data data/child_train_age5.txt --answer-only --stages 2 --steps 200 --save /tmp/m.bin
# resume from the 50% point with the same lr:
./bin/stacked_gpt --load /tmp/m.bin --data data/child_train_age5.txt --answer-only --stages 2 --steps 200 --start-frac 0.5
```

The second run's first log line says "learning-rate schedule starts at 50.0% of the cosine decay".

**Common misunderstandings.** "The schedule continues automatically after `--load`." It does not:
the schedule state is not saved (an automatic resume file is on the open-items list in CLAUDE.md).
"`--start-frac 0.5` means start at half the lr." It starts at 55% of the lr, because cosine is not linear.

---

## 4. Validation, overfitting and generalization

> **In plain words.** A student can memorize the practice answers and still fail the test. So some text is hidden during training and used only for checking.

### 4.1 What and how

**Overfitting** = learning the training examples themselves instead of the pattern behind them. To
detect it we keep some text the model never trains on:

- `data_split()` in `src/data.c` holds out the last `val_frac` (default 1%) of the tokens as
  the **validation set** (`val_token_count`). `get_batch` draws training windows only from before that tail
  (`o = rnd32() % (token_count - val_token_count - T - 1)`).
- Every 50 steps `val_loss()` runs `val_batches` (default 4) fixed windows from the tail
  through `forward()` only (no backward, no update) and prints the mean loss as `val`.
- Training loss falling while val loss rises means memorizing. Val loss is the number to trust.

In the child run, train and val moved together (0.0554 vs 0.0608 at step 4001; final val 0.0492),
which says it was **not** memorizing the training windows *in the narrow sense*.
But note the tail is cut from one big shuffled file made by the same generators, so it
shares templates with the training text. Validation catches overfitting to specific windows, not
failure to generalize beyond the templates.

![Training and validation loss](docs/images/manual/overfitting.svg)

(Caveat from the code: the tail is held out of a *concatenated* file, so for a file made by
joining generators the tail is whatever generator came last, unless the file was shuffled. The
mixes in `data/` were built by the owner; I did not check their order.)

### 4.2 Answer-only masking

Training text looks like:

```
User: What does a cow say?
Assistant: A cow says moo.
```

We want the model to learn to *be the child*, not to predict what the parent says. With
`--answer-only`, `build_answer_mask` (`src/data.c`) marks every token that lies inside an
`Assistant:` reply (60,337 replies, 53.8% of tokens in the child run). In `get_batch`, positions whose
target is not inside a reply get target `-1`, and `forward()` skips targets of -1 when averaging
the loss. So the parent's lines are shown as *context* but never trained on. The same masking is
used by `teach_row` for `/teach`.

### 4.3 conf and acc

- `conf = 100 * exp(-loss)`: see section 1. Random guessing gives `100/vocab` % (0.1% for 1024).
- `acc` = the share of positions where the model's single top-probability token was the right one
  (`top1_acc` in `train.c`). It is computed from `a->probs` after `forward()` and **before**
  `backward()`, because backward overwrites that array with the gradient. It is measured only on
  the last micro-batch of logged steps and only over positions with a target (so it respects
  answer-only).
- They cannot both reach 100% when several answers are correct (the child can phrase "My name is
  Casey" in four ways), so a plateau below 100% is normal.

### 4.4 Why the child aced training questions but failed new phrasings

**Measured** (from the owner's testing, as summarized in the conversation; I did not re-run it): the
model answered **13 of 15 verbatim training questions** correctly but only **2 of 8 new phrasings**.

Why this happens: the model has 1.3M parameters and the corpus has a limited number of
templates. The cheapest way to push loss down is to associate exact token patterns with exact
continuations. A question worded differently does not match the stored pattern and the model
falls back on whichever trained pattern is nearest, which may be the wrong one. A larger model
trained on far more varied text learns more abstract features that survive rewording; this
one did not get the chance.

Remedies built into the project: (a) more varied phrasings in the generators, (b) the facts
retrieval of section 7, where varying the *facts* forces the model to learn "copy" rather than
"recall". `tools/retention_test.py` also uses word-for-word training questions, so it measures
**retention, not understanding** (its own docstring says so).

### Try it

```bash
./bin/stacked_gpt --data data/child_train_age5.txt --answer-only --val-frac 0.05 --val-batches 8 --stages 2 --steps 300
# the startup text prints: "answer-only loss: N replies, X% of tokens are trained on"
# and "validation: the last N tokens are held out"
```

**Common misunderstandings.** "Low val loss means it generalizes." Only to *more of the same
templates*. "answer-only hides the parent's text from the model." It is still in the context; it
just is not scored.

---

## 5. Progressive stacking

> **In plain words.** Train a short model first, because it is cheap, then add layers on top that start out doing nothing.

![Progressive stacking](docs/images/stacking.svg)


### 5.1 What

A deep model is expensive per step (2 layers: ~0.39 s/step; 6 layers: ~0.93 s/step, measured on
an idle machine per CLAUDE.md). But a shallow model can already learn the coarse structure of the
text. So: train 2 layers, grow to 4, then 8, so most steps are cheap. In the
command line: `--stages 2,4,8 --steps 300,300,600` (layers in each stage, steps in each stage).

### 5.2 How

1. The parameter array is allocated once at the **final** depth (`model_init` in `model.c`). More
   layers "turn on" simply because `depth` passed to `forward`/`train_steps` gets bigger.
2. **Identity init.** In `model_init`, each layer's output projections (`attn_proj_weight`, `mlp_down_weight`) and all
   biases start at 0. A transformer block computes `x + attention(x) + mlp(x)` (the "residual"
   form), so with those zeros the block computes `x + 0 + 0 = x`. A freshly turned-on layer
   changes nothing: the loss does not jump at growth time. Gradients can still reach the zero
   matrices because the other matrices in the block are random, so they leave zero and the
   layer learns.
3. **`--init copy`** (`grow_copy` in `stacking.c`) instead copies trained layers into the new
   slots: `memcpy` of a whole layer (the 12 tensors are contiguous, `layer_size` numbers).
   With 2 -> 4, layers 2,3 become copies of 0,1; with 4 -> 8, layers 4..7 copy 0..3 (valid
   only when `new <= 2 * old`). Idea from Gong et al. 2019 (progressively stacking BERT). The
   function does change (layers are applied twice), but residual blocks only add small
   refinements, so the new function stays close to the old and starts from useful weights
   rather than zeros.
4. **`--freeze-layers`** (`run_stages` in `main.c`): when a stage grows the model,
   `ft = prev` (first trainable layer = the old depth) and `train_emb = (ft == 0)`, so the
   old layers *and* the embedding are frozen. Then:
   - `trainable_ranges` lists only the new layers plus the final layernorm;
   - `backward` stops at layer `ft` (no gradients below it);
   - frozen layers share one scratch activation buffer, so memory and compute drop.
5. Each stage starts with a fresh Adam state and restarts the lr schedule at the top.

### 5.3 Why it works

Intuition: early layers of a language model learn coarse things (common words, local grammar)
that do not need 8 layers to learn. Training them cheaply first and refining with more depth
later spends compute where it is cheapest. The residual structure (`x + f(x)`) is what makes
growth safe: a layer is a "correction" to the stream, and an identity or near-identity
correction cannot hurt.

### 5.4 Limits

- `--freeze-layers` **does nothing** in a stage that does not add layers
  (`ft = (freeze && prev && grows) ? prev : 0`). You cannot use it to protect an old model
  while training it further at the *same* depth. That gap is the reason LoRA exists here.
- The **embedding is frozen too** under `--freeze-layers`. The embedding matrix is also the
  output (logit) matrix, so the model cannot adapt how tokens are read or predicted, only
  add new processing on top.
- With frozen old layers, new layers must make do with the old layers' representations; they
  can add things but not repair them.
- Stage depth cannot shrink, and `copy` assumes `new <= 2 * old`.
- Whether stacking beat training 6 layers from the start was not measured on the child model: the
  real run (`--stages 6 --steps 1 --hours 2`) used a single stage.

### Try it

```bash
# grow 2 -> 4 layers with copy init; the log shows [d2] then [d4]
./bin/stacked_gpt --data data/child_train_age5.txt --answer-only --stages 2,4 --steps 200,200 --init copy
# train only the new layers (layers 2,3) in the second stage:
./bin/stacked_gpt --data data/child_train_age5.txt --answer-only --stages 2,4 --steps 200,200 --freeze-layers
```

The stage header prints the number of trainable parameters; it is smaller under freeze.

**Common misunderstandings.** "Stacking makes the model 4x bigger at once." The memory is
allocated for the final depth from the start; only the *active* depth grows. "Identity init means the
new layers are copies." No: identity means they do *nothing*; copy is the separate `--init copy`.

---

## 6. Forgetting and the tools against it

### 6.1 The problem

**Catastrophic forgetting**: train on new material only and the weights drift to fit it; the old
skills are overwritten because the same parameters served both. Concretely here: train on the
age-6 data and the model may stop knowing the age-5 facts or the arithmetic. The weights are
shared; there is no separate drawer for old knowledge.

The tools, from cheapest to most structural:

### 6.2 Replay (mixing old data in)

Keep a share of old topics in the new training file. `data/child_train_age6.txt` is built that way
(life story 6 + grade 2 + baseball + farm). Every batch then pushes the weights to *keep*
old behaviour while learning new. Cost: nothing but file size. Limit: the old text must contain
nothing that contradicts the new (see section 8).

### 6.3 Low learning rate

Smaller steps move the weights less, so less is overwritten (and less is learned). Use
`--lr` lower than the original and a moderate `--start-frac`. Simple and often enough.

### 6.4 Freezing layers

Section 5. Protects the old layers and embedding, but only in a growing stage.

### 6.5 LoRA (`src/lora.c`)

> **In plain words.** Leave the original table untouched and learn a small correction built from two thin tables. It is like sticky notes on a textbook: you can peel them off.

![LoRA](docs/images/lora.svg)

![Which weights get adapters](docs/images/lora_where.svg)


**What.** LoRA = *Low-Rank Adaptation*. Freeze the original weight matrix `W0` and learn a small
correction beside it:

```
W = W0 + s * B * A         s = alpha / r
```

For a matrix of shape `[out][in]`: `A` is `[r][in]`, `B` is `[out][r]`, with a small *rank*
`r` (4 to 16). The product `B A` has the full shape `[out][in]` but can only express "r directions" of
change (rank at most `r`). The hope: *fine-tuning changes are low-rank*, so a few directions are
enough to learn a new topic.

Size: for the 128-wide model, rank 8 gives `8 * (128 + 384) = 4096` numbers for the qkv matrix
instead of `128 * 384 = 49,152`. All four matrices over 6 layers come to about 98,000 adapter
numbers vs 1.32M total (my arithmetic from the shapes in `mat_list`; the HOWTO says the file is
about 1 MB).

**With numbers.** For a 3 by 3 table at rank 1, `B` is one column and `A` is one row:

```
B = [1]     A = [0.5  1  0]     B*A = [0.5  1  0]
    [0]                               [0    0  0]
    [2]                               [1    2  0]
```

Six learned numbers describe a nine-number change. The saving is large for big tables: at 128 wide and rank 8, 2,048 numbers replace 16,384.

**Why B starts at zero.** `A` is filled with small random numbers (`N(0, 1/sqrt(in))`) and
`B = 0`, so `B A = 0` and `W = W0`: the model starts behaving exactly as before the adapter was
added. Why not make both zero? Look at the gradients below: `dB` is proportional to `A` and `dA`
is proportional to `B`. With both zero, both gradients are zero forever. With `B = 0` and `A`
random, the first `dA` is zero but `dB` is not, so `B` leaves zero, then `A` starts to learn too.

**The gradient (chain rule).** Backprop gives `dW`, the gradient with respect to the *full*
matrix. Since `W = W0 + s B A`:

```
dB = s * dW * A^T        [out][in] x [in][r]  ->  [out][r]
dA = s * B^T * dW        [r][out]  x [out][in] ->  [r][in]
```

Check the logic with one number: `W[o,i] = W0[o,i] + s * sum_k B[o,k] A[k,i]`. So
`dW[o,i]/dB[o,k] = s * A[k,i]`, and summing over `i` weighted by the upstream gradient
`dW[o,i]` gives `dB[o,k] = s * sum_i dW[o,i] A[k,i]`. That is exactly what `mat_grads` loops compute
(`gB[o*r+k] = s * acc`). Symmetrically for `A`. This chain rule is verified by `lora_selftest`
using finite differences (nudge one number, see if the loss changes as the formula predicts, and
check that `/lora off` restores the base weights bit for bit); it prints into `--selftest`.

**The "materialize" design.** The simple way to use an adapter would be to change `forward` to
compute `W0 x + s B (A x)` every time. That would touch the forward kernels, backward,
the KV-cache generation and the model file. Instead `lora.c` *materializes*: `M->params` always
holds the **effective weight** `W = W0 + s B A`, so every other part of the program just sees an
ordinary model. One LoRA training step is:

1. `forward` / `backward` as usual (full `dW` is computed into `M->grads`).
2. `mat_grads`: `dA`, `dB` from `dW` by the formulas above.
3. Global-norm clip over `(dA, dB)`, then an Adam step on `A` and `B` only (`lora_step`).
4. `mat_apply`: recompute `W = W0 + s B A` into `M->params`.

Trade-offs of this design (read from the code): memory holds one extra copy `W0` of the adapted
matrices; the backward pass still computes the full `dW` for every matrix, so a LoRA step is
not much cheaper than a full step; simplicity wins. The adapted matrices are the four big
ones per layer (qkv, attention out, MLP up, MLP down). Embedding, layernorms and biases stay
frozen (`train_steps` sets `train_emb = 0` and `ft = 0` when `M->lora` is set). Layer-decay,
Muon and weight decay do not apply to LoRA.

**Merge, off, adapter file.**
- `lora_merge`: free the adapter, keep `M->params` as is (the correction becomes permanent). This
  is what `--save` does: it writes the **merged model**, an ordinary model file.
- `lora_disable` (`/lora off`): copy `W0` back into the weights and free the adapter. You get the
  original model, bit for bit.
- `--lora-save FILE`: writes only `A` and `B`. Format: magic `LORA1`, integers (r, L, C,
  sizeof(real)), the alpha as a double, a 64-bit **hash of the base weights**, then A and B for
  every adapted matrix. On load, the hash is compared against the current base and a warning is
  printed if they differ ("trained on a different base model: result may be nonsense"). The hash
  samples every 7th byte, which is an identity check, not a security check.
- `--lora-load FILE` loads the adapter onto the current model: the loaded weights become `W0`.

**Why it helps with forgetting.** The original weights cannot be overwritten at all; the change
has limited rank and size; and the adapter can be removed. It limits *how* the model can
change, which also limits how much it learns (HOWTO: "LoRA learns somewhat less per step than
full training and is not for building a model from scratch").

### 6.6 `/teach` and `/replay`: learning in the middle of a chat

`/teach <answer>` corrects the last reply; `/teach <question> | <answer>` adds a pair. Both call
`teach_pair` in `train.c` with up to 120 small steps at `0.3 * lr` (TUI constant `TEACH_STEPS`). Design:

- **One example is not enough** to move a model, and many steps on *only* that example make the
  model answer everything with it. So each batch mixes the lesson with rehearsal.
- **Half of every batch is the lesson.** With a loaded corpus (`/replay FILE`), the batch has 4
  rows: rows 0 and 1 are the taught turn, row 2 is a random *earlier* lesson (if any), row 3 is
  a random window of the original training text. Without a corpus, the batch has up to 4 rows
  from the lesson plus earlier lessons (up to 64 are remembered: `TEACH_KEEP`). The lesson is half
  of the rows so it gets enough weight to be learned within ~120 steps, while the other half
  resists forgetting.
- **Answer-only loss**: `teach_row` encodes the text and gives targets only to tokens after
  `"\nAssistant:"`.
- **Stops early** when the loss on the taught answer alone (`teach_loss`: other rows masked to
  -1) falls below 0.1; this is checked every 3 steps.
- A fresh optimizer is made for every lesson, no warm-up, constant lr.
- It uses LoRA instead of full weights if LoRA is on (`lora_step`, and then the embedding is not
  trained). Otherwise the embedding is trained too.
- Nothing persists until `/save`.

**Measured** (CLAUDE.md, tiny throwaway model only): 2 of 3 lessons were recalled, the middle
one partly overwritten. The real child model has **not** been tested with `/teach`.

### 6.7 Freeze vs LoRA vs replay: which is better?

![How --freeze-layers works](docs/images/freeze_layers.svg)


| Tool | Protects | Costs | Weakness |
|---|---|---|---|
| Replay | everything in the replayed topics | bigger data file | only protects what you remember to include |
| Low lr | a bit of everything | slower learning | blunt |
| `--freeze-layers` | old layers + embedding | none (cheaper steps) | only when growing; new layers can't fix old representations |
| LoRA | every original weight (exactly) | extra W0 copy, learns less per step | limited rank, so limited new capacity; the adapter must still be trained with replay to keep new and old skills balanced |

**Important: this comparison is NOT yet measured on the real model.** The table is reasoning
from how each method works, plus the literature. The way to measure it is
`tools/retention_test.py`, run on (old model, freeze-grown model, LoRA-merged model, replay model)
after the same new material. Its 15 questions (groups `core`, `farm`, `math`, `age5`) give a
PASS/fail per question; a drop on `core` or `math` after new material is forgetting, while
`age5` answers (teacher Mrs. Miller, brother is nine) are *expected* to change at age 6.
Caveat: the questions are word-for-word from training, so it measures retention, not
generalization, and 15 questions is a coarse score.

### Try it

```bash
# continue an age-5 model into age 6 with a LoRA adapter (HOWTO 2.4b); lr 1e-3..3e-3 suits adapters
./bin/stacked_gpt --load ~/Desktop/child_model.bin --data data/child_train_age6.txt --answer-only \
    --stages 6 --steps 1500 --lr 1e-3 --lora-r 8 --lora-save ~/Desktop/age6.lora --save ~/Desktop/child_age6.bin
# did it keep the old things?
tools/retention_test.py ~/Desktop/child_model.bin ~/Desktop/child_age6.bin --verbose
# TUI: /lora 8, /teach ..., /lora off  (see /help)
```

**Common misunderstandings.** "LoRA can't forget." It cannot overwrite `W0`, but the *effective*
weights `W0 + sBA` can still change behaviour a lot. "`--freeze-layers` makes fine-tuning safe."
Only in a stage that grows the model. "`/teach` is permanent." Only after `/save`.

---

## 7. Retrieval instead of memorization: the facts table

> **In plain words.** Instead of memorizing that its name is Casey, the model learns to read it from a note placed above your question.

![Facts retrieval](docs/images/facts.svg)


### 7.1 The problem and the idea

A 1.3M-parameter model learns "My name is Casey" only by seeing it thousands of times in
consistent form, and changing the name means retraining. And there was a concrete conflict: the
age-5 file says "I am five", the age-6 file says "I am six"; training on both without care fights
itself. The fix: do not store changeable facts in the weights; store them in a small
**SQLite table** and teach the model the *skill of reading them*.

### 7.2 How (`src/facts.c`)

Table: `facts(key TEXT PRIMARY KEY, value TEXT, keywords TEXT)`, for example
`name | Casey | name,called,who are you`. Before each reply in `/talk` (see `talk_turn` in
`kv_generate.c`), `facts_select(question, previous_question, ...)` builds a line:

```
Facts: name=Casey; age=six; teacher=Mr. Davis
User: What is your name?
Assistant: My name is Casey.
```

The facts line is placed at the **top of the prompt**, is **not stored** in the conversation
history, and is looked up again each turn (so a changed fact applies immediately), and it eats
into the context budget (the history is trimmed to make room).

**The matching rule** (identical in `facts.c` and the Python generator):

1. `normalize`: lowercase; every run of non-alphanumerics becomes one space; one space at each end.
2. The text searched is the current question plus the previous user line (so "How old is he?"
   after a brother question still works).
3. A fact is selected if **any** of its comma-separated keywords appears as **whole words**
   (the keyword is normalized to ` word ` with spaces on both sides, then `strstr`). So "dog"
   matches "my dog is" but not "dogs", and "old" matches "how old" but not "gold".
4. At most 6 facts and 240 bytes, in the order they were added (`ORDER BY rowid`). No match
   means no Facts line at all.

Default keywords for well-known keys live in the `DEFKW` table (name -> `name,called,who are
you`, age -> `old,age,birthday`, brother -> `brother`, ...). Any other key uses its own name as the keyword.
`facts_set` validates keys (a-z, 0-9, `_`) and values (1-80 chars, no `;`, no newline), since
`;` is the separator in the Facts line. Without a build using `-DUSE_DB=ON` every function is a stub.

### 7.3 Why the training data must vary the facts

If every conversation said `Facts: name=Casey` and the answer was "My name is Casey", the model
could ignore the Facts line and just memorize "Casey". It would then ignore a later change. So
`tools/gen_fact_dialog.py` invents a **different random child each conversation** (names, ages,
teachers, towns, brother, pets, foods) with the facts at the top. The only way to get the loss
down across thousands of different children is to learn the *skill*: find the matching
`key=value` in the Facts line and copy the value into a sentence template. Same principle as
everything in ML: to make the model learn X, make the data vary in everything *except* X.

Details in the generator that build robustness (read from `conversation()`):

- **Missing facts** (each fact is dropped with probability 0.15): the model must say "I do not
  know. Can you tell me?" when the answer is not in the Facts line. That is honesty by
  construction. (Visible in `data/facts_dialog.txt`: "What do you call your mom?" -> "I do not
  know" when no `mother=` fact is listed.)
- **Trap questions** (25% of conversations): "Where do cows live?" contains the keyword `live`
  and pulls in the `town` and `state` facts by accident. The correct answer ignores the Facts line
  ("Cows live in the pasture and in the barn"). These are the failure mode the keyword rule
  guarantees will happen, taught as explicit examples.
- **Several topics per conversation** (1 to 4) and the **follow-up** ("How old is he?").
- Multiple phrasings per question and per answer.

Failure modes remaining (assessment from the code, not tested): accidental matches not covered by
traps (any common word that is a keyword, such as "home", "old", "state"); a fact whose keyword
is missing from the question's wording ("Where were you born?" matches nothing and the model
gets no help); a model that has never seen the facts line style (an old model) may be confused
by it, which is why `/fact on` is documented as "only for a model trained on Facts: data".

**Train/run-time match.** An earlier version of `gen_fact_dialog.py` wrote one Facts header per conversation (the union of what all
its questions pull in), which differs from run time, where `talk_turn` recomputes the line each turn from only the current and
previous questions. That was fixed: the generator now writes **one training sample per turn**, each with the Facts line chosen from
that turn's question and the previous one, followed by the conversation so far. That is exactly the prompt the program builds,
so the model never trains on a prompt it will not see (3,000 conversations become about 8,500 samples).

### 7.4 Keeping the C rule and the Python rule identical

If the generator's rule differs from the C rule, the model trains on prompts it will never see.
`tools/check_fact_match.py` guards this: for N samples (default 120) it builds a scratch
SQLite file from the sample's Facts line, calls `bin/stacked_gpt --db FILE --facts-show
"last question" --facts-prev "previous question"` to see what the C program would select, and compares with `select_facts()` in
`gen_fact_dialog.py`. It prints every mismatch and a final `checked N questions, M mismatches`
(exit code 1 if any). It needs a build with `-DUSE_DB=ON`. It reported 0 mismatches on 300 samples when the generator was last changed;
the dataset is `data/facts_dialog.txt`.

### 7.5 Why this fixes "I am five" vs "I am six"

With retrieval the age is data, not weights: `/fact set age six` changes it, and the model reads
whichever value is in the Facts line. The conflicting age-5 and age-6 *life-story* files no longer
need to disagree about a fixed memorized value, because the training for "what is your age"
comes from the varied facts file where age is `five`, `six`, `seven` or `eight` at random.
(Life-story files that state "I am five" in plain text still exist; mixing them in would reintroduce
the conflict, so check before mixing.)

**Status: no model has been trained on `data/facts_dialog.txt` yet.** Everything in this section
is design and code reading; the claim "the model learns to copy" is a prediction, to be checked
on unseen children and phrasings, the same test that the first model failed.

### Try it

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_DB=ON && cmake --build build
python3 tools/gen_fact_dialog.py 3000 /tmp/facts_test.txt 1       # N conversations, output file, seed
./bin/stacked_gpt --db /tmp/f.db --fact name=Casey --fact age=six --facts-list
./bin/stacked_gpt --db /tmp/f.db --facts-show "How old are you?"   # prints the Facts line it would use
python3 tools/check_fact_match.py data/facts_dialog.txt 50         # C and Python agree?
```

**Common misunderstandings.** "The model looks facts up itself." No: ordinary program code
(`facts_select`) does the lookup and writes the result into the prompt; the *model* only learned to
copy from text in its context. "It is the same as RAG with a vector database." It is the same idea
(retrieve, then read) with the simplest possible retriever: keywords, not embeddings.

---

## 8. The curriculum as a design

### 8.1 What the generators do

All generators in `tools/` are **seeded** (same seed, same file) Python scripts that write the same
format: one line per turn, `User:` (parent) / `Assistant:` (child), a blank line between
conversations, answers on one line. The model *is* the child, so only the child lines are learned
(`--answer-only`).

| Script | Teaches | Usage (from its docstring) |
|---|---|---|
| `gen_child_dialog.py` | farm facts, arithmetic, morals, obedience, "why?" questions, 1st-grade grammar, "I do not know" | `python3 tools/gen_child_dialog.py [N] [OUT] [SEED]` |
| `gen_life_story.py AGE` | "memories": a fixed life story for age 5, 6 or 7 | `python3 tools/gen_life_story.py [AGE] [N] [OUT] [SEED]` |
| `gen_baseball_dialog.py` | T-ball rules, equipment, counting, sportsmanship, a few memories | `python3 tools/gen_baseball_dialog.py [N] [OUT] [SEED]` |
| `gen_school_dialog.py GRADE` | grade 2 or 3: + - x / signs, place value, fractions, grammar, passages, science | `python3 tools/gen_school_dialog.py GRADE [N] [OUT] [SEED]` |
| `gen_fact_dialog.py` | reading answers from a Facts line (section 7) | `python3 tools/gen_fact_dialog.py N OUT SEED` |

Design choices (from the docstrings and CLAUDE.md, spot-checked in code):

- **Arithmetic is computed in the script**, so every number is correct. A model cannot learn
  arithmetic from wrong examples.
- **"I do not know" is taught on purpose**: for things a child cannot know, the child says so and asks,
  instead of inventing. This is a form of honesty training. Likewise, when the child did something
  wrong it tells the truth, says sorry, and offers to fix it.
- **Obedience and asking "why"**: instructions come with reasons; the child asks why.
- **Age mapping**: age 5 = 1st grade, 6 = 2nd, 7 = 3rd. The life-story generator takes AGE and
  adds new memories while repeating the old ones. The school generator exists for grades 2 and 3 only.

### 8.2 Why facts must be identical across files

A model this small remembers what is repeated *consistently*. If the dog is "Rusty" in 3000
conversations and "Rex" in 3000 others, the loss minimum is to say each about half the time. The
life-story constants are therefore fixed in the script: Casey, Mama, Daddy, brother Sam (age =
AGE + 4), Nana, dog Rusty, cat Whiskers, horse Biscuit, cow Daisy, calf Buttercup, pig Wilbur, Cedar
Falls Iowa; teachers Mrs. Miller (age 5), Mr. Davis (6), Mrs. Lopez (7). "Keep the facts below
unchanged between runs" is written in the generator itself.

### 8.3 Why not to mix contradicting files

`life_story_age5` says "I am five"; `age6` says "I am six". Training on both at once teaches the
model to answer either at random. So the mixes are built deliberately:
`data/child_train_age5|stage2|age6|age7.txt`. age7 = life story 7 + grade 3 + grade 2 + baseball
+ farm; age6 = life story 6 + grade 2 + baseball + farm. The **school and baseball files say
nothing about the child's age, grade or teacher** (by design), exactly so that they can be
replayed at any later age without clashing with the life story.

### 8.4 Replaying old material when growing up

When a stage adds a new age, the previous material stays in the mix (replay, section 6.2). A grade-3
child should still know "what does a cow say" and grade-2 sums, so those files are included in
the age-7 mix. Without replay the model would slowly forget them. This is the manual version of
"experience replay" from the continual-learning literature, and the same reasoning behind `/replay`
for `/teach`.

### 8.5 What not to put in

The CHILDES toddler transcripts (`/home/sudocpp/Desktop/AI Train`) are real child speech but only
about 0.5 MB / 4,600 replies of toy-play fragments and toddler errors averaging 4.9 words.
Mixing it into the 5-7 year-old data would teach fragments and fight the grammar files. Suggested use
in CLAUDE.md (not done): a separate experiment model on that first, then the age-5 data.

### 8.6 Verifying the data

CLAUDE.md warns that a naive regex checker misreads chains like `7 + 7 + 7 = 21`, so checkers
must exclude chains. The first thing to do after changing a generator is to read some of its output.

### Try it

```bash
python3 tools/gen_child_dialog.py 20 /tmp/farm.txt 1 && head -20 /tmp/farm.txt
python3 tools/gen_life_story.py 6 10 /tmp/ls6.txt 1 && head -12 /tmp/ls6.txt
python3 tools/gen_fact_dialog.py 5 /tmp/f5.txt 1 && cat /tmp/f5.txt
```

Compare two runs with the same seed (identical) and different seeds (different phrasing and facts).

**Common misunderstandings.** "More data always helps." More *consistent* data helps; more
conflicting data hurts. "The model learns the grade level." It learns the *text* of that grade,
which is what makes the template caveat (section 1.4) matter.

---

## 9. Analysis: ablating hidden units (`src/analyze.c`)

> **In plain words.** Switch off one part and see how much worse the model gets. A big change means it was relying on that part.

### 9.1 What

`analyze()` asks, "Which hidden units does the trained model really depend on?" It only works
with `--mixed-act`, where hidden unit `j` in every MLP uses activation `j % NUM_ACTIVATIONS` (gelu, relu2,
tanh, silu, linear, sigmoid), so the model has units of several kinds. (Without it every unit is
gelu and the tool says so and exits.)

### 9.2 How

An **ablation** removes a component and watches what breaks:

1. Take one fixed batch, compute the baseline loss.
2. For each layer `l` and each hidden unit `j` (4C units per layer, so `L * 4C` forward
   passes in total), set that unit's output to 0 for all positions
   (the hook is `M->ablate_layer`/`M->ablate_unit` inside `forward()`) and recompute the loss on the *same*
   batch.
3. `delta = loss_ablated - loss_baseline` (in nats; the table shows milli-nats). Sum
   per activation type and divide by the number of units of that type.
4. Print a table: rows = layers (and an `all` row), columns = activation types, and the most
   relied-on type per row. Higher number = silencing that unit hurts more = the model leans on it.

### 9.3 What it teaches (and the caveats)

It is a very simple form of **interpretability**: opening up a network and finding which parts do
the work. The caveats are in the code comment and worth repeating: it measures *reliance*, not
quality (a unit may matter because it is the only one doing a job); units can compensate each
other (silencing one is not the same as removing the capability); and few sequences are noisy (use
`--eval-seqs 16` or more). It costs one forward pass per unit, so it is slow for big models. I did
not run it on the child model, so I have no measured result to report.

`analyze.c` also holds `ensure_data()`, a small helper that loads text from a file, from the database,
or makes synthetic text if none is loaded yet; it has nothing to do with analysis.

### Try it

```bash
./bin/stacked_gpt --mixed-act --stages 2 --steps 200 --analyze --eval-seqs 4
```

(The flags `--analyze` and `--eval-seqs` exist in `main.c`; I did not run this command for the chapter.)

**Common misunderstandings.** "Highest delta = best activation function." It means the model
relies on those units more, not that the activation is superior.

---

## Summary of what is measured and what is not

Measured (in logs or CLAUDE.md): the child run's loss curve and speed (section 1.3); the clip
rate finding (tiny model); 13/15 vs 2/8 on verbatim vs unseen questions (owner's test); `/teach`
2 of 3 on a tiny model.

Read from the code, not yet tested on the real model: the freeze-vs-LoRA-vs-replay comparison;
Muon vs AdamW; layer decay; the facts retrieval and the train/run-time header difference;
stacking vs a single-stage 6-layer run; the ablation tool.

The next experiments that would turn assumptions into measurements: (1) train on
`data/facts_dialog.txt` mixed with the other files and test unseen children and phrasings;
(2) the same age-6 stage three ways (replay only, LoRA, freeze) scored by
`tools/retention_test.py`; (3) the `--clip` comparison; (4) a Muon vs AdamW run with identical settings.

---

# Part C2: Two more ways to protect and order learning

Part C covered replay, freezing, LoRA and retrieval. This part adds two ideas that attack the same two problems from other
directions: **what order the model sees things in** (curriculum) and **how to stop a model from drifting away from what it
already knows** (self-distillation). Both are small additions to the code: `src/data.c` (tiers) and `src/distill.c` (teacher).

## C2.1 Coarse-to-fine curriculum

> **In plain words.** Teach easy material first, then add harder material without dropping the easy.

![Curriculum](docs/images/curriculum.svg)

### What
Instead of one shuffled text file, you give several TIERS ordered from simple/coarse to detailed/fine. At the start of a run the
trainer draws batches only from tier 1; as the run progresses it unlocks tier 2, then tier 3, and from then on draws from all
unlocked tiers, giving the newest tier double weight. Tier k opens at `ramp * k / K` of the run (default ramp 0.6, so with three
tiers they open at 0%, 20% and 40%, and the last 60% of the run sees everything).

![Share of picks from each tier](docs/images/manual/tier_mix.svg)

With 3 tiers all open, about 25% of picks come from tier 1, 25% from tier 2 and 50% from tier 3.

### How (file:function)
* `data.c: data_load_tiers` reads the files, joins them with a blank line between, and remembers the byte offset of each tier.
* `data.c: tokenize_data` converts those byte offsets into **token** offsets (`tier_tok[]`) by walking the token list and adding up
  each token's byte length, the same trick the answer-only mask uses.
* `data.c: data_tiers_open` decides how many tiers are open from the run's progress; `train.c: train_steps` calls
  `data_set_progress(pos)` every step with the same schedule position the learning-rate curve uses (so `--start-frac` resumes the
  curriculum in the right place too).
* `data.c: get_batch` first picks a tier (weighted), then a random window inside it. Validation windows are never trained on: the
  tail of the last tier is excluded from sampling.
* `tools/make_curriculum.py` is a quick way to make tiers from an existing dialogue file: it scores each conversation by average
  words per reply plus half the number of turns, sorts, and cuts into equal-size tiers.

### Why it can help (intuition first)
People learn "a cow is an animal that says moo" before "a cow is a ruminant with four stomachs". The detail rests on the basics. For
a small network the same ordering has two plausible benefits:
1. **Easy structure is learned fast and stays.** Short regular sentences quickly teach the model the dialogue format, common
   words and simple facts. The gradient from hard text, which is noisy and sometimes contradicts the simple rule, does not
   compete with that early structure.
2. **Rehearsal is built in.** Because the early tiers keep being sampled, the simple material is never dropped; that is the same
   idea as replay, but arranged automatically over one run.

### Honest limits
* The effect of curriculum learning in language models is **mixed in the research literature**; sometimes it speeds learning, sometimes
  it changes nothing, and a bad difficulty measure can hurt. This implementation has only been smoke-tested on a tiny model (the
  tiers open on schedule and the loss falls); it has **not** been compared against ordinary shuffled training on the child model.
  The way to find out is to train twice with the same data and steps (shuffled vs `--curriculum`) and compare `tools/retention_test.py`
  scores and unseen-phrasing answers.
* "Difficulty = reply length" is a proxy. A short reply can be hard (a subtraction) and a long one easy (a templated greeting). You can
  build better tiers yourself, for example by writing the generators so tier 1 contains only name/animal/colour facts.
* Validation uses the end of the last tier, so validation loss during the early part of the run measures text the model has not
  been shown yet and looks bad. That is expected.

### Try it
```bash
python3 tools/make_curriculum.py data/child_train_age5.txt 3 /tmp/age5_tier
./bin/stacked_gpt --curriculum /tmp/age5_tier1.txt,/tmp/age5_tier2.txt,/tmp/age5_tier3.txt --answer-only \
    --embd 32 --heads 2 --seq 64 --vocab 300 --batch 4 --stages 2 --steps 200
```
Watch the `tiers 1/3 ... 2/3 ... 3/3` field in the log lines.

**Common misunderstanding:** "the model forgets tier 1 once it moves on". It does not: earlier tiers stay in the sampling mix.

## C2.2 Self-distillation ("learning without forgetting")

> **In plain words.** Keep a frozen copy of the model from before this round of training. While learning, the model is penalized for answering very differently from that older self.

![Self-distillation](docs/images/distill.svg)

### What
Before training starts, the program takes a frozen **snapshot** of the model: the *teacher*. During training every batch is run
through both the teacher and the model being trained (the *student*), and the loss gets a second term:

```
loss = CrossEntropy(student, true next token)  +  lambda * KL( teacher || student )
```

### The math, step by step
* The student outputs probabilities `p` over the vocabulary; the teacher outputs `q` for the same context.
* **KL(q || p) = sum_i q_i * ln(q_i / p_i)** is 0 when `p == q` and grows as they disagree. It is the extra "surprise" the student has
  if the teacher's beliefs are the truth.
* Cross-entropy with a one-hot target has gradient `p - onehot` with respect to the logits (Part B). The gradient of
  `KL(q || p)` with respect to the same logits is `p - q` (q is a constant here). So the combined gradient is
  `(p - onehot) + lambda*(p - q) = (1 + lambda)*p - lambda*q - onehot`. That single line is the only change to backpropagation:
  `forward_backward.c: backward` starts from this row instead of `p - onehot`. Everything else is untouched.
* `selftest.c` (through `distill.c: distill_selftest`) checks this with finite differences: the analytic gradient of
  `CE + lambda*KL` matches the numeric one (worst relative error about 2e-6 on meaningful entries).

### KL with numbers
Teacher `q = [0.7, 0.2, 0.1]`, student `p = [0.5, 0.3, 0.2]`:

```
KL = 0.7*ln(0.7/0.5) + 0.2*ln(0.2/0.3) + 0.1*ln(0.1/0.2)
   = 0.235 - 0.081 - 0.069
   = 0.085
```

If the two lists were identical, every `ln(1)` would be 0 and so would KL.

### Why it works (intuition)
The single correct next token is a thin signal. The teacher's *whole distribution* says more: that "dog" and "puppy" were both
plausible, that "banana" was not. Asking the student to reproduce that distribution on every context in the batch protects the
knowledge in places the new data never visits, and replay can only protect the sentences you replay. Lambda is the strength of the
spring: tiny lambda means "learn the new data, drift freely", large lambda means "barely change".

### How (file:function)
* `distill.c: teacher_new` snapshots the model through the same save format used for files (`model_to_buf` / `model_from_buf`), and
  allocates activations with every layer marked frozen so they all share one scratch buffer (the teacher never runs backward).
* `distill.c: teacher_apply` runs the teacher on the batch and stores its probabilities in `Acts.tq` (plus lambda).
* `forward_backward.c: backward` blends `tq` into the logits gradient as above.
* `distill.c: teacher_kl` computes the drift (the `kl` column in the log) before backward overwrites the probabilities.
* `train.c: train_steps` makes the teacher at the start of each run and applies it to every micro-batch. `teach_pair` does the same
  for `/teach`, but only for rows 2 and 3 of each batch (the rehearsal rows): rows 0 and 1 are the lesson, which is supposed to
  *differ* from the old model.

### Measured and not measured
* **Measured (tiny model, 100 steps):** the drift `kl` after training was 0.25, 0.13 and 0.003 for lambda 0.01, 1 and 20. The spring works.
* **Not measured:** whether it keeps the child model's answers better than replay or LoRA. That needs the three-way comparison with
  `tools/retention_test.py`.

### Trade-offs and limits
* **Cost:** about 30% more time per step (one more forward pass) and one extra copy of the weights.
* **Useless on a random model:** a freshly created model is a random teacher. Use it when *continuing* a trained model.
* **Resists real corrections:** if the old model was wrong about something, the spring pulls toward the wrong answer. Keep lambda
  moderate (0.1 to 1) and rely on the cross-entropy term to win on the new data. In a multi-stage run the teacher is re-snapshotted at the
  start of each stage, so it is "the model at the start of this stage", not "the model at the very beginning".
* **Layers added later:** because new layers start as identity blocks, a freshly grown model computes the same function as before,
  so the snapshot teacher is meaningful right after `--stages` grows it.

### Try it
```bash
./bin/stacked_gpt --load ~/Desktop/child_model.bin --data data/child_train_age6.txt --answer-only \
    --stages 6 --steps 300 --lr 1e-3 --distill 0.5 --save /tmp/age6_distill.bin
python3 tools/retention_test.py ~/Desktop/child_model.bin /tmp/age6_distill.bin
```
In the TUI: `/distill 0.5` before `/train` or `/teach`, `/distill off` to stop.

**Common misunderstanding:** "distillation means a smaller student". Here it is *self*-distillation: the student has the same size and
is the same model that is being trained; the teacher is just its own earlier self.

## C2.3 Using them together (the two runs in this project)

Curriculum answers "in what ORDER should new material arrive?" and distillation answers "how far may the model DRIFT from what it knew?"
so they combine without conflict:

* **Fresh model, curriculum only.** `--curriculum data/age5_tier1.txt,...tier3.txt` on a new 10-layer model (`--stages 10`, a 2-hour timed run).
  Distillation is pointless here: a random model is a useless teacher.
* **Trained model, curriculum + distillation.** `--load child_model.bin --curriculum data/age6_tier1..3.txt --distill 0.5 --lr 1e-3` continues the age-5
  model into age 6: the new material arrives coarse to fine, while the spring keeps the predictions close to the age-5 model. One predictable
  consequence: where the new data *deliberately* disagrees with the old model (the age-5 file says "I am five", the age-6 file says "I am six") the
  spring resists the change. That is exactly the kind of fact that belongs in the facts table (Part C, section 7) instead of in the weights.
* **How to judge.** `tools/retention_test.py start.bin result.bin`; and read the `kl` column (drift) and the `tiers` column in the log.

Exact commands are in `HOWTO.md` section 6, examples (e) and (f). These two runs were started but, when this was written, not yet evaluated.

## C2.4 How the protections fit together

| Protection | Works on | Cost | Weak spot |
|---|---|---|---|
| Replay / mixed data | the sentences you replay | none (but needs the old data) | only protects what you replay |
| Freeze layers | old layers and the embedding | cheaper per step | only in a stage that grows depth |
| LoRA | every original weight (frozen) | a bit slower, small adapter file | limited capacity for new skills |
| Self-distillation | model behaviour on every batch context | +30% time | pulls toward old mistakes |
| Curriculum | the order of learning | none | gains uncertain; needs good tiers |
| Retrieval (facts) | facts that change | a database lookup | must be trained once, keyword matching is crude |

They are not exclusive. A sensible age-6 run is: replay in the data, `--lora-r 8` or `--distill 0.5` (or both), and the facts table for
anything that changes. Which combination actually keeps the child's age-5 knowledge best is an experiment still to be run.

---

# Part D: Putting it together

## The life of the child model, start to finish

| Stage | What you do | Which code does the work | What to check |
|---|---|---|---|
| 1. Make the curriculum | `tools/gen_child_dialog.py`, `gen_life_story.py`, `gen_baseball_dialog.py`, `gen_school_dialog.py`, `gen_fact_dialog.py` | Python generators with fixed seeds | open the files; verify arithmetic with a script |
| 2. Train at age 5 | `--data data/child_train_age5.txt --answer-only --hours 2` | `tokenizer.c` learns merges, `train_steps` loops | val loss falls; `tools/retention_test.py` |
| 3. Test honestly | ask unseen phrasings, not training sentences | `/talk`, `tools/retention_test.py` | memorizing is not understanding (the age-5 model scored 13/15 on training sentences and only 2/8 on new ones) |
| 4. Grow up | age 6, age 7 data, replayed old topics | `--load`, lower `--lr`, `--start-frac`, optionally `--lora-r`, `--distill`, `--curriculum` | retention score before vs after |
| 5. Teach during conversation | `/replay`, `/teach` | `teach_pair` in `train.c` | the corrected answer comes back; old answers survive |
| 6. Keep changing facts out of the weights | `/fact set`, `--fact` | `facts.c`, `talk_turn` | the answer changes with the database, no training |

## Why each design choice exists

* **Everything in one flat array.** The optimizer, the saver, the grower and the LoRA code can all treat "the model"
  as ranges of numbers instead of knowing about every tensor.
* **Hand-written backward pass.** It makes backpropagation visible and teachable; the finite-difference test
  proves it correct.
* **Identity-initialized blocks.** A new layer that outputs zero is a no-op, so the model can be grown without changing
  what it says; that is what makes progressive stacking and `--freeze-layers` safe.
* **Weight tying and RoPE.** The embedding doubles as the output matrix (fewer parameters), and rotary positions
  need no learned position table.
* **Answer-only loss.** The child should learn to *answer*, not to imitate the parent's questions.
* **Small and templated data.** It trains in two hours on a CPU, but templated text is easy to memorize, so the tests
  must use phrasings the model has not seen.
* **LoRA vs freeze vs replay vs distillation.** Different ways of protecting old knowledge; see Parts C and C2. They have not yet been
  compared on the real child model.
* **Curriculum.** Simple text first, detail later, with earlier tiers still rehearsed (Part C2); whether it helps here is unmeasured.
* **Facts in a database.** Small models cannot reliably memorize many facts and cannot update them cheaply; copying a
  fact from the prompt is a skill that can be trained once.

## Honest limits

* About 10 MB of weights trained on templated dialogue will not reason or generalize broadly; it is a *teaching
  instrument*, not an assistant.
* Everything is measured on a handful of tests. Claims such as "LoRA retains more than full fine-tuning here" are
  hypotheses until `tools/retention_test.py` says so.
* The fact lookup is keyword matching, deliberately simple, and has known false matches (for example "Where do cows
  live?" pulls in the child's town).
* The code favors clarity over speed: it is CPU-only, double precision, and does not use a GPU.

## Experiments to try next

1. Train the same data with `--optim adam` and `--optim muon` and compare validation loss (`scripts/compare_optimizers.sh`).
2. Continue to age 6 several ways (full, `--lora-r 8`, `--distill 0.5`, grow with `--freeze-layers`) and compare with `tools/retention_test.py`.
   Then train the same data once shuffled and once with `--curriculum` and compare.
3. Mix `data/facts_dialog.txt` into the data, train, then check that `/fact set name Zed` changes the answer to
   "What is your name?" without any training.
4. Run `--analyze` to see which hidden units matter, and try to explain why.
5. Change the clip threshold (currently hard-coded to 1.0) and see whether training changes (see `CLAUDE.md`).
6. Write more varied phrasings of the training questions; check whether unseen-phrasing accuracy rises.

## Where to go from here

* **Papers behind the parts:** "Attention Is All You Need" (transformer), the GPT-2 report (this architecture family),
  BPE (Sennrich et al.), AdamW (Loshchilov and Hutter), RoPE (Su et al.), LoRA (Hu et al.), LLaMA Pro (block expansion).
* **Next-Concept Modeling** (Stanford, October 2026) generates text coarse-to-fine instead of left-to-right. It is
  interesting to read but does not fit this project's goals (see the discussion in the project notes).
