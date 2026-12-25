# SLM / `stacked_gpt` --- Practical How-To Manual

> **Purpose:** Help you choose the right options, understand what they
> change, know when to use them, and run the model safely.
>
> This is the practical operating manual. For the implementation and
> mathematics behind the algorithms, see [GUIDE.md](GUIDE.md). For the
> project's repeatable farm-child training recipe, see
> [RUNBOOK.md](RUNBOOK.md).

------------------------------------------------------------------------

## New here? Read this first

The program does one thing: it **reads a lot of text and learns to guess what comes next**. If you train it on conversations, "what comes next" after a question is an answer, so it appears to chat.

- **To run it,** read chapters 1 to 3, then the first walkthrough in 3A.
- **To train it well,** read chapters 4 to 8 and 12.
- **To understand how it works,** read chapters 16 to 18.
- **When a word is unfamiliar,** check the glossary at the end.

## Contents

1.  [What this project is --- and is
    not](#1-what-this-project-is--and-is-not)
2.  [Choose a workflow](#2-choose-a-workflow)
3.  [Build and verify](#3-build-and-verify), then [your first run](#3a-your-first-run-step-by-step)
4.  [The important concepts](#4-the-important-concepts)
5.  [Choosing a model size](#5-choosing-a-model-size)
6.  [Choosing and preparing data](#6-choosing-and-preparing-data)
7.  [Training options, explained](#7-training-options-explained)
8.  [Avoiding forgetting when continuing
    training](#8-avoiding-forgetting-when-continuing-training)
9.  [Using a trained model](#9-using-a-trained-model)
10. [The interactive TUI](#10-the-interactive-tui)
11. [Optional SQLite features](#11-optional-sqlite-features)
12. [Understanding training output](#12-understanding-training-output)
13. [Common recipes](#13-common-recipes)
14. [Troubleshooting and mistakes to
    avoid](#14-troubleshooting-and-mistakes-to-avoid)
15. [Quick option reference](#15-quick-option-reference)
16. [Reading the source code: how the AI is built](#16-reading-the-source-code-how-the-ai-is-built)
17. [Activation functions: what they do and when each helps](#17-activation-functions-what-they-do-and-when-each-helps)
18. [The complete learning process, step by step](#18-the-complete-learning-process-step-by-step)
19. [The farm-child training runbook](#19-the-farm-child-training-runbook)
20. [Experiments, evaluation, and scientific discipline](#20-experiments-evaluation-and-scientific-discipline)
21. [Source-code map and further learning](#21-source-code-map-and-further-learning)

------------------------------------------------------------------------

## 1. What this project is --- and is not

`stacked_gpt` is a small GPT-style language model implemented in C. It
can train on text locally using your CPU, save its learned weights,
generate text, carry on conversations when trained in a conversation
format, and continue learning from additional data.

The project includes several techniques that are useful to explore in a
small model:

-   **Learned BPE tokenization:** the tokenizer can learn subword tokens
    from the training corpus.
-   **Transformer attention:** the model uses attention to combine
    information from earlier tokens.
-   **Progressive stacking:** training can begin with fewer active
    layers and add depth in later stages.
-   **Sparse attention:** reduce the number of earlier tokens each
    position attends to.
-   **LoRA:** adapt a trained model by learning small adapter weights
    while keeping its base weights frozen.
-   **Replay and self-distillation:** approaches for reducing the loss
    of previously learned behavior.
-   **Curriculum learning:** introduce simpler training material before
    more difficult material.
-   **Fact retrieval:** optionally place matching facts from SQLite into
    a conversation prompt.

### What it is good for

Use this project when you want to:

-   Learn how a GPT-style model is built and trained.
-   Experiment with tokenization, attention, optimization, and model
    growth.
-   Train a small model on a focused, carefully prepared corpus.
-   Explore how a model behaves when it learns new material over time.
-   Compare training strategies using repeatable experiments.
-   Run inference locally without calling a hosted model API.

### What it is not designed to guarantee

A small model is not automatically a smaller version of a large
commercial assistant. Its knowledge, reasoning ability, reliability, and
language quality are limited by its parameter count, data, training
time, and design.

Do not assume that:

-   More layers always produce better answers.
-   A lower training loss guarantees useful conversation.
-   A model will reliably know facts that were not represented in its
    training data.
-   Teaching one answer makes the model understand the subject
    generally.
-   A fact database makes the model a general-purpose retrieval system.
-   A small CPU-trained model will match the quality of a large
    pretrained model.

**Practical rule:** start with a small experiment, measure it, and
change one major variable at a time.

------------------------------------------------------------------------

## 2. Choose a workflow

![Workflow from build to use](docs/images/manual/workflow.svg)

*The usual path. Training is normally repeated several times.*

You can use the program in two main ways.

  -----------------------------------------------------------------------
  Workflow                Best for                Choose it when
  ----------------------- ----------------------- -----------------------
  Command line            Repeatable runs,        You know the options
                          scripts, automation,    you want and want a
                          benchmarks              reproducible command

  TUI (`--tui`)           Interactive             You want to explore a
                          experimentation,        model step by step
                          chatting, teaching,     
                          changing settings       
  -----------------------------------------------------------------------

### Which training strategy should I use?

  -----------------------------------------------------------------------
  Your goal               Start with              Why
  ----------------------- ----------------------- -----------------------
  Train a model from      `--data` and `--stages` The simplest baseline
  scratch                                         

  Learn with increasing   `--stages` and          Adds capacity in
  model depth             optionally              controlled stages
                          `--init copy`           

  Train on simple         `--curriculum`          Controls the order in
  material before complex                         which data becomes
  material                                        available

  Continue a trained      `--load` plus `--data`  Starts from existing
  model on new material                           weights

  Preserve the original   `--lora-r`              Trains adapters rather
  weights while adapting                          than the base model

  Reduce drift from an    `--distill`             Adds a penalty for
  existing model                                  changing its previous
                                                  predictions

  Reduce forgetting with  Mix old data into new   Rehearses old behavior
  old and new subjects    data (replay)           during training

  Store changing personal SQLite facts, if        Updates facts without
  or project facts        enabled                 retraining weights

  Inspect model behavior  `--analyze`             Runs the hidden-unit
                                                  ablation analysis

  Check correctness after `--selftest`            Runs consistency and
  a build                                         gradient checks
  -----------------------------------------------------------------------

These methods solve different problems. They are not interchangeable:

-   **Replay** gives the model examples of old material again.
-   **Freezing** prevents selected existing weights from changing.
-   **LoRA** learns a separate, small correction to a frozen model.
-   **Distillation** encourages the new model to retain the old model's
    output behavior.
-   **Curriculum** controls the order in which training material is
    introduced.
-   **Facts** provide selected external information at inference time.

A good first experiment uses none of the advanced methods. Establish a
baseline before adding them.

------------------------------------------------------------------------

## 3. Build and verify

Run commands from the repository root.

### Standard CPU build

``` bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The executable is written to `bin/stacked_gpt`, not `build/stacked_gpt`.

Use a Release build for actual training. A Debug build without
optimization can be dramatically slower.

### Optional SQLite build

The default build has database support disabled. To enable SQLite-backed
features:

``` bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_DB=ON
cmake --build build
```

The SQLite development libraries are required; the repository's current
HOWTO identifies `libsqlite3-dev` and `libzstd-dev` for this build.

### Run the self-test

``` bash
./bin/stacked_gpt --selftest
```

The double-precision test executable is also built:

``` bash
./bin/stacked_gpt_selftest --selftest
```

A successful run should finish with:

``` text
SELFTEST PASSED
```

Run the self-test after changing code or building a new executable. If
it fails, investigate before trusting training results.

### Protect long-running jobs

Every build directory writes its programs to the same `bin/` folder, so building "somewhere else" still replaces `bin/stacked_gpt`. Before a long run, copy the program and start the job from the copy:

```bash
cp bin/stacked_gpt /tmp/stacked_gpt_run
/tmp/stacked_gpt_run --data data/child_farm.txt --stages 2 --steps 300
```

Later builds can then not disturb the running job.

## 3A. Your first run, step by step

This walkthrough checks that everything works. The model it makes is tiny and will talk nonsense, which is expected. Run the commands from the repository root.

**Step 1. Build.**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

**Step 2. Test.** `./bin/stacked_gpt --selftest` should end with `SELFTEST PASSED`. Stop here if it does not.

**Step 3. Train a tiny model.**

```bash
mkdir -p models
./bin/stacked_gpt --data data/child_farm.txt --answer-only \
  --embd 32 --heads 2 --seq 64 --vocab 300 --batch 4 \
  --stages 2,4 --steps 100,100 --init copy --save models/tiny.bin
```

**Step 4. Watch the output.** The lines below come from the HOWTO's recorded run of these settings on a smaller file (`farm_small.txt`), so your numbers will differ.

```text
[d2] step 1/100   loss 5.7073 (conf 0.3%, acc 3.0%)    val 5.7066
[d2] step 51/100  loss 4.0810 (conf 1.7%, acc 9.5%)    val 4.1101
[d2] step 100/100 loss 3.7939 (conf 2.3%, acc 18.8%)   val 3.8185
```

The loss falls, so the model is learning. A first loss near 5.7 is what pure guessing among 300 tokens gives, because -ln(1/300) is about 5.7.

**Step 5. Try it.**

```bash
./bin/stacked_gpt --load models/tiny.bin --talk
```

Press Ctrl-D to quit. Broken words after 200 steps do not mean the program is broken. For useful replies you need more data, a larger model and much more training (see recipe 13C).

## 4. The important concepts

![Pipeline from text to next token](docs/images/manual/pipeline.svg)

*The whole model in one picture. The settings below control the size of these boxes.*

Before changing model settings, it helps to understand what they
control.

### Tokens and vocabulary

The model does not read words directly. Text is converted into token
IDs.

-   A vocabulary of `256` uses the byte-level base vocabulary.
-   A vocabulary above `256` allows the tokenizer to learn additional
    BPE merge tokens from the training text.
-   A larger vocabulary can represent common sequences with fewer
    tokens.
-   A larger vocabulary also increases embedding-related model
    parameters and is not automatically better.

The tokenizer is learned from the first training text for a new model.
The vocabulary size is part of the model's structure; do not treat it as
a casual setting to change when loading an existing model.

**Use a larger vocabulary when:** your corpus is large enough and
contains recurring words or subword patterns that benefit from merges.

**Keep it smaller when:** you are experimenting with a small corpus,
want a compact model, or do not yet have enough data to justify a larger
vocabulary.

**Avoid:** choosing a huge vocabulary simply because a larger number
sounds more capable. Rare tokens consume vocabulary capacity without
necessarily helping the model.

![BPE merging letters into larger tokens](docs/images/manual/bpe_merges.svg)

*Merging lets the same text fit in fewer tokens.*

### Context length (`--seq`)

Context length is the maximum number of tokens the model can consider in
one sequence.

A longer context can help with:

-   Longer conversations.
-   Longer passages.
-   References to information mentioned earlier.
-   Training examples that need more surrounding text.

But it also increases memory and computation requirements. Attention can
become especially expensive as the context grows.

**Use a short context** for short examples, small experiments, and
constrained hardware.

**Use a longer context** when the task genuinely needs longer passages
or several dialogue turns.

**Do not increase it just to improve answer quality.** If the model has
not learned useful relationships in its data, a longer context does not
create that knowledge.

The maximum documented context length is 4096 tokens.

### Model width (`--embd`)

Width controls the size of the model's internal representation. A wider
model has more capacity to represent patterns, but uses more parameters
and computation.

**Increase width when:** the data and training process are already
sound, and a smaller model appears capacity-limited.

**Keep width modest when:** learning the pipeline, working with a small
corpus, or training on limited CPU resources.

A wider model is not a substitute for clean, relevant data or enough
training.

### How big will my model be?

As a rough estimate, the parameter count is about `12 × layers × width²` plus `vocabulary × width` for the embedding table. It leaves out smaller items, so use the count the program prints at start-up as the real figure.

| Width | Layers | Vocabulary | Rough size |
|---:|---:|---:|---:|
| 32 | 4 | 300 | 0.06 million |
| 64 | 4 | 512 | 0.23 million |
| 128 | 6 | 1024 | 1.3 million |
| 128 | 10 | 1024 | 2.1 million |

The output layer is not counted separately because it reuses ("ties") the embedding table. Doubling the width makes the layers about four times bigger. Doubling the layer count only doubles them.

### Attention heads (`--heads`)

Attention heads let the model process different relationships between
tokens in parallel.

The width must divide evenly by the number of heads, and the resulting
head dimension (`embd / heads`) must be even.

For example:

``` text
--embd 128 --heads 4
```

gives a head dimension of 32.

**Choose a head count that satisfies the shape constraints.** More heads
are not automatically better; they divide the same overall width into
smaller head dimensions.

### Layers / depth

Layers are repeated transformer blocks. More layers provide more
processing depth, but also increase compute and parameter count.

This project supports progressive stacking: a model can train with a
smaller active depth and later activate additional layers.

**Use more depth when:** your data, width, and training budget support
it and experiments show that extra depth helps.

**Start shallow when:** testing a new corpus or verifying that the model
can learn the task at all.

------------------------------------------------------------------------

## 5. Choosing a model size

There is no universal best configuration. A useful starting point is to
choose a configuration that trains quickly enough to let you run several
experiments.

Example small experiment:

``` bash
./bin/stacked_gpt \
  --data data/child_farm.txt \
  --answer-only \
  --embd 32 --heads 2 --seq 64 --vocab 300 \
  --batch 4 \
  --stages 2,4 --steps 100,100 \
  --init copy \
  --save models/experiment.bin
```

This is a mechanics test, not a promise of good conversation quality.

A more capable experiment can use a wider model, longer context, larger
vocabulary, more training steps, and more data. Increase these
deliberately and monitor memory use and validation behavior.

### A practical tuning order

1.  Verify the build and self-test.
2.  Verify that the corpus is clean and in the intended format.
3.  Choose a context length that fits the examples.
4.  Choose width and heads that satisfy the shape constraints.
5.  Choose a vocabulary appropriate to the corpus.
6.  Establish a baseline training run.
7.  Change one major setting and compare results.
8.  Use a held-out validation set and task-specific tests.

This order helps identify whether a change actually helped.

------------------------------------------------------------------------

## 6. Choosing and preparing data

Think of the data as the model's whole world. It can only pick up words, facts and habits that appear there. Before training, open the file and check that:

- every question is followed by the kind of answer you want;
- the labels are spelled the same way everywhere (`User:` and `Assistant:`);
- there are several phrasings of each question, not one repeated;
- leftover page headers, menus and markup have been removed.

The model learns patterns from the text it receives. Data quality and
format matter as much as many model settings.

### `--data FILE`

Use `--data` to train from a text file.

``` bash
./bin/stacked_gpt --data data/child_farm.txt --stages 2 --steps 300
```

The file should contain the kind of text you want the model to learn. If
you want conversation behavior, use consistent conversation formatting.

### `--data FOLDER`

A folder can contain supported document types:

-   `.doc`
-   `.rtf`
-   `.htm`
-   `.txt`
-   `.cha`

The program converts supported files in memory during loading.

Use a folder when you want to train from a collection of documents
without manually combining them first.

### Convert documents into text

For a reusable cleaned corpus:

``` bash
./bin/stacked_gpt --convert "/path/to/docs" corpus_txt \
  --combine corpus.txt
```

Related options:

  ---------------------------------------------------------------------------
  Option                What it changes   Use it when       Avoid / caution
  --------------------- ----------------- ----------------- -----------------
  `--convert SRC DST`   Converts          You want          It is a
                        supported         inspectable,      conversion
                        documents into    reusable text     operation, not a
                        text files        output            training run

  `--combine FILE`      Writes a shuffled You want one file Keep source files
                        combined training for training      if you need to
                        file during                         trace errors
                        conversion                          

  `--min-chars N`       Skips documents   Tiny fragments,   Do not set it so
                        shorter than N    navigation pages, high that useful
                        characters;       or empty-like     short examples
                        default 200       documents are     disappear
                                          polluting the     
                                          corpus            

  `--boiler N`          Removes lines     Repeated headers, Repeated text can
                        found in N or     footers, and      sometimes be
                        more documents;   boilerplate are   meaningful;
                        default 20; `0`   common            inspect output
                        keeps all                           
  ---------------------------------------------------------------------------

### Conversation data

For conversation training, examples generally use:

``` text
User: What does a cow say?
Assistant: A cow says moo.

User: What do chickens lay?
Assistant: Chickens lay eggs.
```

The model is a next-token predictor. It does not inherently know which
speaker is the user or assistant. It learns the pattern because the
labels appear in the training text.

Use `--talk` only when the model has been trained on a compatible
`User:` / `Assistant:` format.

### `--answer-only`

This option applies loss only to assistant replies in the recognized
dialogue layout.

**Use it when:** - The user side is context or instruction. - You want
the model to learn the assistant's response behavior. - You do not want
to spend training capacity predicting the user's words.

**Do not use it when:** - Your corpus is ordinary prose without the
expected dialogue structure. - You intend to train the model to continue
all text, including both sides of a transcript.

The mask does not magically identify arbitrary speakers. Make sure your
data uses the expected labels.

![Input tokens, targets and the answer-only mask](docs/images/manual/targets_mask.svg)

*Real tokens may be smaller than whole words.*

### `--reverse-roles`

For CHILDES `.cha` transcripts, the default role mapping is parent =
`User`, child = `Assistant`.

Use `--reverse-roles` when you want the child to become the user side
and the parent to become the assistant side.

Do not enable it without checking the intended speaker mapping.
Reversing roles changes what the model is trained to predict.

------------------------------------------------------------------------

## 7. Training options, explained

A **step** is one small correction: read a few examples, measure the mistakes, adjust the weights. Training is thousands of these. The options below decide how many steps, how large each correction is, and which weights may change.

### 7.1 Training stages: `--stages` and `--steps`

![Progressive stacking: adding depth to a trained model](docs/images/stacking.svg)

``` bash
--stages 2,4,8 --steps 300,300,600
```

`--stages` lists the active layer count for each training stage.
`--steps` gives the number of optimizer steps for each stage. The lists
must have the same number of entries, and stages cannot shrink.

**Why use stages?** A smaller active network can learn basic structure
before the model grows. This is one way to experiment with progressive
stacking.

**When to use it:** - You want to study progressive model growth. - You
want to allocate different training budgets to different depths. - You
want to compare staged training with training at full depth from the
beginning.

**When not to use it:** - You want the simplest baseline. - You are
using a timed run: `--hours` is intended for one stage, because the time
applies to every stage. - You have no reason to change depth during
training.

For a simple baseline, use one stage:

``` bash
--stages 6 --steps 1000
```

### 7.2 `--init copy`

When new layers are added, this option copies trained layer weights into
the new layers.

**Use it when:** you want new layers to begin with a copy of the already
trained layers.

**Leave it off when:** you want the project's default no-op
initialization for added layers.

The choice affects how the deeper model begins its training stage. It
does not change the number of layers.

### 7.3 `--freeze-layers`

![How layer freezing works during growth](docs/images/freeze_layers.svg)

When a stage adds layers, this option freezes the existing layers and
embedding so only the newly added layers train.

Example:

``` bash
--stages 6,8 --steps 500,500 --freeze-layers
```

The second stage adds two layers. With freezing enabled, those new
layers train while the earlier layers and embedding remain fixed.
The final normalization also keeps training.

**Use it when:** you want to add depth while preserving the weights
already learned by the existing layers.

**Do not expect it to help when:** no stage adds layers. It has no
effect in a stage that does not grow the model.

**Important distinction:** freezing old layers is not the same as LoRA.
Freezing trains newly added model layers; LoRA trains small adapter
matrices attached to selected existing weight matrices.

The older alias `--freeze-old` is also accepted.

### 7.4 `--batch` and `--accum`

  -----------------------------------------------------------------------
  Option                              Meaning
  ----------------------------------- -----------------------------------
  `--batch N`                         Number of sequences in a batch;
                                      default 8

  `--accum N`                         Number of gradient-accumulation
                                      micro-batches; default 1
  -----------------------------------------------------------------------

The effective batch size is:

``` text
effective batch = batch × accumulation
```

For example:

``` bash
--batch 4 --accum 4
```

gives an effective batch of 16 sequences.

**Increase batch size when:** memory permits and you want more examples
contributing to each optimizer update.

**Use gradient accumulation when:** the desired effective batch is too
large to fit in memory as one batch.

**Keep them small when:** testing, debugging, or working with limited
memory.

A larger effective batch is not automatically better. It changes the
optimization behavior and may require learning-rate tuning.

### 7.5 `--lr`

Learning rate controls the size of optimizer updates.

Default:

``` bash
--lr 3e-3
```

The documented schedule includes a 50-step warm-up followed by cosine
decay toward approximately 10% of the starting learning rate.

![Learning rate schedule](docs/images/manual/lr_schedule.svg)

*With the default 3e-3, the rate halfway through the curve is 1.65e-3 and it ends near 3e-4.*

**Too high:** training can become unstable or fail to improve.

**Too low:** training may progress very slowly.

**Use a lower rate when:** continuing a trained model, making delicate
adaptations, or observing unstable updates.

**Use the default as a starting point for a fresh-model baseline**, then
compare validation results rather than guessing.

### 7.6 `--hours`

Example:

``` bash
--stages 6 --steps 1 --hours 2
```

This runs training for a specified duration, which may be fractional. It
makes repeated passes over the data until the time expires.

Important behavior:

-   `--hours` takes precedence over the step count.
-   You must still supply a matching `--steps` list.
-   Use one stage for a timed run.
-   The learning-rate schedule follows elapsed time.
-   A final checkpoint is written when the time limit is reached.

Use this when you have a fixed time budget. Use step-based training when
you want a fixed number of optimizer updates.

### 7.7 `--optim adam` and `--optim muon`

  -----------------------------------------------------------------------
  Optimizer               What it does            When to try it
  ----------------------- ----------------------- -----------------------
  `adam`                  AdamW for all weights   Baseline,
                                                  general-purpose
                                                  training

  `muon`                  Muon for hidden weight  Controlled optimizer
                          matrices and AdamW for  experiments
                          the remaining weights   
  -----------------------------------------------------------------------

AdamW is the default and the sensible baseline.

Try Muon when you want to compare optimization behavior on the same
model and data. Do not assume it is better for every model or corpus.

The optimizer is saved in the model file. A loaded model keeps its
optimizer unless you explicitly pass `--optim`.

### 7.8 `--layer-decay`

This reduces the learning rate for lower layers relative to the layer
above them.

-   `1` disables layer-wise decay.
-   Values around `0.7` to `0.9` are suggested as typical experiments.

**Use it when:** you want lower layers to change more slowly than upper
layers during continued training.

**Avoid it initially:** when establishing a baseline. It adds another
variable to tune.

### 7.9 `--checkpoint`

Example:

``` bash
--checkpoint 1000 --save models/model.bin
```

Saves the model every N optimizer steps.

Use checkpoints for long runs, jobs on machines that may restart, and
experiments where losing progress would be expensive.

A checkpoint is not a substitute for a final backup. Keep a separate
copy of any model you cannot afford to overwrite.

### 7.10 `--val-frac` and `--val-batches`

  -----------------------------------------------------------------------
  Option                              Meaning
  ----------------------------------- -----------------------------------
  `--val-frac F`                      Fraction of tokens held out for
                                      validation; default 0.01

  `--val-batches N`                   Number of batches used for a
                                      validation check; default 4; `0`
                                      disables validation checks
  -----------------------------------------------------------------------

Validation estimates performance on held-out text. It is more useful for
judging generalization than training loss alone.

**Use validation for almost every meaningful experiment.**

Do not set the validation fraction so high that too little data remains
for training. Also make sure the held-out text represents the task you
care about.

### 7.11 `--start-frac`

Use this when resuming a run that was stopped after part of its cosine
learning-rate schedule.

If the old log says:

``` text
sched 56.8%
```

resume with:

``` bash
--start-frac 0.568
```

Keep the original `--lr` value if you intend to continue the same
schedule.

**Why it matters:** without this option, a resumed run starts its
learning-rate schedule at the top again. That can produce an
unexpectedly large update late in training.

Use `0` for a normal new schedule. The allowed range is 0 to less than
1.

### 7.12 `--mixed-act`

Uses six activation functions across hidden units instead of using GELU
throughout.

**Use it when:** experimenting with activation diversity and measuring
whether it helps a particular task.

**Do not use it as a default performance switch.** It is an experimental
architecture choice. Compare it against a normal GELU model using the
same data and training budget.

### 7.13 `--dense`, `--window`, `--stride`, and `--sink`

The default sparse-attention pattern combines:

-   A local window of recent tokens.
-   A small number of initial tokens kept visible as attention sinks.
-   Periodic earlier tokens selected by a stride.

Defaults documented by the project:

``` text
window = 32
stride = 8
sink = 2
```

  -----------------------------------------------------------------------
  Setting           What it controls  Use it when       Trade-off
  ----------------- ----------------- ----------------- -----------------
  `--window N`      Number of recent  Nearby context is Smaller windows
                    tokens attended   most important    reduce access to
                    to                                  older local
                                                        context

  `--stride N`      Spacing between   You want sparse   Larger stride
                    periodically      access to more    means fewer older
                    selected older    distant context   positions are
                    tokens                              selected

  `--sink N`        Number of initial Early prompt      More sink tokens
                    tokens retained   information       add attention
                                      should remain     positions
                                      accessible        

  `--dense`         Full attention;   You need every    More computation
                    equivalent to     position in the   and memory as
                    `--window 0`      context to be     context grows
                                      visible           
  -----------------------------------------------------------------------

**Choose sparse attention when:** you want to reduce attention work and
can accept a structured subset of context.

**Choose dense attention when:** full access to the context is more
important than the extra cost, and the context length is manageable.

Do not assume sparse attention is always faster for every configuration
or that dense attention always produces better answers. Measure the
actual workload.

![Sparse attention pattern](docs/images/manual/sparse_attention.svg)

*Position 64 with window 32, stride 8 and sink 2. It shows the idea; exact edge positions are set in `src/sparse_attention.c`.*

### 7.14 `--distill`

![Self-distillation keeps the new model near its starting behavior](docs/images/distill.svg)

Self-distillation keeps a continuing model closer to its own predictions
from the beginning of the new training run.

``` bash
--load models/old.bin --data data/new_topic.txt --distill 0.5
```

The program snapshots the starting model as a frozen teacher. The
training objective includes a KL-divergence penalty weighted by the
supplied value.

**Use it when:** - Continuing from a model that already knows useful
material. - New training is likely to change previous behavior. - You
want to experiment with retaining old output behavior.

**Do not use it when:** - Training a brand-new random model. A random
teacher has no useful behavior to preserve. - You need the model to
freely correct large amounts of old incorrect behavior without
considering the trade-off.

A larger value preserves old behavior more strongly but can make new
learning harder. It adds computation and an extra copy of the weights.
The project documentation reports roughly 30% extra time as a practical
estimate, not a guarantee.

Combine distillation with replay when possible. Distillation can
preserve old predictions even when those predictions are wrong.

### 7.15 `--curriculum` and `--curriculum-ramp`

![Curriculum tiers are introduced over the training run](docs/images/curriculum.svg)

Curriculum training introduces data tiers from simpler to more complex.

Example:

``` bash
--curriculum simple.txt,medium.txt,advanced.txt
```

This replaces `--data`; it is not an additional data source.

#### How tiers work

A **tier** is one text file holding material of one difficulty level. You list the files from simplest to hardest. Think of school grades, except that the earlier grades are never dropped.

For example:

| Tier | What it might contain | Example reply |
|---|---|---|
| 1 | Names, animals, colours, counting | "A cow says moo." |
| 2 | Full sentences and addition | "Two hens and one more hen make three hens." |
| 3 | Stories, subtraction, explanations | "We had five eggs and used two, so three are left." |

**When each tier opens.** With `K` tiers, numbering them from 0, tier `k` opens at `ramp × k / K` of the run. With 3 tiers and the default ramp of 0.6:

| Tier in the log and file list | Opens at | In a 2-hour run | In a 1000-step run |
|---|---:|---:|---:|
| First | 0% | start | step 0 |
| Second | 20% | 24 minutes | step 200 |
| Third | 40% | 48 minutes | step 400 |

A larger ramp opens them later. With `--curriculum-ramp 0.9`, they open at 0%, 30% and 60%.

**How the open tiers are mixed.** Each time the program picks training text, it first chooses an open tier, then a random window inside that tier. The newest open tier is twice as likely to be chosen as each older one.

![Share of picks from each tier](docs/images/manual/tier_mix.svg)

Over the whole run that works out to about 42% from the first tier, 28% from the second and 30% from the third. These are expected shares, so a real run will vary a little.

**What you see in the log.** `tiers 1/3` means one of three tiers is open, then `2/3` and `3/3`.

**Things to watch.**

- Validation text comes from the end of the last tier, so `val` looks poor until that tier opens.
- A tier shorter than one context window is skipped. Aim for at least a few thousand tokens in each.
- When resuming with `--start-frac`, the same tiers are open as at that point in the original run.

The default ramp is `0.6`, meaning the tiers are introduced over the
first 60% of the schedule. Earlier tiers remain available after later
tiers open, and the newest tier is sampled more heavily.

**Use it when:** - You have a meaningful progression from foundational
examples to more difficult examples. - You want to test whether learning
simpler patterns first helps a small model. - Your tiers are large
enough to provide useful training examples.

**Do not use it when:** - You have no principled way to order the
data. - Your tiers are tiny or differ only by arbitrary file order. -
You are trying to solve a data-quality problem by rearranging bad data.

The helper script can create tiers:

``` bash
python3 tools/make_curriculum.py input.txt 3 data/tier
```

This produces tier files with numbered suffixes. The helper uses a crude
difficulty estimate based on reply length and conversation turns.
Hand-built tiers may be better when you understand the task.

The project documentation notes that whether curriculum training beats
ordinary shuffled training has not been established for every target
task. Test it rather than assuming it wins.

`--curriculum-ramp F` changes the fraction of the run over which tiers
are introduced.

### 7.16 `--lora-r`, `--lora-alpha`, `--lora-load`, and `--lora-save`

![LoRA adds a small trainable correction alongside frozen base weights](docs/images/lora.svg)

LoRA adapts a trained model using small low-rank matrices while the
original model weights remain frozen.

Example:

``` bash
./bin/stacked_gpt \
  --load models/base.bin \
  --data data/new_topic.txt \
  --answer-only \
  --stages 6 --steps 1500 \
  --lr 1e-3 \
  --lora-r 8 \
  --lora-save models/new_topic.lora \
  --save models/new_topic_merged.bin
```

  -----------------------------------------------------------------------
  Option                              Meaning
  ----------------------------------- -----------------------------------
  `--lora-r N`                        Adapter rank; the project suggests
                                      trying 4--16

  `--lora-alpha F`                    Adapter strength; scale is alpha
                                      divided by rank; default is 2 ×
                                      rank

  `--lora-load FILE`                  Load an existing adapter and
                                      continue training it

  `--lora-save FILE`                  Save the adapter separately after
                                      training
  -----------------------------------------------------------------------

**Use LoRA when:** - You already have a trained base model. - You want
to adapt it without changing its original weights. - You want a small
adapter file that can be kept separately. - You want to compare several
specializations against the same base model.

**Do not use LoRA when:** - Training from scratch. - You expect the
adapter to replace the need for useful training data. - You need every
part of the model, including embeddings and normalization parameters, to
be trainable.

![Which weights get LoRA adapters](docs/images/lora_where.svg)

The base model must match the one used to create an adapter. Loading an
adapter against a different base model is not a valid continuation.

The adapter is scaled as:

``` text
W = W0 + (alpha / rank) × B × A
```

The implementation trains selected large matrices; the embedding, layer
norms, and biases remain frozen. Saving the merged model writes a normal
model file, while the `.lora` file preserves the adapter separately.

------------------------------------------------------------------------

## 8. Avoiding forgetting when continuing training

When a model learns new material, it can lose some behavior learned
earlier. This is commonly called catastrophic forgetting.

There is no single perfect solution. Choose a method based on what you
need to preserve.

  -------------------------------------------------------------------------
  Method              What it does      Best reason to    Main limitation
                                        use it            
  ------------------- ----------------- ----------------- -----------------
  Replay              Mix old examples  Preserve behavior Requires
                      into new training through practice  representative
                                                          old data

  `--freeze-layers`   Keeps old layers  Protect existing  Only helps in
                      and embedding     weights during    stages that add
                      fixed while new   growth            layers
                      layers are added                    

  LoRA                Trains adapters   Keep the original Limited trainable
                      while base        model intact      capacity;
                      weights stay                        requires a
                      frozen                              trained base

  `--distill`         Penalizes changes Preserve old      Can resist useful
                      from the starting output behavior   corrections
                      model's                             
                      predictions                         
  -------------------------------------------------------------------------

### Recommended order

1.  Keep a backup of the original model.
2.  Mix representative old examples into the new training corpus.
3.  Run a baseline continuation.
4.  Measure retention using `tools/retention_test.py`.
5.  If forgetting is significant, compare freezing, LoRA, and
    distillation in separate experiments.
6.  Compare both old-task retention and new-task learning.

Example retention test:

``` bash
python3 tools/retention_test.py old.bin new.bin
```

A method that preserves every old answer but fails to learn the new
topic is not a successful adaptation. Measure both sides of the
trade-off.

------------------------------------------------------------------------

## 9. Using a trained model

Loading a model does not change the file. It only changes if you train (or use `/teach`) and then save.

### Save a model: `--save`

``` bash
--save models/my_model.bin
```

Writes the model after training. Use a new filename for important
experiments so you do not overwrite the only working copy.

### Load a model: `--load`

``` bash
./bin/stacked_gpt --load models/my_model.bin
```

Loading alone loads the model without further training.

To continue training, provide training data and the required stage/step
settings.

**Important:** model-shape options such as `--embd`, `--heads`, `--seq`,
and `--vocab` are used when creating a new model. They are ignored when
loading an existing model. A loaded model retains its stored structure.

### Conversation mode: `--talk`

``` bash
./bin/stacked_gpt --load models/my_model.bin --talk
```

Each input becomes a `User:` turn, and the model generates an
`Assistant:` response. Earlier turns remain in the conversation until
they are dropped to fit the context window.

Use this when the model was trained on the same dialogue structure.

### Completion mode: `--complete`

``` bash
./bin/stacked_gpt --load models/my_model.bin --complete
```

Each input is a fresh text prompt that the model continues. It is not a
conversation loop and does not retain conversation history between
lines.

Use completion when you want raw text continuation rather than dialogue.

The older alias `--chat` is accepted.

### `--temp`

Temperature controls sampling randomness.

  Temperature                    Typical effect
  ------------------------------ ---------------------------------------------
  Lower (for example 0.2--0.5)   More conservative, repeatable choices
  Default (0.8)                  Middle ground
  Higher                         More variety, but more unpredictable output

Lower temperature does not make the model more knowledgeable or correct.
It only changes how it samples from its predicted token distribution.

Use lower values for stable demonstrations and higher values when
exploring possible continuations.

![Effect of temperature on probabilities](docs/images/manual/temperature.svg)

*Low temperature almost always picks the top token. High temperature gives the others a real chance.*

### `--len`

Controls the maximum number of tokens generated per reply. The
documented default is 200.

Use a shorter limit for concise answers and a longer limit when the task
needs more output. A larger limit does not guarantee a coherent long
answer.

### `--analyze`

``` bash
./bin/stacked_gpt --load models/my_model.bin \
  --data training.txt --analyze
```

Runs ablation analysis of hidden units. It needs the training data used
by the model. `--eval-seqs N` controls the number of evaluation
sequences; the documented default is 4.

Use this for investigation and experiments, not ordinary training or
chatting.

------------------------------------------------------------------------

## 10. The interactive TUI

Start the text interface:

``` bash
./bin/stacked_gpt --tui
```

You can also run a script of commands first:

``` bash
./bin/stacked_gpt --tui --script sessions/train_dtsearch.txt
```

The TUI prompt shows the current mode and model. An asterisk (`*`)
indicates unsaved changes.

### Essential commands

  -----------------------------------------------------------------------
  Command                             Purpose
  ----------------------------------- -----------------------------------
  `/help` or `/?`                     Show commands

  `/status`                           Show model shape, optimizer,
                                      tokenization, mode, and settings

  `/new [key=value ...]`              Create a fresh model

  `/load FILE`                        Load a model file

  `/save [FILE]`                      Save the current model

  `/train [FILE or folder] [hours]`   Train now

  `/talk`                             Start conversation mode

  `/complete`                         Start text-completion mode

  `/reset`                            Clear the current conversation
                                      history

  `/grow N [copy]`                    Add N layers

  `/layers`                           Show the layer count

  `/optim [adam\|muon]`               Show or change optimizer

  `/replay FILE`                      Load old training text for
                                      rehearsal during teaching

  `/teach ...`                        Train on a corrected answer or a
                                      question/answer pair

  `/curriculum FILE...`               Load curriculum tiers

  `/distill VALUE\|off`               Enable or disable self-distillation

  `/lora ...`                         Manage LoRA adapters

  `/fact ...`                         Manage facts when database support
                                      is enabled

  `/quit` or `/exit`                  Exit; warns about unsaved changes
  -----------------------------------------------------------------------

### Create a model

``` text
/new layers=4 embd=64 heads=4 seq=64 vocab=512
```

The available shape keys follow the command-line model settings. The TUI
documentation gives an approximate model-size limit of 50 million
parameters.

### Change training settings

Use `/set`:

``` text
/set steps 500
/set lr 0.001
/set batch 8
/set temp 0.5
/set len 120
```

Other documented setting names include:

-   `layerdecay`
-   `checkpoint`
-   `val`
-   `valbatches`
-   `answeronly`
-   `reverse`
-   `startfrac`
-   `curramp`

Set `answeronly` and `reverse` before training.

### Teach a correction

If the last answer was wrong:

``` text
/teach A cow says moo.
```

Or teach a new question/answer pair:

``` text
/teach What does a cow say? | A cow says moo.
```

This changes the model's weights; it is not merely a correction to the
current chat transcript.

Use `/replay FILE` before teaching when you want the teaching process to
rehearse on original training text and reduce forgetting.

After teaching, test the answer again and save:

``` text
/save models/my_model.bin
```

Teaching one example is not a substitute for a broad, representative
training set. Test alternate wording and unrelated old topics.

### TUI-specific LoRA commands

``` text
/lora 8
/lora save topic.lora
/lora load topic.lora
/lora merge
/lora off
```

-   `/lora 8` enables rank-8 adapters.
-   `/lora save FILE` saves the adapter.
-   `/lora load FILE` loads an adapter.
-   `/lora merge` merges adapter changes into the base weights.
-   `/lora off` discards the active adapter and restores the base
    weights.

Save after merging if you want the merged result to persist.

------------------------------------------------------------------------

## 11. Optional SQLite features

Database support is disabled in the default build. Build with
`-DUSE_DB=ON` to enable the database-related features.

The database can store models and facts and can support ingestion and
database-backed training workflows.

Documented command-line options include:

  Option                    Purpose
  ------------------------- -----------------------------------------
  `--db FILE`               Select the SQLite database file
  `--ingest FILES...`       Ingest files
  `--db-stats`              Show database statistics
  `--db-export FILE`        Export database content
  `--use-db`                Train on text stored in the database
  `--zstd-level 1..22`      Configure compression level; default 10
  `--fact key=value`        Store a fact
  `--fact-del KEY`          Delete a fact
  `--facts-list`            List facts
  `--facts-show QUESTION`   Preview which facts match a question

Database options require `--db`.

### Facts: retrieval instead of memorization

![Fact retrieval adds matching structured information to the prompt](docs/images/facts.svg)

Facts are stored separately from model weights. At conversation time,
matching facts can be inserted into the prompt:

``` text
Facts: name=Mia; age=seven
User: What is your name?
Assistant:
```

The model must be trained to work with this `Facts:` format. Enabling
facts for a model that has never seen this prompt structure can confuse
it.

**Use facts when:** - A value changes frequently. - You need a simple
way to update a name, age, location, or other known field. - You want
selected structured information supplied at inference time without
retraining.

**Do not use facts as:** - A replacement for training a language
model. - A general semantic search engine. - A guarantee that the model
will use every supplied fact correctly.

The current matching system uses simple keyword rules. It can select
irrelevant facts or miss relevant ones. Test matches with `--facts-show`
or the TUI `/fact test` command.

Example:

``` bash
./bin/stacked_gpt --db models.db \
  --fact name=Mia \
  --fact teacher="Mr. Davis" \
  --facts-list
```

To use facts during a conversation:

``` bash
./bin/stacked_gpt --db models.db \
  --load models/my_model.bin --talk --facts
```

The model should have been trained on examples containing the `Facts:`
prompt format.

TUI commands include:

``` text
/fact set name Mia
/fact set teacher Mr. Davis
/fact list
/fact test What is your name?
/fact on
/fact off
/fact del teacher
/fact clear
```

Facts are limited by the implementation's matching rules and prompt
budget. The current HOWTO documents up to six matching facts and 240
bytes.

------------------------------------------------------------------------

## 12. Understanding training output

![The training loop and where each mechanism fits](docs/images/training_step.svg)

A training log line may look like this:

``` text
[d6] step 3351 (1:08:11 elapsed, 0:51:49 left) sched 56.8% \
lr 1.37e-03 loss 0.0530 (conf 94.8%, acc 97.1%) \
val 0.0636 (conf 93.8%) gnorm 1.21 (max 1.9, clipped 70%)
```

  -----------------------------------------------------------------------
  Field                   Meaning                 What to watch
  ----------------------- ----------------------- -----------------------
  `[d6]`                  Active model depth      Confirms which stage is
                                                  training

  `step`                  Optimizer-step progress Confirms the run is
                                                  advancing

  `elapsed`, `left`       Timed-run progress      Useful for time
                                                  budgeting

  `sched`                 Position on the         Use this value to
                          learning-rate schedule  resume with
                                                  `--start-frac`

  `lr`                    Current learning rate   Should follow the
                                                  schedule

  `loss`                  Training negative       Usually trends down,
                          log-likelihood          but individual batches
                                                  are noisy

  `conf`                  `100 × exp(-loss)`      A transformed view of
                                                  average correct-token
                                                  probability

  `acc`                   Fraction of top         Strict and often lower
                          predictions that match  than confidence
                          the target              

  `val`                   Loss on held-out data   Important for detecting
                                                  overfitting

  `kl`                    Teacher/student         Shows drift from the
                          divergence when         teacher
                          distilling              

  `tiers`                 Number of curriculum    Confirms curriculum
                          tiers unlocked          progression

  `gnorm`                 Gradient norm before    Helps identify large
                          clipping                gradients

  `clipped`               Fraction of steps where Frequent clipping may
                          gradient clipping       warrant investigation
                          occurred                
  -----------------------------------------------------------------------

### Training loss versus validation loss

Training loss measures performance on examples used for learning.
Validation loss measures performance on held-out examples.

-   If training loss improves but validation loss worsens, the model may
    be overfitting.
-   If both remain high, the model may need better data, more training,
    a suitable configuration, or a corrected pipeline.
-   If both improve, that is encouraging, but still test actual task
    behavior.

`conf` is a mathematical transformation of loss; it is not a calibrated
guarantee that the model's answer is correct.

For open-ended language, multiple next tokens may be reasonable.
Therefore, top-1 accuracy and confidence need not reach 100%.

![Training and validation loss curves](docs/images/manual/overfitting.svg)

*If only the training line keeps falling, add more varied data or stop earlier.*

**Turning loss into something you can picture**

| Loss | `conf` = 100 × exp(-loss) |
|---:|---:|
| 5.70 | 0.3% |
| 2.30 | 10% |
| 0.69 | 50% |
| 0.10 | 90% |
| 0.05 | 95% |

### Resuming a run

1.  Find the latest `sched` percentage in the old log or checkpoint
    message.
2.  Divide the percentage by 100.
3.  Load the checkpoint.
4.  Keep the same base learning rate if continuing the same schedule.
5.  Supply the corresponding `--start-frac`.

Example:

``` text
sched 49.3%
```

Use:

``` bash
--start-frac 0.493
```

Make a backup before resuming over the same output file.

------------------------------------------------------------------------

## 13. Common recipes

### A. Run a quick baseline

``` bash
./bin/stacked_gpt \
  --data data/child_farm.txt \
  --answer-only \
  --embd 32 --heads 2 --seq 64 --vocab 300 \
  --batch 4 \
  --stages 2 --steps 300 \
  --save models/baseline.bin
```

Purpose: verify the data path and training mechanics. Do not judge the
project's full potential from a tiny model or short run.

### B. Train a fresh model with progressive stacking

``` bash
./bin/stacked_gpt \
  --data data/child_farm.txt \
  --answer-only \
  --embd 128 --heads 4 --seq 256 --vocab 1024 \
  --batch 8 \
  --stages 2,4,6 --steps 300,300,600 \
  --init copy \
  --checkpoint 500 \
  --save models/child_progressive.bin
```

Purpose: compare learning at increasing depth. This is a step-based run.

### C. Run for a fixed amount of time

``` bash
./bin/stacked_gpt \
  --data data/child_farm.txt \
  --answer-only \
  --embd 128 --heads 4 --seq 256 --vocab 1024 \
  --batch 8 \
  --stages 6 --steps 1 --hours 2 \
  --checkpoint 1000 \
  --save models/child_timed.bin
```

Purpose: use a fixed time budget. The single stage is intentional;
`--steps 1` is present to match the one stage and is ignored by the
timed run.

### D. Continue a model on new material

``` bash
./bin/stacked_gpt \
  --load models/child_progressive.bin \
  --data data/new_material.txt \
  --answer-only \
  --stages 6 --steps 1000 \
  --lr 1e-3 \
  --checkpoint 500 \
  --save models/child_updated.bin
```

Purpose: continue from existing weights. The model's shape comes from
the saved model, not the new-model shape flags.

### E. Adapt with LoRA

``` bash
./bin/stacked_gpt \
  --load models/child_progressive.bin \
  --data data/new_material.txt \
  --answer-only \
  --stages 6 --steps 1000 \
  --lr 1e-3 \
  --lora-r 8 \
  --lora-save models/new_material.lora \
  --save models/child_lora_merged.bin
```

Purpose: learn an adaptation without updating the original base weights.

### F. Use curriculum learning

``` bash
python3 tools/make_curriculum.py data/child_train_age5.txt 3 data/age5_tier

./bin/stacked_gpt \
  --curriculum data/age5_tier1.txt,data/age5_tier2.txt,data/age5_tier3.txt \
  --answer-only \
  --embd 128 --heads 4 --seq 256 --vocab 1024 \
  --stages 6 --steps 1 --hours 2 \
  --save models/child_curriculum.bin
```

Purpose: introduce simple material first and harder material later.
Inspect the generated tiers before relying on them.

### G. Evaluate retention after training

``` bash
python3 tools/retention_test.py \
  models/old.bin models/new.bin
```

Purpose: compare whether important old behaviors survived. Also test
whether the new model learned the new material; retention alone is not
enough.

### H. Talk to a saved model

``` bash
./bin/stacked_gpt \
  --load models/child_progressive.bin \
  --talk --temp 0.5 --len 120
```

Purpose: interact using the conversation format the model learned.

------------------------------------------------------------------------

## 14. Troubleshooting and mistakes to avoid

### The model produces gibberish

Possible causes:

-   Too few training steps.
-   Too little or unsuitable data.
-   A model that is too small for the task.
-   Incorrect conversation formatting.
-   A vocabulary or context configuration that does not suit the corpus.

Start with a known-good small experiment and verify that loss and
validation behavior make sense.

### The model does not behave like an assistant

Check that the training corpus contains the expected `User:` and
`Assistant:` format. Use `--talk` only for a model trained on that
layout.

### `--answer-only` does not seem to help

Check that the corpus uses the recognized dialogue markers. The option
does not infer arbitrary speaker roles.

### `/fact` or `--fact` says database support is unavailable

Rebuild with:

``` bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_DB=ON
cmake --build build
```

Also verify that the required SQLite and compression development
libraries are installed.

### Facts make answers worse

Facts are off by default for a reason: a model must be trained on the
`Facts:` prompt structure. Check the selected facts with `/fact test` or
`--facts-show`, and verify that the model has seen similar training
examples.

### A resumed run behaves erratically

Check whether the learning-rate schedule restarted at the top. Use
`--start-frac` based on the previous run's `sched` value.

### The model forgets old material

-   Keep a copy of the original model.
-   Add representative old data to the new training corpus.
-   Measure retention with `tools/retention_test.py`.
-   Compare freezing, LoRA, and distillation separately.
-   Do not assume that preserving old weights automatically preserves
    all old behavior if the surrounding model or prompt changes.

### `--lora-r` does not seem useful

LoRA is for adapting an existing trained model, not creating one from
scratch. Confirm that the base model is the same one the adapter was
trained against.

### `--freeze-layers` does nothing

It only has an effect when a stage grows the model. A stage that keeps
the same depth has no newly added layers to train.

### Validation looks bad early in curriculum training

The documented curriculum validation split comes from the end of the
final tier. Early in training, the model may be evaluated on the hardest
tier before it has been unlocked. Interpret early validation values in
that context.

### The executable changes during a long run

A build writes the program to `bin/`. Do not rebuild over the executable
used by a running process, even from another build directory. Run a protected
copy of the program instead.

### The TUI warns about unsaved changes

The `*` marker means the model has changes that have not been saved. Run
`/save` before quitting, loading another model, or creating a new one if
you want to keep those changes.

------------------------------------------------------------------------

## 15. Quick option reference

This section is a compact index. Read the relevant sections above before
using options that affect training behavior.

### Model shape --- new models

  -----------------------------------------------------------------------
  Option                              Default / documented constraint
  ----------------------------------- -----------------------------------
  `--seq N`                           64; maximum documented value 4096

  `--embd N`                          64

  `--heads N`                         4; width must divide by heads and
                                      head dimension must be even

  `--vocab N`                         512; 256 is byte vocabulary, higher
                                      values add learned BPE merges;
                                      maximum 65536

  `--window N`                        32

  `--stride N`                        8

  `--sink N`                          2

  `--dense`                           Off; full attention

  `--mixed-act`                       Off; use mixed activation functions
  -----------------------------------------------------------------------

These shape options apply when creating a new model. Loading a saved
model uses its stored structure.

### Data

  Option                    Default
  ------------------------- ----------------
  `--data FILE_OR_FOLDER`   Synthetic text
  `--convert SRC DST`       ---
  `--combine FILE`          ---
  `--min-chars N`           200
  `--boiler N`              20
  `--reverse-roles`         Off

### Training

  Option                  Default
  ----------------------- ---------------
  `--stages LIST`         `2,4,8`
  `--steps LIST`          `300,300,600`
  `--init copy`           Off
  `--freeze-layers`       Off
  `--batch N`             8
  `--accum N`             1
  `--lr F`                `3e-3`
  `--hours H`             Off
  `--optim adam\|muon`    `adam`
  `--layer-decay F`       1
  `--checkpoint N`        0 (off)
  `--start-frac F`        0
  `--val-frac F`          0.01
  `--val-batches N`       4
  `--answer-only`         Off
  `--curriculum FILES`    Off
  `--curriculum-ramp F`   0.6
  `--distill L`           Off
  `--lora-r N`            Off
  `--lora-alpha F`        2 × rank
  `--lora-load FILE`      Off
  `--lora-save FILE`      Off

### Loading, generation, and utilities

  Option                    Purpose
  ------------------------- ------------------------------------------
  `--save FILE`             Save model
  `--load FILE`             Load model
  `--talk`                  Conversation mode
  `--complete` / `--chat`   Text completion mode
  `--temp F`                Sampling temperature; default 0.8
  `--len N`                 Generation limit; default 200
  `--analyze`               Hidden-unit ablation analysis
  `--eval-seqs N`           Analysis evaluation sequences; default 4
  `--tui`                   Start interactive text UI
  `--script FILE`           Run TUI commands from a script
  `--selftest`              Run consistency and gradient checks

### Database options --- requires `-DUSE_DB=ON`

  Option                    Purpose
  ------------------------- --------------------------------------
  `--db FILE`               Select database
  `--ingest FILES...`       Ingest files
  `--db-stats`              Database statistics
  `--db-export FILE`        Export database content
  `--use-db`                Train from database text
  `--zstd-level N`          Compression level, 1--22; default 10
  `--fact KEY=VALUE`        Add or update a fact
  `--fact-del KEY`          Delete a fact
  `--facts-list`            List facts
  `--facts-show QUESTION`   Preview fact matching
  `--facts`                 Use facts in talk mode

------------------------------------------------------------------------

## Further reading

-   [GUIDE.md](GUIDE.md) --- the architecture, algorithms, and
    implementation details.
-   [RUNBOOK.md](RUNBOOK.md) --- a concrete, repeatable training
    workflow.
-   [Repository source](src/) --- the implementation.
-   [Project diagrams](docs/images/) --- visual explanations used by the
    documentation.

> **Version note:** This manual is based on the repository's `master`
> branch as inspected on 2026-12-22. Options and defaults can change. If
> command-line behavior differs, check the current source and run
> `./bin/stacked_gpt --help` if supported by your build.


---

# Part II — Learn how the AI works

# 16. Reading the source code: how the AI is built

This chapter turns the source tree into a guided tour. The aim is not merely to tell you that a file contains an algorithm. It is to explain **why that algorithm is needed**, what information enters it, what information leaves it, and how it contributes to a language model.

A language model is not a database of sentences and it is not a collection of hand-written language rules. It is a large collection of numerical parameters adjusted so that, given a sequence of tokens, the network assigns useful probabilities to the next token.

The complete process has two different operating phases:

- **Training:** show the model examples, measure its prediction errors, calculate how each parameter contributed to those errors, and adjust the parameters.
- **Inference (generation):** use the learned parameters to predict one token at a time. No training update is required.

The same neural network computation is used in both phases. Training adds the target comparison, gradient calculation, and optimizer update.

## 16.1 The complete architecture at a glance

![The original project architecture map](docs/images/ideas_map.svg)

The main data path is:

```text
text files
   |
   v
data.c  -------------------> dialogue masks / curriculum tiers
   |
   v
tokenizer.c ---------------> integer token IDs
   |
   v
model.c / sgpt.h ----------> embeddings + transformer blocks
   |                               |
   |                               v
   |                     forward_backward.c
   |                       forward pass
   |                       attention + MLP
   |                       logits + loss
   |                               |
   |                               v
   |                         backward pass
   |                               |
   |                               v
   |                       gradients for weights
   |                               |
   |                               v
   |                     optimizer.c / lora.c
   |                               |
   |                               v
   +<------------------------ updated weights
                                   |
                                   v
                              train.c
                       schedule / validation /
                       checkpoints / logging

For inference:
token IDs -> kv_generate.c -> next-token probabilities -> sampled token
```

The model's behavior emerges from the interaction of these components. The tokenizer decides what the model's symbols are. The model architecture decides how token information is transformed. Training decides how the parameters change. Generation decides how probability distributions become text.

## 16.2 Start at the front door: `main.c`

`main.c` is the command-line entry point. It is responsible for interpreting the user's requested operation.

Conceptually, it does the following:

1. Read command-line arguments.
2. Decide whether to create a new model or load an existing model.
3. Load or convert the training data.
4. Configure the tokenizer and model shape when creating a new model.
5. Configure training features such as stages, validation, LoRA, curriculum, or distillation.
6. Call the training engine.
7. Save the model or enter the requested generation/analysis operation.

The command-line parser is not the AI. It is the control panel that selects which parts of the AI system are used.

**Why keep this separate?** The neural network should not need to know whether its settings came from command-line flags, a TUI command, or a test. The front end configures the model; the engine performs the actual computation.

## 16.3 Text loading: `data.c`

The network cannot directly process a text file. `data.c` handles the training corpus and turns it into a sequence that can be sampled.

The important responsibilities include:

- Reading a text file or supported collection of documents.
- Joining document text into a training corpus.
- Handling dialogue formatting.
- Tracking which tokens belong to which curriculum tier.
- Building masks that tell the loss which target tokens should count.
- Selecting batches of training sequences.

### Why training uses windows

Suppose the tokenized corpus is:

```text
The  cat  sat  on  the  mat
```

The training objective is to predict the next token at every position:

| Input token | Correct next-token target |
|---|---|
| The | cat |
| cat | sat |
| sat | on |
| on | the |
| the | mat |

For a sequence length of `T`, the loader needs `T+1` tokens to form `T` input/target pairs.

A batch is several such windows. Random windows let the model learn from different positions in the corpus without processing the entire corpus as one enormous sequence on every update.

### Why the model sees the user's words even with answer-only training

In dialogue training, the user question is useful context. The model needs to read it to produce a relevant reply. `--answer-only` does **not** remove the question from the input. It removes the loss on the user-side target positions.

That distinction is important:

- Context tokens are still visible to the model.
- Only selected target positions contribute to the training objective.
- The model learns to predict the assistant's reply, conditioned on the user message.

## 16.4 Tokenization: `tokenizer.c`

A neural network works with numbers. Tokenization converts text into integer IDs that index the model's embedding table.

For this project, the initial vocabulary is byte-based. BPE (Byte Pair Encoding) then learns frequent adjacent token pairs and adds merged tokens.

### A small BPE example

Imagine a training corpus contains:

```text
farmhouse farmhouse farmer farming
```

Initially, the tokenizer can represent the text as individual bytes. It counts adjacent pairs. If a pair occurs often, it can merge that pair into a new token. Later merges can combine larger pieces.

A simplified sequence might evolve like this:

```text
f a r m h o u s e
      |
      +-- frequent pair "f"+"a" becomes "fa"
      |
      +-- "fa"+"r" becomes "far"
      |
      +-- "farm"+"house" may become a frequent larger token
```

The real algorithm works on token IDs and the actual corpus statistics; the example only illustrates the idea.

### Why BPE helps

Without merges, a common word may require many byte tokens. With merges, the same word may be represented by one or a few tokens.

That can make sequences shorter, allowing a fixed context window to cover more text. The trade-off is that every vocabulary entry needs an embedding and output score. A huge vocabulary increases parameter count and computation.

### Why the tokenizer must travel with the model

The integer ID `417` has meaning only if the model and tokenizer agree on which byte sequence that ID represents. If you change the merge table while keeping the old weights, the model may receive different meanings for the same IDs.

That is why a saved model includes its tokenizer information. Treat the model weights and tokenizer as one inseparable artifact.

## 16.5 The model's memory: `sgpt.h` and `model.c`

The model is primarily a structured collection of learned numbers called **parameters** or **weights**.

The source defines the model configuration and data structures. The model initialization code allocates and initializes the parameters. The implementation stores parameter groups in a flat array, with offsets describing where embeddings, transformer layers, and normalization parameters live.

A flat array may sound primitive, but it is efficient:

- One allocation can hold the parameters.
- Each layer's weights have predictable offsets.
- Saving and loading can serialize a predictable layout.
- Optimizers can iterate through parameter arrays.
- Copying a layer during progressive growth becomes straightforward.

### Embedding table

The embedding table maps each token ID to a vector of `C` numbers.

If the vocabulary has `V` tokens and the model width is `C`, the token embedding table has approximately:

```math
V \times C
```

learned values.

A token ID is not meaningful to the neural network by itself. The embedding converts it into a vector that can participate in matrix operations.

### Why vectors?

A vector gives the model a multi-dimensional representation. Training can adjust each dimension so that useful relationships become encoded in the geometry of the learned representations.

It is tempting to say that one dimension means “animal” and another means “past tense.” Real learned dimensions are generally distributed and entangled; do not assume each dimension has one clean human-readable meaning.

## 16.6 Transformer blocks: attention and the MLP

A transformer block has two major jobs:

1. Attention lets a token position gather information from other token positions.
2. The MLP transforms the information available at each position.

The project uses a residual structure. A simplified block is:

```text
x
|
+--> LayerNorm --> Attention ------------------+
|                                              |
+----------------------------------------------+--> residual result
                                                   |
                                                   v
                                            LayerNorm
                                                   |
                                                   v
                                              MLP
                                                   |
                                                   v
                                      add to residual stream
                                                   |
                                                   v
                                            next block
```

![Structure of a transformer block](docs/images/manual/transformer_block.svg)

*LayerNorm prepares the input, the part computes a correction, and the plus adds it back.*

### Residual stream

Think of the residual stream as a working representation carried from layer to layer. A sub-layer computes an update and adds it to the existing representation:

```math
x_{\text{new}} = x + f(x)
```

This matters for learning and for progressive stacking:

- If `f(x)` is zero, the block leaves the input unchanged.
- The original representation has a direct path through the block.
- Gradients can travel along the skip path instead of passing through every operation.
- New identity-initialized layers can be activated without immediately changing the model's output.

### Layer normalization

Layer normalization rescales and recenters the features within a token's representation. This helps keep intermediate values in a manageable range.

Without normalization, repeated matrix operations can produce values that grow too large or become too small, making optimization harder.

Layer normalization is not a replacement for a good learning rate. It is one of the architecture's tools for keeping computation numerically well-behaved.

## 16.7 Attention: how tokens use other tokens

A token's meaning depends on context. The word “bank” means something different in “river bank” and “bank account.”

Attention gives each position a way to compute how much information to gather from other positions.

![Attention weights between words](docs/images/manual/attention_example.svg)

*A language model only looks backwards, so "bank" can use "river" but "river" cannot use "bank".*

The model projects the current representation into three vectors:

- **Query (Q):** what this position is looking for.
- **Key (K):** what each candidate position offers.
- **Value (V):** the information that can be collected from that position.

For one query, attention compares its query vector against keys. The scores are scaled, passed through softmax, and used to form a weighted sum of values.

```math
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

The division by $`\sqrt{d_k}`$ prevents dot products from becoming too large as the head dimension grows. Softmax turns the scores into nonnegative weights that sum to one.

### Multiple heads

Instead of performing one attention operation over the full width, the model splits the representation into heads. Each head has its own projections and can learn different attention patterns.

If width is `C` and there are `NH` heads:

```math
d_k = C / NH
```

The project requires the width to divide evenly by the head count and the head dimension to be even for its positional rotation implementation.

Multiple heads provide multiple learned information channels. They do not guarantee that each head will specialize in a neat human-readable role.

### Causal masking

A language model must not look at future target tokens when predicting the next token. During training, the attention mask prevents position `t` from reading positions after `t`.

Without this restriction, the model could cheat by looking at the answer.

### Sparse attention

The default pattern can restrict attention to a local window plus selected earlier positions and initial sink tokens. This reduces the number of query-key comparisons.

Use dense attention when every position must be visible and the context is small enough. Use sparse attention when reducing compute matters and the chosen pattern is suitable for the task.

Sparse attention is a structural approximation: a token cannot retrieve information from a position that the attention pattern excludes at that layer. A multi-layer model may still pass information indirectly, but that is not the same as unrestricted attention.

## 16.8 Positional information: RoPE

Attention alone does not inherently know whether a token came before or after another token. The model needs positional information.

This implementation uses Rotary Position Embeddings (RoPE). RoPE rotates pairs of query and key coordinates according to their token positions.

The useful property is that the dot product between a rotated query and key depends on their relative position difference. This gives attention a way to reason about token order and distance.

RoPE is applied to queries and keys inside attention. It does not simply add a position vector to the token embedding.

## 16.9 The MLP: what happens after attention

Attention moves information between positions. The MLP transforms each position's vector independently.

The project uses a two-matrix feed-forward path:

```text
C features
   |
   v
linear projection: C -> 4C
   |
   v
activation function
   |
   v
linear projection: 4C -> C
   |
   v
add to residual stream
```

Why expand to `4C`? The wider hidden representation gives the network more intermediate features with which to build nonlinear transformations.

Why use an activation? Two linear transformations with no nonlinearity collapse mathematically into one linear transformation:

```math
W_2(W_1x) = (W_2W_1)x
```

The activation prevents that collapse. It lets the MLP represent more complex functions.

The next chapter explains the six activation functions implemented by this project, including their derivatives and practical trade-offs.

## 16.10 Output logits and softmax

After the final transformer block and final normalization, the model projects the final token representation into `V` scores, one for each vocabulary token. These raw scores are called **logits**.

Softmax converts logits into probabilities:

```math
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
```

The probabilities sum to one. A high probability means the model considers that token a likely continuation given the context and learned parameters.

The model does not directly output a word or a sentence from one pass. It produces a distribution over possible next tokens.

## 16.11 Cross-entropy loss: how the model knows it was wrong

During training, the correct next token is known from the corpus. The model's predicted probability for that token is used to calculate cross-entropy loss.

For a single target token:

```math
L = -\ln(p_{\text{correct}})
```

If the model gives the correct token a probability close to 1, the loss is close to 0. If it gives the correct token a very small probability, the loss is large.

For many positions, the training loss is averaged over the target positions that are not masked.

This is the feedback signal that tells the network whether its current predictions are good.

## 16.12 Backpropagation: assigning responsibility to weights

A model may have hundreds of thousands or millions of parameters. The loss is one number, but training needs to know how each parameter should change.

Backpropagation applies the chain rule to calculate the derivative of the loss with respect to each parameter:

```math
\frac{\partial L}{\partial w}
```

This derivative is the **gradient**.

A gradient does not say that a weight is “good” or “bad” in isolation. It estimates how changing that weight would change the loss locally.

The backward pass traverses the operations in reverse:

1. Start with the loss derivative at the logits.
2. Differentiate softmax and cross-entropy.
3. Propagate through output projection and normalization.
4. Propagate through each block's MLP and attention branches.
5. Apply activation derivatives.
6. Accumulate gradients into the parameter arrays.
7. Continue through embeddings.

The residual branches matter: when a value was formed by adding two branches, its gradient is sent back to both branches and their contributions are added.

### Why store forward activations?

Backpropagation needs intermediate values from the forward pass. For example, the derivative of an activation depends on the input that was supplied to it. The implementation therefore stores pre-activation and post-activation values, along with attention and normalization intermediates.

This uses memory, but avoids recomputing the entire forward pass during backward.

## 16.13 Optimizers: turning gradients into learning

Backpropagation calculates gradients. An optimizer decides how to use them to update the weights.

The project supports AdamW and Muon.

### AdamW

AdamW maintains moving averages of gradients and squared gradients. It adapts update sizes by parameter and applies decoupled weight decay.

It is a strong general-purpose baseline and the default optimizer.

### Muon

Muon is used for selected hidden weight matrices, while AdamW handles the other parameters. It is an alternative optimization method to compare experimentally.

Do not assume one optimizer is universally superior. Compare them on the same model, corpus, seed, and training budget.

### Gradient clipping

Large gradients can cause excessively large parameter updates. The implementation clips the global gradient norm to a configured limit before applying the update.

Clipping is a safety mechanism, not a cure for every unstable run. If gradients are clipped constantly, investigate the learning rate, data, model configuration, and loss behavior.

## 16.14 Text generation: `kv_generate.c`

Inference runs the trained model to generate new tokens.

The simplest procedure is:

1. Encode the prompt into token IDs.
2. Run the model to obtain next-token logits.
3. Convert logits to probabilities.
4. Apply temperature.
5. Sample a token.
6. Append the token to the sequence.
7. Repeat until a stop condition or token limit is reached.

### Temperature

Temperature modifies the sharpness of the probability distribution. Lower temperature concentrates probability on the most likely tokens. Higher temperature spreads probability across more alternatives.

Temperature changes sampling behavior, not the model's learned knowledge.

### KV cache

During generation, the model repeatedly extends the sequence by one token. Without a cache, it would recompute the keys and values for all earlier tokens on every step.

The KV cache stores earlier attention keys and values. The next generation step computes the new token's contribution and reuses the cached history.

This can save substantial repeated computation for long prompts.

The self-test checks that incremental cached generation matches a full forward pass for the same sequence.

## 16.15 Why the self-test matters: `selftest.c`

Neural-network code can fail in subtle ways. A model may still produce text even when a gradient is wrong.

The self-test checks mathematical and structural invariants, including:

- Numerical gradient checks against analytical backpropagation.
- Activation derivatives.
- Frozen-layer behavior.
- Ablation behavior.
- Identity behavior when new layers are added.
- RoPE relative-position properties.
- KV-cache output against full forward computation.

### Finite-difference gradient checking

For a parameter `w`, a numerical approximation to its derivative is:

```math
\frac{L(w+h)-L(w-h)}{2h}
```

The self-test compares this approximation with the derivative computed by backpropagation.

This is expensive for a large model because each parameter requires additional forward calculations. It is practical for a small test model and is a valuable way to catch mistakes in hand-written derivatives.

A passing self-test means the checked computations agree within their tolerances. It does **not** prove the model has learned useful language behavior.

---

# 17. Activation functions: what they do and when each helps

Activation functions are one of the most important parts of a neural network, but they are often described too briefly.

In this project, an activation function is applied inside the MLP after the first projection expands the vector from `C` features to `4C` hidden features.

```text
input vector
    |
    v
first matrix multiplication
    |
    v
pre-activation values (mlp_hidden)
    |
    v
ACTIVATION FUNCTION  <--- this chapter
    |
    v
activated values (mlp_activated)
    |
    v
second matrix multiplication
    |
    v
output update added to residual stream
```

The activation function decides how each hidden value is transformed before the second matrix multiplication.

## 17.1 Why neural networks need nonlinear activations

Imagine a network with two matrix multiplications but no activation between them:

```math
y = W_2(W_1x)
```

Matrix multiplication is linear. The two matrices can be multiplied together:

```math
y = (W_2W_1)x
```

So the two layers are equivalent to one linear transformation. Adding more linear layers does not fix this.

An activation function changes that: once `f` sits between the matrices, `W2 f(W1 x)` can no longer be multiplied out into a single matrix.

The nonlinear operation gives the network the ability to construct complex relationships from simpler transformations.

A useful analogy is a set of adjustable feature detectors. The first matrix creates intermediate signals; the activation transforms those signals; the second matrix combines them into an update.

## 17.2 The six activation functions in this project

The implementation in `src/activations.c` defines six activation types:

| ID | Activation | Formula |
|---:|---|---|
| 0 | GELU | $`x\Phi(x)`$, implemented with a tanh approximation |
| 1 | ReLU² (`relu2`) | $`x^2`$ if $`x>0`$, otherwise 0 |
| 2 | Tanh | $`\tanh(x)`$ |
| 3 | SiLU | $`x\sigma(x)`$ |
| 4 | Linear | $`x`$ |
| 5 | Sigmoid | $`\sigma(x)=1/(1+e^{-x})`$ |

Here, $`\Phi(x)`$ is the standard normal cumulative distribution function and $`\sigma(x)`$ is the logistic sigmoid.

![Graphs of the six activation functions](docs/images/manual/activations.svg)

*A flat part of a curve means that small input changes barely affect the output, so learning through that unit is slow.*

The project uses GELU by default. The `--mixed-act` option assigns different activation functions to different hidden units.

## 17.3 GELU — smooth selective activation

**This is the project default.**

GELU is defined as:

```math
\operatorname{GELU}(x)=x\Phi(x)
```

The code uses the common tanh approximation:

```math
0.5x\left(1+\tanh\left(0.79788(x+0.044715x^3)\right)\right)
```

### Intuition

GELU behaves somewhat like a smooth ReLU. Positive values are mostly passed through. Negative values are suppressed, but not all negative values are abruptly set to zero.

Instead of a hard on/off boundary at zero, GELU makes a smooth transition.

### Strengths

- Smooth around zero.
- Allows small negative values to pass through.
- Has been widely used in transformer architectures.
- Provides a practical balance between expressiveness and stable optimization.
- Avoids ReLU's sharp corner at zero.

### Weaknesses

- More computationally involved than a simple ReLU.
- Negative inputs are reduced, not completely removed.
- It can still have small gradients for strongly negative inputs.
- It is not automatically the best choice for every small model or dataset.

### When to use it

Use GELU as the baseline. It is the project's default for a reason: it is a well-established transformer activation and gives you a sensible comparison point for experiments.

### When not to use it

There is no strong reason to replace GELU before you have a measured problem to solve. If you are investigating sparsity, saturation, or activation diversity, compare the alternatives under controlled conditions.

## 17.4 ReLU² — positive quadratic activation

The project's `relu2` function is:

```math
f(x)=
\begin{cases}
x^2 & x>0\\
0 & x\leq 0
\end{cases}
```

Its derivative is:

```math
f'(x)=
\begin{cases}
2x & x>0\\
0 & x\leq 0
\end{cases}
```

### Intuition

ReLU² is similar to ReLU, except positive values are squared. Small positive signals become smaller, while large positive signals grow more quickly.

For example:

| Input | ReLU | ReLU² |
|---:|---:|---:|
| -2 | 0 | 0 |
| -1 | 0 | 0 |
| 0.5 | 0.5 | 0.25 |
| 1 | 1 | 1 |
| 2 | 2 | 4 |

### Strengths

- Produces exact zeros for negative inputs.
- Can create sparse activations: many hidden units may be inactive for a given input.
- Gives larger positive responses a stronger influence.
- Has a simple derivative.

### Weaknesses

- Negative inputs have zero derivative, so an inactive unit cannot recover through that activation path alone.
- Large positive inputs are amplified quadratically and can create large intermediate values or gradients.
- Small positive values are reduced, which can make weak signals less influential.
- It may need careful learning-rate and normalization behavior.

### When to use it

Try ReLU² when you want to investigate sparse, selective hidden features or stronger positive responses.

### When not to use it

Avoid treating it as a drop-in improvement over GELU. If activations or gradients become unusually large, inspect the logs and compare against the GELU baseline.

## 17.5 Tanh — bounded, zero-centered activation

Tanh is:

```math
f(x)=\tanh(x)
```

Its derivative is:

```math
f'(x)=1-\tanh^2(x)
```

### Intuition

Tanh squashes every input into the range from -1 to +1.

- Large positive inputs approach +1.
- Large negative inputs approach -1.
- An input of zero produces zero.

Unlike sigmoid, tanh is centered around zero.

### Strengths

- Bounded output can limit the scale of the activation.
- Zero-centered output can be convenient for some computations.
- Smooth and differentiable everywhere.
- Represents both positive and negative responses.

### Weaknesses

- Saturates for large positive and negative inputs.
- In saturation regions, the derivative approaches zero.
- Very small gradients can make learning slow in saturated units.
- It limits the magnitude of each activated hidden value.

### When to use it

Try tanh when bounded, signed responses are useful for an experiment, or when you want to study how saturation affects the model.

### When not to use it

Do not assume bounded outputs automatically make training more stable. If many units saturate, their gradients become small and learning can stall.

## 17.6 SiLU — smooth self-gated activation

SiLU is:

```math
\operatorname{SiLU}(x)=x\sigma(x)
```

where:

```math
\sigma(x)=\frac{1}{1+e^{-x}}
```

Its derivative is:

```math
f'(x)=s(1+x(1-s)), \quad s=\sigma(x)
```

### Intuition

SiLU multiplies the input by a sigmoid gate. When the input is strongly positive, the gate is close to one and most of the input passes through. When the input is strongly negative, the gate approaches zero and suppresses the input.

The transition is smooth and the gate depends on the input itself.

### Strengths

- Smooth and differentiable.
- Does not impose a hard zero boundary like ReLU.
- Can retain useful small negative responses.
- Self-gating gives the activation a flexible shape.
- Has been used successfully in modern neural-network architectures.

### Weaknesses

- Requires a sigmoid calculation.
- Can produce negative outputs.
- Like other smooth activations, it does not make every unit sparse.
- Its advantage over GELU depends on the task and implementation.

### When to use it

Try SiLU when you want to compare a smooth, gated activation against GELU. It is a reasonable experimental alternative.

### When not to use it

Do not switch simply because it is used in another model family. Architecture, initialization, optimizer, and data all affect the result.

## 17.7 Linear — pass-through activation

Linear is:

```math
f(x)=x
```

Its derivative is:

```math
f'(x)=1
```

### Intuition

Linear does not change the value. It passes the hidden signal directly to the next matrix.

### Strengths

- Never saturates.
- Has a constant derivative of one.
- Provides a direct, unwarped path through the MLP's hidden representation.
- Can help preserve information that should not be squashed or gated.

### Weaknesses

- It adds no nonlinearity.
- A network made only of linear transformations remains a linear transformation.
- It does not itself create thresholds, saturation, or selective gating.

### When to use it

In this project, linear is particularly interesting as one member of the mixed activation set. Some hidden units can act as direct feature paths while other units apply nonlinear transformations.

### When not to use it

Do not replace all nonlinear activations with linear. That would remove the MLP's ability to build nonlinear functions.

## 17.8 Sigmoid — bounded gate

Sigmoid is:

```math
\sigma(x)=\frac{1}{1+e^{-x}}
```

Its derivative is:

```math
\sigma'(x)=\sigma(x)(1-\sigma(x))
```

### Intuition

Sigmoid maps any real input into the interval (0, 1).

- Large negative input approaches 0.
- Zero maps to 0.5.
- Large positive input approaches 1.

This makes sigmoid naturally interpretable as a gate or degree of activation.

### Strengths

- Bounded output between zero and one.
- Smooth and differentiable.
- Useful for gating or representing a soft on/off response.
- Output has a clear fractional interpretation.

### Weaknesses

- Saturates for large positive and negative inputs.
- Gradients become very small in the saturated regions.
- Outputs are not zero-centered.
- Passing only positive values can shift the distribution of activations.

### When to use it

Try sigmoid when studying bounded gating behavior or comparing how a saturating activation behaves against GELU and SiLU.

### When not to use it

Avoid assuming sigmoid is ideal for every hidden layer. Its saturation can make gradient flow difficult, especially when pre-activations become large in magnitude.

## 17.9 Comparison at a glance

| Activation | Output behavior | Main advantage | Main weakness |
|---|---|---|---|
| GELU | Smooth, mostly suppresses negative inputs | Strong general-purpose transformer baseline | More expensive than simple piecewise functions |
| ReLU² | Zero for negative, quadratic positive | Sparse positive responses | Zero gradient when inactive; large positive growth |
| Tanh | Bounded -1 to +1 | Signed, bounded output | Saturating gradients |
| SiLU | Smooth self-gated response | Flexible smooth gating | More computation; no guaranteed win over GELU |
| Linear | Unchanged input | Direct gradient and signal path | No nonlinearity |
| Sigmoid | Bounded 0 to 1 | Natural soft gate | Saturation and non-zero-centered output |

## 17.10 How mixed activation mode works in this code

The `--mixed-act` option does not let the network dynamically choose an activation function during each forward pass. Instead, it assigns a fixed activation type to each hidden-unit index.

The code uses:

```c
activation_id = hidden_unit_index % NUM_ACTIVATIONS;
```

With six activation functions, the hidden units cycle through:

```text
unit 0 -> GELU
unit 1 -> ReLU²
unit 2 -> Tanh
unit 3 -> SiLU
unit 4 -> Linear
unit 5 -> Sigmoid
unit 6 -> GELU
unit 7 -> ReLU²
...
```

The activation assignment table is shared across layers.

### Why experiment with a fixed mixture?

Different activation functions have different shapes and derivatives. The model therefore has several kinds of nonlinear transformations available in each MLP.

The mixture includes:

- Smooth activations (GELU and SiLU).
- A sparse positive-only activation (ReLU²).
- A bounded signed activation (tanh).
- A bounded gate (sigmoid).
- A linear pass-through.

The idea is to provide a variety of feature transformations. It is a hypothesis to test, not a proven guarantee that the model becomes more capable.

### Why the assignment is fixed

A fixed mapping makes the experiment reproducible and keeps the architecture simple. It also means the model is not learning a separate activation-choice policy.

The `--mixed-act` setting is stored in the model file, so it persists when the model is saved and loaded.

### Per-node selection (`--auto-act`)

`--mixed-act` fixes the pattern in advance. `--auto-act N` instead re-picks the function of each node in each layer every `N` training steps.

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

### When to use mixed activations

Use `--mixed-act` when:

- You want to investigate whether activation diversity helps this small model.
- You want to compare the importance of different activation families.
- You plan to use the hidden-unit ablation analysis.

Do not use it as a default performance optimization. Establish a GELU baseline first.

## 17.11 How activation derivatives participate in backpropagation

The forward pass computes:

```math
h = W_1x+b_1
```

```math
a=f(h)
```

```math
y=W_2a+b_2
```

During backpropagation, suppose the gradient arriving at `a` is:

```math
\frac{\partial L}{\partial a}
```

The gradient with respect to the pre-activation `h` is:

```math
\frac{\partial L}{\partial h}
=
\frac{\partial L}{\partial a}
\odot f'(h)
```

The symbol $`\odot`$ means element-by-element multiplication.

This is why the code needs both the activation and its derivative. A forward function without a correct backward derivative would produce incorrect weight updates.

The implementation stores the pre-activation values (`mlp_hidden`) so that `act_d` can calculate the slope at exactly the values used in the forward pass.

## 17.12 How to compare activation functions fairly

A fair experiment changes only the activation setting.

Run two models with:

- The same training corpus.
- The same train/validation split.
- The same model width, depth, context, and vocabulary.
- The same optimizer and learning-rate schedule.
- The same number of steps.
- The same random seed.
- The same generation prompts and evaluation questions.

Compare:

1. Training loss.
2. Validation loss.
3. Gradient norms and clipping frequency.
4. Training time.
5. Retention of earlier tasks.
6. Answers to held-out questions and unseen phrasings.

Example experiment:

```bash
# Baseline: GELU
./bin/stacked_gpt \
  --data data/child_farm.txt --answer-only \
  --embd 64 --heads 4 --seq 128 --vocab 512 \
  --stages 4 --steps 500 --save models/gelu.bin

# Experimental: mixed activations
./bin/stacked_gpt \
  --data data/child_farm.txt --answer-only \
  --embd 64 --heads 4 --seq 128 --vocab 512 \
  --mixed-act --stages 4 --steps 500 --save models/mixed.bin
```

For a strict comparison, confirm that the two runs use the same seed and that no other setting changed. The repository's fixed default seed helps reproducibility, but record the exact command and build revision.

### What the ablation tool tells you

`--analyze` can measure how much the loss changes when a hidden unit is silenced. In mixed mode, the results can be grouped by activation type.

A large loss increase means the model relied on the ablated units for that evaluation batch. It does **not** prove that activation type is universally better. The result depends on the learned model and evaluation data.

Ablation is also expensive: the program performs additional forward passes for individual units. Use a modest model and a representative evaluation set first.

---

# 18. The complete learning process, step by step

This chapter connects the concepts into one training update. It is the most useful chapter to read when you want to understand what happens after you execute a command such as `--data corpus.txt --stages 4 --steps 500`.

![Original one-step training diagram](docs/images/training_step.svg)

### A worked example of one correction

Suppose the text says the next token after "A cow says" is "moo".

1. **Predict.** The model gives "moo" a probability of 10%.
2. **Measure.** The loss is -ln(0.10) = 2.30.
3. **Trace back.** Backpropagation finds which way each weight should move to raise that 10%.
4. **Adjust.** The optimizer moves every trainable weight a small amount.
5. **Repeat.** If "moo" later gets 50%, the loss for it is 0.69.

One step changes very little. Learning comes from many steps over many different examples.

## 18.1 Before training begins

The program first prepares:

1. The model configuration.
2. The model parameter arrays.
3. The tokenizer.
4. The training corpus.
5. The validation split, if enabled.
6. The activation and attention configuration.
7. The optimizer state.
8. The training schedule.

For a new model, the tokenizer learns its merge vocabulary from the training data and the model parameters are initialized.

For a loaded model, the saved model supplies its architecture and tokenizer. This is why changing `--embd`, `--heads`, `--seq`, or `--vocab` on a load command does not reshape the existing model.

## 18.2 Step 1: choose a batch

The data loader selects several windows from the tokenized corpus.

For each window:

```text
input:   token 0, token 1, token 2, token 3
target:  token 1, token 2, token 3, token 4
```

The model sees the input tokens and is asked to predict the next token at every position.

If answer-only masking is enabled, user-side target positions are marked as ignored. They remain in the input context.

## 18.3 Step 2: embedding lookup

Each token ID selects a row from the embedding table.

If token ID `417` occurs at a position, the model copies the learned vector for row 417 into that position's representation.

The result is a tensor shaped conceptually like:

```text
batch × sequence length × model width
```

For example, batch 8, sequence 256, width 128 gives:

```text
8 × 256 × 128
```

These are numerical feature vectors, not text strings.

## 18.4 Step 3: process each transformer block

Each block normalizes the residual stream, computes attention, adds the attention update, normalizes again, computes the MLP update, and adds that update.

The model repeats this operation for every active layer.

The attention path lets each position gather context. The MLP path transforms the information at each position. Residual connections carry the accumulated representation through the stack.

## 18.5 Step 4: produce vocabulary scores

The final representation at each position is projected into a vector with one score per vocabulary token.

Those scores are logits. Softmax turns them into probabilities.

The model is now expressing its prediction for the next token at each position.

## 18.6 Step 5: calculate the loss

The training target identifies the correct next token. Cross-entropy penalizes the model according to the probability assigned to that target.

For each unmasked target:

```math
L_t=-\ln(p_t)
```

The batch loss is an average across the positions that contribute to training.

A masked target contributes no loss and no target gradient.

## 18.7 Step 6: backpropagate the error

The backward pass applies the chain rule through the same operations in reverse.

It calculates gradients for:

- Output projection.
- Final normalization.
- Every layer's attention projections.
- Every layer's MLP matrices and biases.
- Layer normalization parameters.
- Token embeddings.

The gradients indicate how each parameter should move to reduce the loss locally.

## 18.8 Step 7: clip and update

Before the optimizer update, the global gradient norm is clipped if necessary.

AdamW or Muon then uses the gradients and its optimizer state to update the weights. With LoRA enabled, the adapter update path is used instead of changing the frozen base weights.

Gradient accumulation changes how many micro-batches contribute to an optimizer update. It does not mean the model's parameters are updated after every micro-batch.

## 18.9 Step 8: update the learning-rate schedule

The learning rate controls the scale of the update.

The documented schedule warms up for the initial steps and then decays with a cosine curve. For a resumed run, `--start-frac` places the schedule at the appropriate progress point.

A schedule is important because the best update size can change over training:

- Early learning benefits from building useful patterns.
- Later learning often benefits from smaller, more cautious updates.

## 18.10 Step 9: validate and checkpoint

At configured intervals, the program evaluates held-out text and prints training statistics.

Checkpoints protect progress. A final save preserves the trained model.

Do not confuse the checkpoint file with the source corpus. A model file stores the trained parameters and tokenizer/configuration; it does not necessarily preserve every original data file used to train it.

## 18.11 Why the loop repeats

One batch is not enough to teach a language model. Each update only nudges parameters based on a small sample of the training corpus.

Repeated batches expose the model to more examples and allow the optimizer to gradually improve its predictions.

The process is iterative:

```text
sample examples
    -> predict
    -> measure error
    -> calculate gradients
    -> update weights
    -> sample more examples
    -> repeat
```

The model does not store a list of corrections. It changes shared numerical parameters that influence many future predictions.

## 18.12 How a saved model answers a question

Training and generation are related but different.

During training, the correct next token is known and the model's error is calculated.

During generation, the correct next token is unknown. The model must use its learned probability distribution to choose a continuation.

For conversation mode, the wrapper creates a prompt resembling:

```text
User: What does a cow say?
Assistant:
```

The model predicts the next token, appends it, predicts another, and continues until a stopping condition is reached.

The generated reply is then added to the conversation history for the next turn.

---

# Part III — Repeatable training workflows

# 19. The farm-child training runbook

This chapter preserves the practical age-5 / age-6 training workflow as a repeatable procedure. It is a project-specific example, not a universal recipe for every corpus.

**Important status distinction:** the repository's original runbook reports that the age-5 timed run was performed, while the age-6 continuation was a proposed next run whose result had not yet been measured in that runbook. Do not treat the recommended command as a proven result.

## 19.1 What this experiment is trying to teach

The example model is trained to behave like a young child learning through conversations with a parent.

The data is arranged in `User:` / `Assistant:` dialogue. The assistant side represents the child's replies. The training data is organized into age-appropriate tiers, with simpler material introduced before more complex material.

The experiment illustrates several project ideas:

- CPU-only local training.
- Answer-only loss masking.
- A relatively small transformer.
- Curriculum learning.
- Continuing training as new material becomes available.
- Replay of old topics to reduce forgetting.
- Optional self-distillation to preserve previous output behavior.
- Separate fact storage in SQLite.

## 19.2 Pre-flight checklist

Run from the repository root.

```bash
# Check that the build is Release
grep CMAKE_BUILD_TYPE build/CMakeCache.txt

# Build a separate Release binary with SQLite support
cmake -S . -B /tmp/build_chk \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_DB=ON

cmake --build /tmp/build_chk -j8

# Run the correctness tests
bin/stacked_gpt_selftest --selftest

# Confirm that the database-enabled executable supports database options
bin/stacked_gpt --db /tmp/test_facts.db --facts-list

# Protect the executable used by the training job
cp bin/stacked_gpt /tmp/stacked_gpt_run
```

The repository writes executables into `bin/` from its build configuration. A build from another build directory can therefore replace the executable in `bin/`. Running a protected copy avoids this operational hazard.

If the database test reports that database support is unavailable, make sure you are invoking the executable built with `-DUSE_DB=ON`.

## 19.3 Understand the training files

The runbook uses files such as:

```text
data/age5_tier1.txt
data/age5_tier2.txt
data/age5_tier3.txt

data/age6_tier1.txt
data/age6_tier2.txt
data/age6_tier3.txt
```

The exact contents matter. Inspect them before training.

A curriculum should represent a meaningful progression, not just three arbitrary file splits. Tier 1 should contain simpler or foundational material; later tiers should add detail or complexity.

The age-6 data should also include enough old topics to rehearse existing behavior. This is replay: old examples remain in the training mixture while new examples are introduced.

## 19.4 The age-5 run: fresh model with 10 layers

The original runbook uses a helper script to preserve logs and summarize the run. If that helper is available in your checkout:

```bash
tools/qrun.sh -n 12 child_10L_curriculum /tmp/stacked_gpt_run \
  --curriculum data/age5_tier1.txt,data/age5_tier2.txt,data/age5_tier3.txt \
  --answer-only \
  --embd 128 --heads 4 --seq 256 --vocab 1024 --batch 8 \
  --stages 10 --steps 1 --hours 2 --checkpoint 1000 \
  --save ~/Desktop/child_model_10L.bin
```

If you do not use the helper script, invoke the protected executable directly:

```bash
/tmp/stacked_gpt_run \
  --curriculum data/age5_tier1.txt,data/age5_tier2.txt,data/age5_tier3.txt \
  --answer-only \
  --embd 128 --heads 4 --seq 256 --vocab 1024 --batch 8 \
  --stages 10 --steps 1 --hours 2 --checkpoint 1000 \
  --save ~/Desktop/child_model_10L.bin
```

### Why each setting is present

| Setting | Reason |
|---|---|
| Protected executable copy | A later build cannot replace the binary used by this job |
| `--curriculum ...` | Introduces the simple-to-complex tiers in sequence |
| `--answer-only` | Scores the child's replies rather than the parent's input lines |
| `--embd 128` | Gives each token a 128-number internal representation |
| `--heads 4` | Divides the width into four attention heads of 32 features each |
| `--seq 256` | Gives the model a longer conversation context than the default 64 |
| `--vocab 1024` | Starts with byte tokens and learns additional BPE merges |
| `--batch 8` | Processes eight sequence windows per micro-batch |
| `--stages 10` | Creates one 10-layer stage; this run is not progressive stacking |
| `--steps 1` | Supplies the required one-entry steps list; the timed option controls duration |
| `--hours 2` | Trains for two hours rather than stopping after a fixed step count |
| `--checkpoint 1000` | Saves periodic recovery points |
| `--save ...` | Selects the output model path |

### Why this timed run uses one stage

The time limit applies to each stage. If you specified several stages with `--hours`, each stage could receive the full time budget. This recipe uses one stage to make the total duration unambiguous.

### Why `--answer-only` is important here

The parent prompts are still present as context, but their target tokens are masked from the loss. The model learns to predict the child's response.

The startup output should report how many reply tokens are included in training and what percentage of the corpus is being scored.

## 19.5 While the job runs

- Keep the training log.
- Avoid repeatedly rebuilding the executable in `bin/`.
- Do not delete or overwrite the model file while the job is active.
- Let the process finish normally when possible.
- Keep the original training data and exact command.

A killed process may not perform the same final save as a run that reaches its time limit. Periodic checkpoints are therefore important.

## 19.6 Evaluate the age-5 model

After the run completes:

```bash
python3 tools/retention_test.py \
  ~/Desktop/child_model_10L.bin

python3 tools/retention_test.py \
  ~/Desktop/child_model_10L.bin --verbose

bin/stacked_gpt \
  --load ~/Desktop/child_model_10L.bin \
  --talk
```

Do not evaluate only by asking the exact training questions. Use unseen wording and questions that require combining information.

Examples:

- Ask for a farm fact using different wording.
- Ask a basic arithmetic question not copied from the training file.
- Ask a question about a topic the model should not know.
- Give an instruction and see whether it follows the requested format.
- Ask about a previous turn in the conversation.
- Ask a question that tests whether two facts are being confused.

Low training loss does not prove broad understanding. A model can memorize repeated templates and still fail when the question is phrased differently.

## 19.7 Keep the database separate from the model

The SQLite database and model file serve different purposes.

The model file stores the model configuration, tokenizer, and learned parameters. The database stores facts and, depending on enabled features, ingested text.

They are separate so facts can be changed without retraining the model.

Example:

```bash
bin/stacked_gpt \
  --db ~/Desktop/child_facts.db \
  --fact name=Casey \
  --fact age=six \
  --facts-list
```

Use facts at inference time:

```bash
bin/stacked_gpt \
  --db ~/Desktop/child_facts.db \
  --load ~/Desktop/child_model_10L.bin \
  --talk --facts
```

**Important:** the model must have learned how to interpret the `Facts:` prompt format. Merely enabling the database does not teach a model how to use retrieved facts.

If moving the project to another computer, copy the model and its database separately and make sure the application points to the intended database path.

## 19.8 The age-6 continuation: proposed next experiment

First preserve the age-5 model:

```bash
cp ~/Desktop/child_model_10L.bin \
   ~/Desktop/child_model_10L_age5_backup.bin
```

Then continue training from the saved model:

```bash
tools/qrun.sh -n 12 child_age6_10L /tmp/stacked_gpt_run \
  --load ~/Desktop/child_model_10L.bin \
  --curriculum data/age6_tier1.txt,data/age6_tier2.txt,data/age6_tier3.txt \
  --answer-only \
  --stages 10 --steps 1 --hours 1 \
  --lr 1e-3 --distill 0.5 --checkpoint 1000 \
  --save ~/Desktop/child_model_10L_age6.bin
```

This command is a continuation, not a fresh model:

- `--load` restores the existing model and tokenizer.
- Model-shape flags are omitted because the saved model supplies those values.
- The model remains at 10 layers.
- The new curriculum adds age-6 material.
- Old topics should remain in the curriculum to provide replay.
- A lower learning rate makes smaller updates than the fresh-model default.
- `--distill 0.5` adds a penalty for drifting away from the starting model's predictions.
- A backup protects the original age-5 model.

### What self-distillation contributes

At the start of the continuation, the model is copied as a frozen teacher. The model being trained is the student.

The loss combines ordinary next-token learning with a KL-divergence penalty:

```math
L = L_{\text{cross-entropy}} + \lambda D_{\mathrm{KL}}(teacher \parallel student)
```

This encourages the student to learn the new targets without moving too far from the teacher's previous probability distribution.

The penalty is a trade-off. Too little may not preserve much behavior; too much can make new learning difficult. The weight `0.5` is a proposed experiment value, not a universal optimum.

## 19.9 Compare the old and new model

```bash
python3 tools/retention_test.py \
  ~/Desktop/child_model_10L_age5_backup.bin \
  ~/Desktop/child_model_10L_age6.bin
```

Also run the verbose form and inspect the actual answers.

Evaluate two separate questions:

1. Did the model retain the old knowledge that should remain true?
2. Did it learn the new material that should now be true?

Some facts are expected to change with age. For example, an age-5 statement that the child is five should not be treated as a failure if the age-6 model correctly says six. The evaluation set must distinguish stable knowledge from facts that are expected to change.

## 19.10 What this runbook does not prove

A successful run proves that the program completed the specified training process. It does not, by itself, prove:

- That curriculum learning is better than shuffled data.
- That distillation improves retention on every dataset.
- That a 10-layer model is optimal.
- That the model generalizes to arbitrary unseen questions.
- That the model has human-like understanding.

Those claims require controlled comparisons and task-specific evaluation.

---

# 20. Experiments, evaluation, and scientific discipline

A small language model is an excellent environment for experimentation because many internal operations are visible in source code. But experiments are only useful if the results can be trusted.

## 20.1 Change one major variable at a time

If you change width, vocabulary, optimizer, activation, learning rate, and dataset simultaneously, you will not know which change caused the result.

A controlled experiment should record:

- Source revision or commit.
- Build type and compiler options.
- Exact command line.
- Training data and data-generation settings.
- Random seed.
- Model configuration.
- Number of optimizer steps or timed duration.
- Training and validation loss.
- Wall-clock time.
- Evaluation prompts and scores.

## 20.2 Use a validation set

Training loss measures the examples used to update the model. Validation loss measures held-out examples that do not contribute to the weight updates.

A model that memorizes training examples may show low training loss but poor validation loss.

Keep the validation data representative of the actual task. If the validation set is made from nearly identical templates, it may reward template memorization rather than generalization.

## 20.3 Separate memorization from generalization

Use multiple evaluation styles:

| Test | What it measures |
|---|---|
| Exact training prompt | Recall of a seen example |
| Same question, different wording | Robustness to paraphrasing |
| New combination of known facts | Ability to combine learned patterns |
| Held-out topic examples | Transfer within the task |
| Out-of-domain question | Whether the model appropriately handles unfamiliar input |
| Multi-turn conversation | Use of conversation history |
| Contradictory or updated fact | Whether the system uses current information correctly |

A tiny model can perform well on repeated exact templates without having learned a robust general rule.

## 20.4 Measure forgetting

When continuing training, evaluate the old model and new model on the same old-task test set. Also evaluate the new task.

Do not report only a single combined score if some facts are supposed to change over time. Label tests as:

- Stable knowledge.
- New knowledge.
- Expected-to-change knowledge.
- General language behavior.

This avoids penalizing a model for correctly updating a fact.

## 20.5 Compare replay, freezing, LoRA, and distillation

These approaches protect different things:

| Method | What is preserved | What can still change |
|---|---|---|
| Replay | Behaviors represented in replay examples | Weights throughout the trainable model |
| Freeze old layers | Existing frozen layer and embedding parameters | Newly added layers |
| LoRA | Original base parameters remain unchanged | Adapter contribution to effective weights |
| Distillation | Similarity to teacher output distributions | Student weights, subject to the penalty |

A useful experiment is to train four copies of the same starting model on the same new material:

1. New material only.
2. New material plus replay.
3. LoRA with the same data.
4. Distillation with the same data.

Keep the training budget as comparable as possible. Then measure old-task retention and new-task learning.

## 20.6 Avoid interpreting a single metric as intelligence

Loss, confidence, top-1 accuracy, retention scores, and generation quality measure different things.

- Loss measures probability assigned to correct next tokens.
- Confidence is derived from loss.
- Accuracy measures how often the most likely token is exactly correct.
- Retention tests measure performance on a fixed test set.
- Human review can reveal coherence, usefulness, and instruction-following problems not captured by token metrics.

No single number proves understanding.

## 20.7 Suggested experiment notebook

For every serious experiment, record a small report:

```text
Experiment name:
Source commit:
Build:
Command:
Training corpus:
Validation corpus:
Model shape:
Activation mode:
Optimizer:
Learning rate:
Steps / duration:
Final training loss:
Final validation loss:
Training time:
Old-task score:
New-task score:
Qualitative observations:
Conclusion:
Next experiment:
```

This is especially important for CPU experiments that may take hours. It prevents a later result from being attributed to the wrong code or configuration.

---

# 21. Source-code map and further learning

This table is the index for reading the implementation directly.

| File | What to look for | Why it matters |
|---|---|---|
| `src/main.c` | Argument parsing and program flow | Connects user options to the engine |
| `src/tui.c` | Interactive commands and settings | Shows how the same engine is exposed interactively |
| `src/sgpt.h` | Model structures and shared declarations | Defines the data passed between modules |
| `src/model.c` | Parameter layout and initialization | Shows how the network exists in memory |
| `src/model_io.c`, `src/save_load.c` | Serialization | Explains what a model file contains |
| `src/tokenizer.c` | BPE vocabulary and encoding | Converts text into model input IDs |
| `src/data.c` | Corpus loading, batching, masks, tiers | Supplies examples to training |
| `src/childes.c`, `src/doc2txt.c` | Data conversion | Prepares source documents and transcripts |
| `src/kernels_forward.c` | Embedding, normalization, matrix operations, attention, activations | Computes the network's predictions |
| `src/sparse_attention.c` | Sparse key selection | Controls which earlier positions can be attended to |
| `src/forward_backward.c` | `forward()` and `backward()` | Connects the model computation to loss and gradients |
| `src/kernels_backward.c` | Operation derivatives | Implements the chain rule for the neural-network operations |
| `src/activations.c` | Six activation functions and derivatives | Defines the MLP nonlinearities |
| `src/acts_memory.c` | Forward-pass scratch allocation | Stores values required by backpropagation |
| `src/optimizer.c` | AdamW and Muon updates | Turns gradients into parameter changes |
| `src/train.c` | Training loop, schedules, validation, checkpoints | Repeats and manages learning |
| `src/stacking.c` | Progressive layer growth | Adds model depth |
| `src/lora.c` | Adapter parameters and updates | Fine-tunes without changing base weights |
| `src/distill.c` | Teacher snapshot and distillation support | Adds a retention-oriented training objective |
| `src/kv_generate.c` | KV cache, sampling, talk and completion | Uses the trained model to generate text |
| `src/facts.c` | SQLite fact matching | Retrieves selected facts at inference time |
| `src/analyze.c` | Hidden-unit ablation | Measures model reliance on individual units |
| `src/selftest.c` | Numerical and structural checks | Verifies important implementation invariants |

## 21.1 Recommended source-reading order

If you are learning how language models work, read the code in this order:

1. `sgpt.h` — understand the vocabulary of the code and the model structures.
2. `tokenizer.c` — understand how text becomes integer IDs.
3. `model.c` — understand how the model's parameters are allocated.
4. `kernels_forward.c` — follow a token through the network.
5. `activations.c` — study the nonlinear transformations.
6. `forward_backward.c` — connect predictions to loss and gradients.
7. `kernels_backward.c` — follow the chain rule through the operations.
8. `optimizer.c` — see how gradients change weights.
9. `train.c` — see how all the steps repeat.
10. `kv_generate.c` — see how the trained network generates new text.
11. `selftest.c` — see how the implementation checks its own mathematics.

## 21.2 Original diagrams included in this manual

The diagrams added to this edition are in `docs/images/manual/`. The repository's existing SVG illustrations are referenced using relative paths so they render directly on GitHub and in Markdown viewers that support SVG:

- `docs/images/ideas_map.svg` — architecture and file relationships.
- `docs/images/training_step.svg` — training-step flow.
- `docs/images/stacking.svg` — progressive layer growth.
- `docs/images/lora.svg` — low-rank adaptation.
- `docs/images/lora_where.svg` — where adapters are applied.
- `docs/images/freeze_layers.svg` — freezing during model growth.
- `docs/images/facts.svg` — retrieval from the facts database.
- `docs/images/curriculum.svg` — curriculum tiers.
- `docs/images/distill.svg` — teacher/student self-distillation.

If you move this manual, preserve the `docs/images/` folder relative to it. If you view the file outside the repository, the images will not render unless those assets are copied alongside it.

## 21.3 Final perspective

The most important idea to take away is that a language model is not one mysterious algorithm. It is a sequence of understandable operations:

1. Text is converted into token IDs.
2. Token IDs are converted into vectors.
3. Attention lets positions exchange information.
4. MLPs transform those representations using nonlinear activations.
5. The output layer produces next-token scores.
6. Cross-entropy measures prediction error.
7. Backpropagation calculates how the parameters contributed to that error.
8. An optimizer adjusts the parameters.
9. Repeating this process changes the model's predictions.
10. Generation uses those learned predictions one token at a time.

Every major step has a corresponding source file in this repository. The purpose of this manual is to make those connections visible, so the code can be read as an implementation of the ideas rather than as a collection of unrelated C functions.


---

# Making training faster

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

---

# Looking inside the model and better replies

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

---

# Learning report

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

---

# Glossary

| Word | Plain meaning |
|---|---|
| Activation function | A simple curve applied to numbers inside the MLP so it can learn non-straight-line patterns |
| Adapter (LoRA) | A small add-on set of weights trained instead of the main model |
| Attention | The part that lets a token collect information from earlier tokens |
| Backpropagation | Working out how each weight contributed to the error |
| Batch | The examples processed together for a step |
| BPE | A method that joins frequent pairs of pieces into larger tokens |
| Checkpoint | A copy of the model saved during training |
| Context length | How many tokens the model can consider at once |
| Curriculum | Training on easier material first |
| Distillation | Penalizing a model for drifting from an earlier copy of itself |
| Embedding | The list of numbers that represents a token |
| Epoch | One full pass over the training data |
| Gradient | The direction and strength of change that would raise the loss |
| Inference | Using a trained model to generate text |
| Learning rate | How large each correction is |
| Logits | Raw scores before they become probabilities |
| Loss | A number for how wrong the predictions are; lower is better |
| MLP | The small two-layer network inside each block |
| Optimizer | The rule that turns gradients into weight changes |
| Overfitting | Memorizing the training text without handling new text well |
| Parameter / weight | One learned number |
| Softmax | Turns scores into probabilities that add to 100% |
| Tier | One curriculum file, holding material of one difficulty level |
| Token | A piece of text the model treats as one unit |
| Validation data | Text kept aside to check the model, never trained on |
