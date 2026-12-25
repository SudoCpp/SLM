#!/usr/bin/env python3
"""Reword the questions in a training file, and hold some wordings back for testing.

    python3 tools/paraphrase.py IN.txt OUT.txt [--copies 8] [--holdout 0.2] [--seed 1]

IN is User:/Assistant: text with a blank line between conversations. Only the User lines are changed; replies stay the
same. OUT gets the original conversations plus reworded copies. With --holdout, some wordings are written to
OUT.test.txt instead and never appear in OUT, so tools/holdout_test.py can check them.

These are simple rules, so the variety is limited: they recombine wording, they do not invent new ways of asking.
--prompt prints a request you can paste into a chat model to get richer paraphrases."""
import argparse, random, re

OPENERS = ["", "", "Hey. ", "Please tell me. ", "I have a question. ", "Quick question. ", "Can I ask something? ", "So, ", "Okay. "]
CLOSERS = ["", "", "", " Please.", " Thanks.", " I want to know."]
# (pattern, choices): one choice replaces the match. Keep the meaning the same when you add to this list.
SWAPS = [
    (r"\bHow do I\b", ["How can I", "What is the way to", "Tell me how to", "How would I", "I need to know how to"]),
    (r"\bHow are you\b", ["How are you today", "How have you been", "Are you okay"]),
    (r"\bWhat is\b", ["What's", "Tell me", "Do you know what is"]),
    (r"\bAre you\b", ["Are you really", "Could you be", "Tell me if you are"]),
    (r"\bHelp me\b", ["Can you help me", "I want to", "Show me how to"]),
    (r"\bTell me\b", ["Show me", "Explain to me", "I want to hear"]),
    (r"\bWrite\b", ["Give me", "Show me", "I need", "Please write"]),
    (r"\bhuman\b", ["a human", "a person", "a real person"]),
    (r"\bfriend\b", ["pal", "buddy", "classmate"]),
    (r"\bmake\b", ["create", "prepare"]),
    (r"\bI am\b", ["I'm"]), (r"\bdo not\b", ["don't"]), (r"\bYou are\b", ["You're", "I think you are"]),
]

def reword(question, r):
    text = question
    for pattern, choices in SWAPS:
        if re.search(pattern, text) and r.random() < 0.5:
            text = re.sub(pattern, lambda m: r.choice(choices), text, count=1)
    opener = r.choice(OPENERS)
    text = opener + text + r.choice(CLOSERS)
    if r.random() < 0.15:
        text = text.lower()
    if r.random() < 0.15:
        text = text.rstrip(".?")
    return text

def read_conversations(path):
    blocks = [b.strip("\n") for b in open(path).read().split("\n\n")]
    return list(dict.fromkeys(b for b in blocks if "User:" in b))          # drop exact repeats, keep order

def rebuild(block, r):
    return "\n".join("User: " + reword(line[6:], r) if line.startswith("User: ") else line for line in block.split("\n"))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input"); p.add_argument("output")
    p.add_argument("--copies", type=int, default=8); p.add_argument("--holdout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--prompt", action="store_true")
    args = p.parse_args()
    r = random.Random(args.seed)
    conversations = read_conversations(args.input)
    if args.prompt:
        questions = list(dict.fromkeys(line[6:] for c in conversations for line in c.split("\n") if line.startswith("User: ")))
        print("Rewrite each question below in 10 different natural ways with the same meaning. One per line, no numbering:")
        print("\n".join(questions[:50]))
    train, test = list(conversations), []
    for block in conversations:
        variants = [v for v in dict.fromkeys(rebuild(block, r) for _ in range(args.copies)) if v != block]
        held = int(round(len(variants) * args.holdout))
        test += variants[:held]; train += variants[held:]
    train_set = set(train)
    test = [t for t in dict.fromkeys(test) if t not in train_set]
    r.shuffle(train)
    open(args.output, "w").write("".join(c + "\n\n" for c in train))
    print(f"{args.output}: {len(conversations)} distinct conversations became {len(train)}")
    if args.holdout > 0:
        open(args.output + ".test.txt", "w").write("".join(c + "\n\n" for c in test))
        print(f"{args.output}.test.txt: {len(test)} held-out conversations")
