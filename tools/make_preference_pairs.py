#!/usr/bin/env python3
"""Turn User:/Assistant: conversations into Good/Bad pairs for --prefer. The bad reply is a real reply to a DIFFERENT
question, which teaches "answer the question that was asked". For other lessons, write the pairs by hand.

    python3 tools/make_preference_pairs.py IN.txt OUT.pairs [--limit 500] [--seed 1]"""
import argparse, random

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("input"); p.add_argument("output"); p.add_argument("--limit", type=int, default=500); p.add_argument("--seed", type=int, default=1)
args = p.parse_args()
r = random.Random(args.seed)
pairs = []
for block in open(args.input).read().split("\n\n"):
    lines = block.split("\n")
    if len(lines) >= 2 and lines[0].startswith("User: ") and lines[1].startswith("Assistant: "):
        pairs.append((lines[0][6:], lines[1][11:]))
replies = sorted({a for _, a in pairs})
r.shuffle(pairs)
with open(args.output, "w") as out:
    for question, good in pairs[: args.limit]:
        bad = r.choice([a for a in replies if a != good])
        out.write(f"User: {question}\nGood: {good}\nBad: {bad}\n\n")
print(f"{args.output}: {min(len(pairs), args.limit)} pairs")
