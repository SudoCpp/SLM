#!/usr/bin/env python3
"""Ask a model the first question of each held-out conversation and count replies that match exactly.

    python3 tools/holdout_test.py MODEL.bin OUT.txt.test.txt [--limit 100] [--program bin/stacked_gpt]"""
import argparse, random, subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("model"); p.add_argument("testfile"); p.add_argument("--limit", type=int, default=100)
p.add_argument("--program", default="bin/stacked_gpt")
args = p.parse_args()
blocks = [b.split("\n") for b in open(args.testfile).read().split("\n\n") if b.startswith("User: ")]
random.Random(1).shuffle(blocks)
right = total = 0
for lines in blocks[: args.limit]:
    if len(lines) < 2 or not lines[1].startswith("Assistant: "):
        continue
    out = subprocess.run([args.program, "--load", args.model, "--talk", "--temp", "0"], input=lines[0][6:] + "\n",
                         capture_output=True, text=True, timeout=120).stdout
    reply = out.split("You: Assistant:", 1)[-1].split("\nYou:")[0].strip()
    total += 1
    right += reply == lines[1][11:].strip()
print(f"held-out wordings answered exactly: {right}/{total}")
