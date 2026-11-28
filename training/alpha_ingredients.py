#!/usr/bin/env python3
"""Sort each recipe's ingredient list alphabetically by ingredient name.

An experiment: with sorted lists, the model only has to compare each ingredient with the
one above it to avoid listing something twice.

    python3 training/alpha_ingredients.py data/recipes.txt data/recipes_alpha.txt --drop-repeats
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pick_test import ingredient_key  # noqa: E402  (same key the repeat test uses)

EOT = "<|endoftext|>"


def sort_recipe(r):
    head, rest = r.split("Ingredients:\n", 1)
    ings, method = rest.split("Method:", 1)
    lines = [l for l in ings.splitlines() if l.strip()]
    lines.sort(key=lambda l: (ingredient_key(l), l))
    return head + "Ingredients:\n" + "\n".join(lines) + "\nMethod:" + method


def has_repeat(r):
    ings = r.split("Ingredients:\n", 1)[1].split("Method:", 1)[0]
    keys = [ingredient_key(l) for l in ings.splitlines() if l.startswith("- ")]
    return len(keys) != len(set(keys))


def main():
    # --drop-repeats: leave out recipes that list an ingredient twice (flour for the
    # batter and flour for dusting), so every training list is strictly A to Z.
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    drop = "--drop-repeats" in sys.argv
    src, dst = args
    recs = [r for r in open(src, encoding="ascii").read().split(EOT + "\n") if r.strip()]
    kept = 0
    with open(dst, "w", encoding="ascii") as f:
        for r in recs:
            if drop and has_repeat(r):
                continue
            f.write(sort_recipe(r) + EOT + "\n")
            kept += 1
    print(f"sorted {kept:,} of {len(recs):,} recipes into {dst}")


if __name__ == "__main__":
    main()
