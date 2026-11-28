#!/usr/bin/env python3
"""Count anything in a converted recipe file that the converter should have removed.

    python3 training/check_data.py data/recipes_alpha.txt
"""
import re
import sys

EOT = "<|endoftext|>"
CREAM_SOUP = re.compile(r"cream (?:of )?(?:mushroom|chicken|celery) soup", re.I)
CHECKS = {
    "double numbered steps": re.compile(r"^\d+\. \d+[.)] ", re.M),
    "brand marks": re.compile(r"\(R\)|[A-Za-z]TM\b"),
    "Fahrenheit": re.compile(r"\d ?(?:\*|degrees ?)F\b|\dF\b"),
    "asterisks": re.compile(r"\*"),
    "pounds or ounces": re.compile(r"\d\s*(?:lbs?|pounds?|oz|ounces?)\b", re.I),
    # "1 can light cream": cream on its own does not come in a can.
    "canned plain cream": re.compile(
        r"^- .*\bcans?\b(?:\s*\([^)]*\))?\s+(?:of\s+)?(?:light |heavy |thickened |whipping |pouring |"
        r"single |double )?cream\b(?! of| style|-style| soup| cheese| condensed)", re.I | re.M),
}

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from convert_recipenlg import CAN_G, CAN_ML, CAN_RX, PACK_G, PACK_ML, PACK_RX  # noqa: E402


def odd_size(r):
    """A can or packet size that is not one sold in Australia."""
    for rx, grams, mls in ((CAN_RX, CAN_G, CAN_ML), (PACK_RX, PACK_G, PACK_ML)):
        for m in rx.finditer(r):
            n, unit = float(m.group(1)), m.group(2).lower()
            n *= 1000 if unit in ("kg", "litre", "litres") else 1
            if n not in (mls if unit in ("ml", "litre", "litres") else grams):
                return True
    return False


recs = [r for r in open(sys.argv[1], encoding="ascii").read().split(EOT + "\n") if r.strip()]
print(f"{len(recs):,} recipes")
for name, rx in CHECKS.items():
    hits = [r for r in recs if rx.search(r)]
    print(f"  {name}: {len(hits)}")
    for r in hits[:3]:
        m = rx.search(r)
        print("      ", r[max(0, m.start() - 40):m.end() + 30].replace("\n", " | "))
print(f"  odd can or packet sizes: {sum(odd_size(r) for r in recs)}")
soup = [r for r in recs if CREAM_SOUP.search(r)]
salad = [r for r in soup if "Dish: salad" in r]
print(f"  cream soups (allowed): {len(soup)}, in salads (should be 0): {len(salad)}")
