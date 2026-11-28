#!/usr/bin/env python3
"""Audit a converted recipe file for anything still American, odd or branded.

Unlike check_data.py, which counts known problems, this lists what is there so new
problems show up: US terms and spellings with counts, every unit that follows a number,
the most common capitalised words in ingredient lists (brands), and -ize spellings.

    python3 training/audit_data.py data/recipes_alpha.txt > data/audit.txt
"""
import collections
import re
import sys

EOT = "<|endoftext|>"

# US words and spellings with an Australian equivalent (or none). Counted, not changed.
US_TERMS = """tomato sauce|ketchup|catsup|broth|bouillon|graham cracker|graham crackers|
molasses|corn syrup|superfine sugar|canadian bacon|hot dogs?|frankfurters?|rutabaga|
navy beans|lima beans|fava beans|beets|shortening|whole wheat|monterey jack|colby|
pie crust|pie shell|aluminum|parchment paper|jelly roll|sheet pan|candy|candies|
cantaloupe|swiss chard|popsicle|french fries|fries|hamburger|hamburgers|sherbet|
grape jelly|jelly|zucchini|eggplant|cilantro|scallions?|arugula|romaine|skillet|broil|
ground beef|ground chuck|ground round|ground turkey|ground pork|stick of butter|
sticks of butter|cookie|cookies|biscuit|biscuits|frosting|powdered sugar|heavy cream|
half and half|half-and-half|all-purpose|cornstarch|baking soda|confectioners|
gray|fiber|yogurt|donut|donuts|omelet|mold|molds|savory|favorite|color|colors|flavor|
flavors|center|liter|liters|chili|chilies|chiles|cheesecloth|plastic wrap|wax paper|
waxed paper|crock|crockpot|stovetop|stove top|burner|zest|pinto beans|great northern|
cool whip|velveeta|kraft|bisquick|jell-o|jello|ranch|old bay|crisco|pam|
cooking spray|nonstick spray|sweet potato|yam|yams|cornmeal|grits|cracker crumbs|
saltines?|oyster crackers|oleo|margarine|tater|velveeta|smucker|nestle|hershey|
heinz|hellmann|best foods|land o lakes|philadelphia|kikkoman|tabasco|lawry|mccormick|
mrs\\. dash|accent|msg|half & half|cup cake|cupcake|cupcakes|muffin tin|tube pan|
bundt|springform|loaf pan|casserole dish|dutch oven|saucepan|stockpot""".replace("\n", "").split("|")


def main():
    recs = [r for r in open(sys.argv[1], encoding="ascii").read().split(EOT + "\n") if r.strip()]
    n = len(recs)
    low = [r.lower() for r in recs]
    print(f"{n:,} recipes\n")

    print("== US terms and spellings: recipes containing each (most first)")
    counts = []
    for t in US_TERMS:
        rx = re.compile(r"\b" + t + r"\b")
        counts.append((sum(1 for r in low if rx.search(r)), t))
    for c, t in sorted(counts, reverse=True):
        if c:
            print(f"  {c:7,}  {t}")

    print("\n== Units: the word after a number in ingredient lines (top 80)")
    units = collections.Counter()
    for r in recs:
        for line in r.split("Method:")[0].splitlines():
            if line.startswith("- "):
                m = re.match(r"- (?:\d+(?:[./-]\d+)?\s?)+(?:\([^)]*\)\s)?([A-Za-z.]+)", line)
                if m:
                    units[m.group(1).lower()] += 1
    for w, c in units.most_common(80):
        print(f"  {c:7,}  {w}")

    print("\n== Capitalised words inside ingredient lines (brands?), top 80")
    caps = collections.Counter()
    for r in recs:
        for line in r.split("Method:")[0].splitlines():
            if line.startswith("- "):
                for w in re.findall(r"(?<=\s)[A-Z][a-zA-Z']{2,}", line[2:]):
                    caps[w] += 1
    for w, c in caps.most_common(80):
        print(f"  {c:7,}  {w}")

    print("\n== -ize spellings (Australian: -ise), top 40")
    ize = collections.Counter(w for r in low for w in re.findall(r"\b[a-z]+iz(?:e|es|ed|ing|er|ers)\b", r))
    for w, c in ize.most_common(40):
        if w not in ("size", "sizes", "sized", "prize", "prizes", "seize", "maize"):
            print(f"  {c:7,}  {w}")


if __name__ == "__main__":
    main()
