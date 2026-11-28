#!/usr/bin/env python3
"""Check a trained recipe model follows the Main: and Dish: picks.

For each pick, generate N recipes (top-k 40, temperature 0.8, as on the device) and count:
  layout  - has Ingredients: and Method: and ends with <|endoftext|> within the token limit
  main    - the picked ingredient is in the ingredient list (not just the title)
  dish    - the title matches the picked dish type (for "dinner": no other dish keyword)
  repeats - the ingredient list names the same ingredient twice
  method strays - a method step names an ingredient the list does not have (real recipes: 10.7%,
                  with the words in method_words.txt)
  list repeats - a method step lists the same item twice: "salt, allspice, and allspice" (real: 0.4%)

Run with the esp32-ai environment from the esp32-ai checkout:
    cd $ESP32AI && PYTHONPATH=src .venv/bin/python \
        <repo>/training/pick_test.py runs/ple-recipes-s0.pt \
        data/recipes/vocab-8192/tokenizer.json --temperature 0.7
"""
import argparse
import re
import resource
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_recipenlg import CAN_G, CAN_ML, CAN_RX, CANNED_CREAM, DISHES, MAINS, DEFAULT_DISH, SWEET_MAINS, find_key  # noqa: E402
from model import Config, TinyLM  # noqa: E402

# One pick for every kind of dish (pies and bakes included, where US cream soups live),
# plus mushroom salad, which used to get pasta.
PICKS = [("pumpkin", "soup"), ("potato", "salad"), ("chicken", "curry"), ("beef", "stir-fry"),
         ("pasta", "pasta"), ("beef", "stew"), ("beef", "pie"), ("lamb", "roast"),
         ("pork", "bbq"), ("fish", "patties"), ("chocolate", "dessert"), ("chicken", "anything"),
         ("mushroom", "salad")]


KEY_SKIP = set("""cup cups c tsp tbsp teaspoon teaspoons tablespoon tablespoons g kg ml litre litres
l can cans tin tins pkg package packages jar jars bunch pinch dash handful slice slices piece pieces
x of a an the large medium small fresh dried chopped finely roughly minced diced sliced grated ground
crushed shredded cubed peeled cooked frozen thinly about plus extra more to taste optional and or for
lb leaves leaf sprig sprigs clove cloves stalk stalks head whole ripe lean boneless skinless""".split())


def ingredient_key(line):
    """'- 1/4 cup chopped fresh coriander, to serve' -> 'coriander'."""
    words = re.sub(r"\([^)]*\)", "", line[2:].split(",")[0].lower()).split()
    return " ".join(w for w in words if w not in KEY_SKIP and not re.match(r"^[\d/\-.]", w)) or line


# Ingredient words a method step can name. A method that names one the list does not
# have ("add the bacon" with no bacon listed) has strayed from its own ingredients.
# Generic words (salt, oil, water, sauce, mixture) are left out: methods use them loosely.
METHOD_WORDS = {w for line in open(Path(__file__).resolve().parent / "method_words.txt")
                if not line.startswith("#") for w in line.split()}


def singular(w):
    """noodles -> noodle, berries -> berry, tomatoes -> tomato, peas -> pea."""
    for cand in (w, w[:-3] + "y" if w.endswith("ies") else None, w[:-2] if w.endswith("es") else None,
                 w[:-1] if w.endswith("s") else None):
        if cand and cand in METHOD_WORDS:
            return cand
    return None


def list_repeat(method):
    """The same item twice in one list in a method step: "salt, allspice, and allspice"."""
    for sent in re.split(r"[.\n!?;:]", method.lower()):
        items = [re.sub(r"^(the|a|an|some|remaining|more)\s+", "", i.strip())
                 for i in re.split(r",|\band\b|\bor\b|&", sent)]
        items = [i for i in items if 1 <= len(i.split()) <= 3]
        if len(items) != len(set(items)):
            return True
    return False


SERVING = re.compile(r"serv|garnish|accompan|top with|topped with|if desired|if you like|optional|or ")


def method_strays(ings, method):
    """Ingredient words the method names that the ingredient list never mentions."""
    have = ings.lower()
    out = set()
    # Serving notes ("serve with rice", "top with cream if desired") name extras on purpose.
    steps = [x for x in re.split(r"(?<=[.!?])\s+|\n", method.lower()) if not SERVING.search(x)]
    for w in re.findall(r"[a-z]+", " ".join(steps)):
        stem = singular(w)
        if stem and stem not in have and w not in have:
            out.add(stem)
    # "cream the butter", "mince the garlic", olive oil listed as oil, "pasta" or "fish"
    # for a named kind (linguine, cod), "pastry" for a pastry case: not mistakes.
    return out - {"cream", "mince", "olive", "pasta", "fish", "pastry"}


def rss_gb():
    # ru_maxrss is in bytes on macOS (kilobytes on Linux).
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == "darwin" else r / 2**20


@torch.no_grad()
def generate(model, idx, max_new, max_gb, temperature=0.8, top_k=40):
    """model.generate with a memory check on every token."""
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.cfg.seq_len:])
        logits = logits[:, -1, :] / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        idx = torch.cat([idx, torch.multinomial(torch.softmax(logits, -1), 1)], dim=1)
        if rss_gb() > max_gb:
            raise SystemExit(f"stopped: memory use passed {max_gb} GB")
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("tokenizer")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=220)
    ap.add_argument("--show", type=int, default=1, help="recipes to print per pick")
    ap.add_argument("--seed", type=int, default=0)
    # CPU by default. On MPS every generated token is a new sequence length, and MPS
    # builds and keeps a graph for each one: the first version of this script grew to
    # 18 GB, filled the disk with swap and graph files, and panicked a 16 GB Mac.
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-gb", type=float, default=4.0, help="stop if memory use passes this")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--picks", default="", help='e.g. "mushroom:salad,beef:curry" (default: the 8 test picks)')
    ap.add_argument("--watch", default="",
                    help='comma-separated words that should not appear, e.g. "spaghetti,pasta"')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device
    ck = torch.load(args.run, map_location=device, weights_only=False)
    model = TinyLM(Config(**ck["cfg"])).to(device).eval()
    model.load_state_dict(ck["state"])
    tok = Tokenizer.from_file(args.tokenizer)
    eot = "<|endoftext|>"

    totals = [0, 0, 0]
    t0 = time.time()
    picks = [tuple(x.split(":")) for x in args.picks.split(",")] if args.picks else PICKS
    watch = [w.strip().lower() for w in args.watch.split(",") if w.strip()]
    watched = repeats = strays = canned = listrep = oddcan = 0
    for main, dish in picks:
        prompt = f"Main: {main}\nDish: {dish}\nTitle:"
        ids = torch.tensor([tok.encode(prompt).ids] * args.n, device=device)
        out = generate(model, ids, args.tokens, args.max_gb, args.temperature)
        layout = got_main = got_dish = bad = rep = stray = 0
        shown = 0
        for row in out.tolist():
            # decode() drops special tokens, so look for the end-of-recipe id itself and
            # cut there, as the device does.
            eot_id = tok.token_to_id(eot)
            done = eot_id in row
            text = tok.decode(row[:row.index(eot_id)] if done else row)
            title = text.split("Title:", 1)[1].split("\n", 1)[0] if "Title:" in text else ""
            ings = text.split("Ingredients:", 1)[1].split("Method:", 1)[0] if "Ingredients:" in text else ""
            layout += done and "Ingredients:" in text and "Method:" in text
            # The main ingredient must be in the ingredient list: a "Beef Pie" made with
            # chicken and turkey has beef only in its title.
            got_main += find_key({main: MAINS[main]}, ings) is not None
            d = find_key(DISHES, title)
            # The converter files a sweet main's recipe under dessert when its title names
            # no dish (chocolate truffles, banana bread), so count those as dessert too.
            got_dish += (d == dish) or (d is None and (dish == DEFAULT_DISH or
                                                       (dish == "dessert" and main in SWEET_MAINS)))
            bad += any(re.search(r"\b" + re.escape(w), text.lower()) for w in watch)
            keys = [ingredient_key(l) for l in ings.splitlines() if l.startswith("- ")]
            rep += len(keys) != len(set(keys))
            meth = text.split("Method:", 1)[1] if "Method:" in text else ""
            stray += bool(done and method_strays(ings, meth))
            canned += bool(CANNED_CREAM.search(text))
            listrep += bool(done and list_repeat(meth))
            oddcan += any(float(m.group(1)) not in (CAN_ML if m.group(2).lower() == "ml" else CAN_G)
                          or m.group(2).lower() not in ("g", "ml") for m in CAN_RX.finditer(ings))
            if shown < args.show:
                print(text.strip(), "\n")
                shown += 1
        print(f"== {main} {dish}: layout {layout}/{args.n}  main {got_main}/{args.n}  "
              f"dish {got_dish}/{args.n}  repeats {rep}/{args.n}  method strays {stray}/{args.n}" +
              (f"  watched words {bad}/{args.n}" if watch else "") + "\n")
        watched += bad
        repeats += rep
        strays += stray
        totals[0] += layout
        totals[1] += got_main
        totals[2] += got_dish
    n = args.n * len(picks)
    print(f"TOTAL at temperature {args.temperature}: layout {totals[0]}/{n}  main {totals[1]}/{n}  "
          f"dish {totals[2]}/{n}  repeats {repeats}/{n}  method strays {strays}/{n}  list repeats {listrep}/{n}  odd can sizes {oddcan}/{n}  canned cream {canned}/{n}" + (f"  watched words {watched}/{n}" if watch else ""))
    print(f"peak memory {rss_gb():.2f} GB, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
