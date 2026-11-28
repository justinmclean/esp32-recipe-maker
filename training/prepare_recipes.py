#!/usr/bin/env python3
"""Turn the converted recipes into the token bins esp32-ai's train.py reads.

Same output as research/tinystories/prepare.py (byte-level BPE, uint16 train.bin and
val.bin, tokenizer.json), but from our recipes file, shuffled first: the file is grouped
by source website, so an unshuffled split would put one site in validation.

Run with the esp32-ai environment:
    $ESP32AI/.venv/bin/python training/prepare_recipes.py data/recipes_alpha.txt \
        $ESP32AI/data/recipes --vocab 8192 --boost data/recipes_alpha.txt.au.txt
Then train with ESP32AI_DATA=$ESP32AI/data/recipes. If the output folder already has a
tokenizer.json it is reused (prepare_data.sh copies in the published one, so the token
ids match the firmware's vocab.h and picks.h); otherwise a new one is trained.
"""
import argparse
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"
VAL_FRACTION = 0.005


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recipes")
    ap.add_argument("out_root")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--boost", help="recipes to repeat in training (convert_recipenlg's .au.txt)")
    ap.add_argument("--boost-repeat", type=int, default=3, help="times each boosted recipe appears")
    args = ap.parse_args()

    out = Path(args.out_root).expanduser() / f"vocab-{args.vocab}"
    out.mkdir(parents=True, exist_ok=True)

    def read(path):
        return [d.strip() for d in open(path, encoding="ascii").read().split(EOT) if d.strip()]

    rng = random.Random(args.seed)
    docs = read(args.recipes)
    rng.shuffle(docs)
    # Hold out validation recipes first, so repeated recipes never leak into it.
    n_val_docs = max(1, int(len(docs) * VAL_FRACTION))
    val_docs, train_docs = docs[:n_val_docs], docs[n_val_docs:]
    extra = []
    if args.boost:
        held = set(val_docs)
        boost = [d for d in read(args.boost) if d not in held]
        extra = boost * (args.boost_repeat - 1)
        print(f"boost: {len(boost):,} recipes, {args.boost_repeat} copies each")
    train_docs = train_docs + extra
    rng.shuffle(train_docs)
    print(f"{len(docs):,} recipes, {len(train_docs):,} training documents, {len(val_docs):,} validation")

    tok_path = out / "tokenizer.json"
    if tok_path.exists():
        print(f"already have {tok_path}")
        tok = Tokenizer.from_file(str(tok_path))
    else:
        print(f"training BPE vocab={args.vocab}...")
        tok = Tokenizer(models.BPE(unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=args.vocab,
            special_tokens=[EOT],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        # About 40 MB of text is plenty for the merges, as in prepare.py.
        sample, size = [], 0
        for d in docs:
            sample.append(d)
            size += len(d)
            if size > 40 * 1024 * 1024:
                break
        tok.train_from_iterator(sample, trainer=trainer)
        tok.save(str(tok_path))
    eot = tok.token_to_id(EOT)

    print("encoding...")

    def encode(ds):
        ids = []
        for i in range(0, len(ds), 20000):
            for enc in tok.encode_batch(ds[i:i + 20000]):
                ids.extend(enc.ids)
                ids.append(eot)
        arr = np.array(ids, dtype=np.uint16)
        assert arr.max() < args.vocab
        return arr

    train, val = encode(train_docs), encode(val_docs)
    train.tofile(out / "train.bin")
    val.tofile(out / "val.bin")
    chars = sum(len(d) for d in train_docs)
    print(f"train {len(train):,} tokens / val {len(val):,} tokens")
    print(f"compression: {chars / len(train):.2f} chars/token, "
          f"{len(train) / len(train_docs):.0f} tokens per recipe on average")
    for w in ["pumpkin", "garlic", "simmer", "capsicum", "coriander", "tbsp", "180C",
              "Ingredients:", "Method:"]:
        print(f"  {w!r}: {len(tok.encode(' ' + w).ids)} tokens")


if __name__ == "__main__":
    main()
