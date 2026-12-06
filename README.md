# ESP32 Recipe Maker

A small model on an ESP32-S3 that writes new recipes, in Australian style, on the M5Stack
CoreS3. Pick a main ingredient and a kind of dish, and watch a recipe nobody has written
before appear in 20 to 30 seconds, with nothing off the chip.

| Pick a main | Pick a dish | A recipe | Another |
|---|---|---|---|
| ![](docs/pick-main.png) | ![](docs/pick-dish.png) | ![](docs/recipe.png) | ![](docs/recipe-2.png) |

The recipes are made up by a 4 MB model: they read like recipes and usually hang together,
but check quantities and cooking times before you cook one.

## The model

The trained model is in this repo: **`firmware/model/model.bin`** (4.2 MB), with
`firmware/model/tokenizer.json`. Clone the repo and you have everything needed to run it:
on a computer, a CoreS3, or any ESP32-S3 with PSRAM (see [Run it](#run-it)).

The same files, with a model card and the full-precision weights for fine-tuning
(`recipe-maker.safetensors`, 33 MB), are on Hugging Face:
[jmclean/esp32-recipe-maker](https://huggingface.co/jmclean/esp32-recipe-maker).
`training/weights.py` turns those weights into a checkpoint training can start from.

`model.bin` is the device format: 4-bit weights in the layout from
[slvDev/esp32-ai](https://github.com/slvDev/esp32-ai). The inference code in
`firmware/src` (`llm.h`, `llm_s3.h` and `llm_s3_dot.S`) is from
[justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai) at commit `074f6bd`,
which adds the ESP32-S3's vector instructions, a quantised attention cache and the second
core: 6.2 tokens a second became 9.7. Sending only the rows of the screen that changed,
instead of the whole view, took it to about 17.

## How it works

- **A recipe is text:** the device feeds the model `Main: pumpkin`, `Dish: soup` and
  `Title:`, and the model writes the rest (title, ingredients, method) one token at a
  time, at about 17 tokens a second.
- **The model** has 8.2 million parameters, but most are lookup tables: 6.3 million are
  per-layer embeddings and 0.8 million the token embedding, read straight from flash.
  The 1.1 million in the transformer core (6 layers, width 96) do the work, on the
  ESP32-S3's vector instructions, with 200 KB of them in internal RAM. This layout is the
  point of
  [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai).
- **Trained on RecipeNLG** (2.2 million recipes from US websites), converted to
  Australian style: metric units and standard can sizes, Australian names (capsicum,
  coriander, spring onions, thickened cream), Australian spelling, and Celsius. 191,930
  recipes are kept, each filed under one of 14 mains and 12 kinds of dish; the 5,496 from
  Australian websites count three times.
- **Most of RecipeNLG is dropped**, about half for being too American and half for other
  reasons:

  | Dropped because | Share |
  |---|---|
  | From cookbooks.com (an old US community cookbook site) or kraftrecipes.com | 42% |
  | No main ingredient from the picker (breads, biscuits, drinks, sauces...) | 29% |
  | Too long for the model's 256-token window | 9% |
  | No proper method, or more than 10 steps | 6% |
  | Built on US convenience products (cake mixes, ranch, cream soups in salads) | 5% |
  | Other checks (all caps, footnotes, adverts, huge batches) | 1% |
  | **Kept** | **9%** |

- **Ingredients are listed A to Z**, which makes it easier for the model to avoid listing
  something twice.
- **Three extra penalties in training** push the model away from common mistakes:
  listing an ingredient twice, a method using ingredients the list doesn't have, and
  repeating a word within a list in a method step.

### How good is it?

Checked with `training/pick_test.py`: 20 recipes for each of 13 picks covering every kind
of dish (260 recipes), at the device's temperature of 0.7:

| | Recipes |
|---|---|
| Layout right (title, ingredients, method) | 252 of 260 |
| Main ingredient in the ingredient list | 240 of 260 (92%) |
| Method uses an ingredient the list lacks | 13 of 260 (5%) |
| An ingredient listed twice | 13 of 260 (5%) |

The weakest pick is mushroom salad, where the list often leaves out the mushrooms. Slips
that a word count can't catch still happen: an odd ingredient (a bottle of tomato sauce in
a soup), or a method that forgets to add something from the list.

## Run it

### On a computer (no ESP32 needed)

`host/recipe.c` loads the same model file and runs the same inference code as the device,
with the same 8-bit arithmetic and sampling. It only needs a C compiler. From the repo
root:

```bash
cc -O2 -o recipe host/recipe.c -lm
```

```bash
./recipe pumpkin soup
```

`./recipe chicken curry -n 3` writes three, `-t 0.8` sets the temperature and `-s 7` the
seed. `./recipe --list` shows the mains and dishes, and which pairs have enough training
recipes to use.

### On an M5Stack CoreS3 (screen and touch)

Needs [PlatformIO](https://platformio.org). From `firmware/`:

```bash
pio run -e m5stack-cores3 -t upload_model
```

```bash
pio run -e m5stack-cores3 -t upload
```

The model goes into flash at 0x190000, at the start of the `model` partition in
`partitions.csv`. [ESP32 Sprite Maker](https://github.com/justinmclean/esp32-sprite-maker)
and [ESP32 Card Maker](https://github.com/justinmclean/esp32-card-maker) put their models
further into the same partition, so all three can be on the device at once. Over serial
(115200) you can also type a pick (`pumpkin soup`), `again` or `new`;
`tools/screenshot.py` saves the screen.

### On any ESP32-S3 board with PSRAM (no screen)

The `esp32s3-headless` build is for ESP32-S3 boards with 8 MB of flash and PSRAM, such as
an ESP32-S3-DevKitC-1 N8R8 (for quad PSRAM boards, set `memory_type` to `qio_qspi` in
`platformio.ini`). PSRAM holds the model's working memory: the 8-bit core and the
attention cache come to about 3 MB.

```bash
pio run -e esp32s3-headless -t upload_model
```

```bash
pio run -e esp32s3-headless -t upload
```

Then type a pick over serial (`chicken curry`) and the recipe comes back as it is
written. On a CoreS3 this build writes about 18.5 tokens a second; other ESP32-S3 boards at
240 MHz should be similar, but PSRAM speed varies between boards.

## Train it yourself

1. Clone [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai), a fork of
   [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) with the training options this
   needs (another data folder, starting from saved weights, and the three penalties), check
   out commit `8f00ca5`, the one this model was trained with, and set up its environment.
   The same changes are in `training/esp32-ai.patch`, for applying to slvDev's commit
   `52ebcbb` yourself.

   ```bash
   git clone https://github.com/justinmclean/esp32-ai.git ~/esp32-ai
   git -C ~/esp32-ai checkout 8f00ca5
   ```

2. Download `RecipeNLG_dataset.csv` (2.2 GB). The RecipeNLG project's own site is no longer
   reachable; this is the copy on Hugging Face it was trained from (the same file, byte for
   byte). RecipeNLG is for non-commercial research and educational use only, so it is not
   included here.

   ```bash
   hf download SandhyaKilari/RecipeNLG_dataset RecipeNLG_dataset.csv --repo-type dataset --local-dir data
   ```

   Point `ESP32AI` at your esp32-ai checkout (default `~/esp32-ai`), then build the
   training data (converting 2.2 million recipes takes a while):

   ```bash
   training/prepare_data.sh /path/to/RecipeNLG_dataset.csv
   ```

3. Train, export the model into `firmware/model` and run the pick test (about 85 minutes
   on an M3 MacBook):

   ```bash
   training/train.sh
   ```

The conversion to Australian style is `training/convert_recipenlg.py`, with a test case
for every fix in `training/test_converter.py`. `training/audit_data.py` lists anything
that still looks American, for review.

### Run a model trained on another subject

`host/run.c` is `host/recipe.c` cut down to take the prompt as token ids, so it runs any
model exported by esp32-ai, with the device's inference code and 8-bit arithmetic. It
stops at `<|endoftext|>`, as the device does. Regenerate `firmware/src/vocab.h` from your
model's tokenizer first, then build it:

```bash
$ESP32AI/.venv/bin/python tools/make_vocab_h.py /path/to/tokenizer.json
```

```bash
cc -O2 -o run host/run.c -lm
```

Pass the prompt as token ids from the same tokenizer:

```bash
./run -m /path/to/model.bin -n 3 $($ESP32AI/.venv/bin/python -c 'import sys; from tokenizers import Tokenizer; print(*Tokenizer.from_file(sys.argv[1]).encode(sys.argv[2]).ids)' /path/to/tokenizer.json "$(printf 'City: Hobart\nSeason: Winter\nDay: Sunday\nForecast:')")
```

`-t` sets the temperature (default 0.7) and `-s` the seed. Afterwards,
`git checkout firmware/src/vocab.h` puts Recipe Maker's vocabulary back.

## Licences and credits

- **Code:** MIT (`LICENSE`). `firmware/src/llm.h`, `llm_s3.h` and `llm_s3_dot.S` are from
  [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai), a fork of
  [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai), MIT (`LICENSE-esp32-ai`), with
  vector kernels from [msb-msb/esp32-ai](https://github.com/msb-msb/esp32-ai) (MIT).
- **Model:** CC BY-NC 4.0 (`MODEL_LICENSE`). It is trained on RecipeNLG
  ([Bień et al., 2020](https://aclanthology.org/2020.inlg-1.4/)), whose terms allow only
  non-commercial research and educational use, so the model is for non-commercial use.
