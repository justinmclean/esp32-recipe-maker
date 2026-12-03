#!/bin/bash
# Train the recipe model and export it for the device (firmware/model/model.bin), then run
# the pick test: 20 recipes for each of 13 picks, scored for the main ingredient being in
# the list, method strays (ingredients the method uses but the list lacks) and repeats.
# About 80 minutes on an Apple M3 MacBook (GPU). Needs justinmclean/esp32-ai
# (or slvDev's esp32-ai with esp32-ai.patch applied), and the data from prepare_data.sh.
#
# Beyond next-token prediction, three penalties (unlikelihood training) push probability
# away from listing an ingredient twice (ESP32AI_UL), a method using ingredients the list
# lacks (ESP32AI_UL_METHOD, words in method_words.txt) and repeats inside a method step
# (ESP32AI_UL_LIST).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ESP32AI=${ESP32AI:-$HOME/esp32-ai}
STEPS=${STEPS:-20000}
cd "$ESP32AI"
ESP32AI_DATA=data/recipes ESP32AI_ALIGN_EOT=0 ESP32AI_UL=3 ESP32AI_UL_METHOD=3 ESP32AI_UL_LIST=1 \
    ESP32AI_METHOD_WORDS="$HERE/method_words.txt" PYTHONPATH=src \
    .venv/bin/python research/tinystories/train.py --arm ple --vocab 8192 --d-model 96 --n-layers 6 \
    --ple-dim 128 --target-core 1100000 --batch-size 16 --seq-len 256 --steps "$STEPS" \
    --eval-every 1000 --tag recipes
PYTHONPATH=src .venv/bin/python -m research.tinystories.export ple-recipes-s0 \
    --tokenizer data/recipes/vocab-8192/tokenizer.json
cp artifacts/tinystories/model.bin "$HERE/../firmware/model/model.bin"
echo "exported to firmware/model/model.bin"
PYTHONPATH=src .venv/bin/python "$HERE/pick_test.py" runs/ple-recipes-s0.pt \
    data/recipes/vocab-8192/tokenizer.json -n 20 --max-gb 3 --temperature 0.7 --show 0
