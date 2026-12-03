#!/bin/bash
# Build the training data from RecipeNLG. Download RecipeNLG_dataset.csv yourself first
# (2.2 GB; RecipeNLG is for non-commercial research and educational use only):
#   hf download SandhyaKilari/RecipeNLG_dataset RecipeNLG_dataset.csv --repo-type dataset --local-dir data
# and pass its path, or leave it at data/RecipeNLG_dataset.csv.
#
#   1. test_converter.py   every fix so far has a case here; stop if one regresses
#   2. convert_recipenlg   Australian units, names and spellings, filters (writes
#                          data/recipes.txt, .au.txt from Australian sites, .picks.tsv)
#   3. alpha_ingredients   sort each ingredient list A to Z, drop repeated lines
#   4. prepare_recipes     tokenise into $ESP32AI/data/recipes, reusing the published
#                          tokenizer so token ids match the firmware
#   5. check_data          count anything the filters should have removed
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/.."
ESP32AI=${ESP32AI:-$HOME/esp32-ai}
PY=$ESP32AI/.venv/bin/python
CSV=${1:-$ROOT/data/RecipeNLG_dataset.csv}
OUT=$ESP32AI/data/recipes
[ -f "$CSV" ] || { echo "RecipeNLG_dataset.csv not found: see the comment at the top of $0"; exit 1; }
mkdir -p "$ROOT/data" "$OUT/vocab-8192"
cd "$ROOT"
python3 training/test_converter.py
python3 training/convert_recipenlg.py "$CSV" data/recipes.txt
$PY training/alpha_ingredients.py data/recipes.txt data/recipes_alpha.txt --drop-repeats
$PY training/alpha_ingredients.py data/recipes.txt.au.txt data/recipes_alpha.txt.au.txt --drop-repeats
cp firmware/model/tokenizer.json "$OUT/vocab-8192/tokenizer.json"
PYTHONPATH="$ESP32AI/src" $PY training/prepare_recipes.py data/recipes_alpha.txt "$OUT" \
    --boost data/recipes_alpha.txt.au.txt
$PY training/check_data.py data/recipes_alpha.txt
echo "To update the picker from this data: $PY tools/make_picks_h.py firmware/model/tokenizer.json data/recipes.txt.picks.tsv"
