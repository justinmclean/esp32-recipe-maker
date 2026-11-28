#!/usr/bin/env python3
"""Regression cases for convert_recipenlg.py: every problem found and fixed so far.

rebuild_v4.sh runs this first and stops if any case fails, so a later change cannot
quietly undo an earlier fix. Add a case whenever a new problem is fixed.

    python3 test_converter.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_recipenlg as c  # noqa: E402


def line(t):
    """An ingredient or method line through the whole conversion."""
    return c.ingredient_line(c.standard_cans(c.australian(c.convert_units(c.clean(t)))))


def text(t):
    """A method or title phrase: everything except the ingredient-only fixes."""
    return c.standard_cans(c.australian(c.convert_units(c.clean(t))))


LINES = [
    # Temperatures
    ("Bake at 3501F for", "Bake at 180C for"),
    ("in a pre-heated 3750F oven", "in a pre-heated 190C oven"),
    ("until it registers 130135F when", "until it registers 55C when"),
    ("Set grill to 500-600F", "Set grill to 260-315C"),
    ("in very hot oven450F Serve", "in very hot oven 230C Serve"),
    ("Bake at 350 0F oven for 25", "Bake at 180C oven for 25"),
    ("until internal temperature reaches 145 degrees F (63 degrees C).",
     "until internal temperature reaches 65C."),
    ("Preheat oven to 350 degrees F (175 degrees C).", "Preheat oven to 180C."),
    ("Bake 350* 1 hour", "Bake 180C 1 hour"),
    ("in a 15*25 cm pan", "in a 15 x 25 cm pan"),
    # Weights: Australian cookbook convention for loose weights
    ("1 lb ground beef", "500 g beef mince"),
    ("1 1/2 lbs lamb", "750 g lamb"),
    ("8 oz cream cheese", "250 g cream cheese"),
    # Cans and packets: real product weight, snapped to sizes sold here
    ("1 (15 oz) can beans", "1 (400 g) can beans"),
    ("1 (14.5 oz) can diced tomatoes", "1 (400 g) can diced tomatoes"),
    ("1 (28 oz) can crushed tomatoes", "1 (800 g) can crushed tomatoes"),
    ("1 (13.5 oz) can coconut milk", "1 (400 ml) can coconut milk"),
    ("1 (12 fl oz) can evaporated milk", "1 (375 ml) can evaporated milk"),
    ("1 (14 oz) can sweetened condensed milk", "1 (400 g) can sweetened condensed milk"),
    ("1 (5 oz) can tuna", "1 (140 g) can tuna"),
    ("1 (3 oz) can tuna", "1 (95 g) can tuna"),
    ("1 (1.8 kg) can corn", "1 (800 g) can corn"),
    ("1 (8 oz) package cream cheese", "1 (250 g) package cream cheese"),
    ("1 (12 oz) bottle beer", "1 (375 ml) bottle beer"),
    ("1 (2 liter) bottle soda", "1 (2 litres) bottle soda"),
    # US terms
    ("1 (8 oz) can tomato sauce", "1 (185 g) can tomato passata"),
    ("2 tablespoons ketchup", "2 tablespoons tomato sauce"),
    ("1/4 cup tomato ketchup", "1/4 cup tomato sauce"),
    ("2 tablespoons Tomato Catsup", "2 tablespoons Tomato Sauce"),
    ("2 cups chicken broth", "2 cups chicken stock"),
    ("1 bouillon cube", "1 stock cube"),
    ("1 cup plain yogurt", "1 cup plain yoghurt"),
    ("4 hamburger buns", "4 burger buns"),
    ("1 cup Hellmann's mayonnaise", "1 cup mayonnaise"),
    ("1 unbaked pie shell", "1 unbaked pastry case"),
    ("1 1/2 cups graham cracker crumbs", "1 1/2 cups digestive biscuit crumbs"),
    ("2 tablespoons light corn syrup", "2 tablespoons glucose syrup"),
    ("line with parchment paper", "line with baking paper"),
    ("1/2 cup shortening", "1/2 cup Copha"),
    ("2 cups biscuit mix", "2 cups scone mix"),
    ("1 cup chocolate chip cookies", "1 cup chocolate chip biscuits"),
    ("1 cup half and half", "1 cup light cream"),
    ("cut in half and half again", "cut in half and half again"),
    ("2 tablespoons chili sauce", "2 tablespoons chilli sauce"),
    ("caramelized onions", "caramelised onions"),
    ("carmelized onions", "caramelised onions"),
    ("cut into bite size pieces", "cut into bite size pieces"),
    # Slow cookers
    ("Place in Crockette.", "Place in slow cooker."),
    ("Put in crockpotwith the beans", "Put in slow cooker with the beans"),
    ("place the pulled pork back in the crocket pot.", "place the pulled pork back in the slow cooker."),
    ("Serve in crocks or bowls", "Serve in crocks or bowls"),
    ("spray with Pam", "spray with cooking oil spray"),
    ("Pam cooking spray", "Cooking oil spray"),
    # Ingredient-line junk and abbreviations
    ("1 None egg", "1 egg"),
    ("None None vegetable oil, to shallow-fry", "vegetable oil, to shallow-fry"),
    ("1 pint strawberries", "2 cups strawberries"),
    ("1 c sugar", "1 cup sugar"),
    ("1 t vanilla", "1 tsp vanilla"),
    ("2 T butter", "2 tbsp butter"),
    ("1 lg. onion", "1 large onion"),
    ("1 butternut squash, peeled", "1 butternut pumpkin, peeled"),
    ("2 cups cubed winter squash", "2 cups cubed pumpkin"),
    ("1 kabocha squash", "1 Japanese pumpkin"),
    ("2 acorn squash, halved", "2 golden nugget pumpkin, halved"),
    ("1 spaghetti squash", "1 spaghetti squash"),
    ("2 yellow summer squash, sliced", "2 yellow squash, sliced"),
    # From reading 30 random training recipes and the audit
    ("Melt the butter in a non-stick 7in frying pan.", "Melt the butter in a non-stick 18 cm frying pan."),
    ("Place potatoes in bottom of a 9 X 13 pan.", "Place potatoes in bottom of a 23 x 33 cm pan."),
    ('Leave about 1" of headroom.', "Leave about 3 cm of headroom."),
    ("Add 2 in a bowl", "Add 2 in a bowl"),
    ("1 (4 lb) beef chuck roast", "1 (2 kg) beef chuck roast"),
    ("3 -4 fluid ounces Worcestershire sauce", "90-120 ml Worcestershire sauce"),
    ("vegetable oil cooking spray", "vegetable oil spray"),
    ("Heat oil to 325F/160C place two", "Heat oil to 165C place two"),
    ("Preheat oven to 220.C.", "Preheat oven to 220C."),
    ("1 fresh red chile pepper", "1 fresh red chilli"),
    ("1 1/4 cups whole milk", "1 1/4 cups full-cream milk"),
    ("2 tablespoons gingerroot, minced", "2 tablespoons fresh ginger, minced"),
    ("1/3 cup purple onion, chopped", "1/3 cup red onion, chopped"),
    ("1 lb ground chuck", "500 g beef mince"),
    ("2 cups french fries", "2 cups chips"),
    ("a stick of butter, softened", "125 g butter, softened"),
]

TITLES = [
    ("Cancrockpot Chicken", "Slow Cooker Chicken"),
    ("Crockette Macaroni & Cheese", "Slow Cooker Macaroni & Cheese"),
    ("Crock Pot Pie", "Slow Cooker Pie"),
    ("Thanksgiving Leftover Crocketts", "Thanksgiving Leftover Croquettes"),
    ("Beef Chili", "Beef Chilli"),
]


def row(title, ings, dirs):
    return {"title": title, "ingredients": json.dumps(ings), "directions": json.dumps(dirs),
            "NER": json.dumps([]), "link": "x"}


DIRS = ["Mix everything together well in a large bowl and bake for an hour until golden."]
ROWS = [  # (title, ingredients, method, expected reason)
    ("Betty Crocker Pumpkin Pie", ["1 cup pumpkin puree", "2 eggs"], DIRS, "convenience"),
    ("Pumpkin Pie", ["1 cup pumpkin puree", "2 eggs", "1 (10.75 oz) can cream of mushroom soup",
                     "1 (10.75 oz) can cream of chicken soup"], DIRS, "two soups"),
    ("Ranch Chicken", ["1 kg chicken", "1 packet ranch seasoning"], DIRS, "convenience"),
    ("Snack Mix", ["3 cups Rice Chex", "2 cups Cheerios"], DIRS, "convenience"),
    ("Pork Hogs And Kisses", ["1 kg pork loin", "1 cup chocolate chips"], DIRS, "sweet blend"),
    ("Pumpkin Soup", ["2 cups pumpkin puree", "1 tsp vanilla", "4 cups chicken broth"], DIRS, "sweet blend"),
    ("Honey Soy Chicken", ["1 kg chicken thighs", "1/4 cup honey", "1/4 cup soy sauce"], DIRS, "kept"),
    ("Glazed Pork Chops", ["4 pork chops", "1/4 cup brown sugar", "2 tbsp mustard"], DIRS, "kept"),
    ("Korean Fish Cake Stir Fry", ["400 g fish cakes", "2 tbsp soy sauce", "1 onion"], DIRS, "kept"),
    ("Potato Gnocchi", ["1 kg potatoes", "70 g cake flour", "1 egg"], DIRS, "kept"),
    ("Smoked Salmon Dip", ["200 g smoked salmon", "250 g whipped cream cheese"], DIRS, "kept"),
    ("Chicken Salad", ["2 cups cooked chicken", "1/2 cup vanilla yoghurt", "1 apple"], DIRS, "sweet blend"),
    ("Lamb Roast", ["1 . set 1 . 2.5 kg leg of lamb", "2 eggs"], DIRS, "broken"),
    ("Pasta Bake", ["1 cup pasta", "2 eggs"],
     ["Bake until a thermometer reads 18F inside the dish, then serve it hot."], "fahrenheit"),
]

# Whole recipes whose converted method must (not) contain a phrase.
METHOD_CASES = [
    ("Roast Pumpkin Soup", ["1 butternut squash", "1 onion", "4 cups stock"],
     ["Halve the squash and roast it until tender, then blend the squash with the stock."],
     "Halve the pumpkin and roast it until tender, then blend the pumpkin with the stock.", True),
    ("Pumpkin And Squash Bake", ["2 cups pumpkin puree", "2 yellow squash", "1 egg"],
     ["Slice the squash thinly and layer it with the pumpkin in a dish, then bake for an hour."],
     "Slice the squash thinly", True),
]


def main():
    bad = 0
    for src, want in LINES:
        got = line(src)
        if got != want:
            bad += 1
            print(f"FAIL line  {src!r}\n     want  {want!r}\n     got   {got!r}")
    for src, want in TITLES:
        got = c.australian(src)
        if got != want:
            bad += 1
            print(f"FAIL title {src!r}\n     want  {want!r}\n     got   {got!r}")
    for title, ings, dirs, want in ROWS:
        got = c.convert_row(row(title, ings, dirs), 900)[1]
        if got != want:
            bad += 1
            print(f"FAIL row   {title!r}: want {want}, got {got}")
    for title, ings, dirs, want, present in METHOD_CASES:
        out = c.convert_row(row(title, ings, dirs), 900)[0] or ""
        if (want in out) != present:
            bad += 1
            print(f"FAIL method {title!r}: {want!r} {'missing' if present else 'present'}\n{out}")
    total = len(LINES) + len(TITLES) + len(ROWS) + len(METHOD_CASES)
    print(f"{total - bad} of {total} converter cases pass")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
