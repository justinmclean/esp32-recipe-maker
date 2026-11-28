#!/usr/bin/env python3
"""Convert RecipeNLG's full_dataset.csv into Recipe Maker training text.

Each kept recipe becomes:

    Main: pumpkin
    Dish: soup
    Title: Roast Pumpkin Soup
    Ingredients:
    - 1 kg pumpkin
    Method:
    1. Roast the pumpkin at 200C for 25 minutes.
    <|endoftext|>

Usage:
    python3 convert_recipenlg.py full_dataset.csv out.txt --sample 200
    python3 convert_recipenlg.py full_dataset.csv out.txt            # everything, all cores

Standard library only. Plain text processing, no AI model involved.
"""
import argparse
import csv
import io
import json
import multiprocessing
import os
import random
import math
import re
import sys
from collections import Counter

# Picker buttons. Order matters: the first match wins.
MAINS = {
    "chicken": ["chicken"],
    # Not "mince": a mince pie is fruit mince. US "ground beef" is renamed "beef mince" anyway.
    "beef": ["beef", "steak", r"hamburger(?!\s+buns?)"],
    "lamb": ["lamb"],
    "pork": ["pork", "bacon", "ham", "sausage"],
    "prawns": ["prawn", "shrimp"],
    "fish": ["fish", "salmon", "tuna", "cod", "snapper", "barramundi", "trout"],
    "pasta": ["pasta", "spaghetti", "macaroni", "noodle", "lasagna", "lasagne", "penne", "fettuccine"],
    "rice": ["rice", "risotto"],
    "eggs": ["egg", "omelet", "omelette", "frittata", "quiche"],
    "potato": [r"(?<!sweet )potato"],   # sweet potato pies are not potato recipes
    # Not plain "squash": US yellow squash is a summer squash, closer to a zucchini.
    "pumpkin": ["pumpkin", "butternut"],
    "mushroom": ["mushroom"],
    "chocolate": ["chocolate", "cocoa"],
    "banana": ["banana"],
}

# Kinds of dish, matched on the title. Order matters: the first match wins.
DISHES = {
    "soup": ["soup", "chowder", "broth", "bisque"],
    "salad": ["salad", "slaw"],
    "curry": ["curry", "masala", "korma", "vindaloo", "tikka", "dal", "dhal"],
    "stir-fry": ["stir fry", "stir-fry", "stirfry", "fried rice", "lo mein", "chow mein"],
    "pasta": ["pasta", "spaghetti", "lasagna", "lasagne", "penne", "fettuccine", "linguine",
              "macaroni", "noodle", "carbonara", "bolognese", "ravioli", "tortellini", "gnocchi"],
    "stew": ["stew", "casserole", "hotpot", "hot pot", "goulash", "ragout", "braise", "braised",
             "chili", "chilli"],
    "pie": ["pie", "pasty", "pasties", "quiche", "tart"],
    "roast": ["roast", "roasted"],
    "bbq": ["grill", "grilled", "bbq", "barbecue", "barbecued", "kebab", "kabob", "skewer", "satay"],
    "patties": ["burger", "patty", "patties", "meatball", "rissole", "fritter", "croquette"],
    "dessert": ["cake", "cookie", "brownie", "pudding", "muffin", "slice", "fudge", "mousse",
                "cheesecake", "ice cream", "bread", "loaf", "crumble", "trifle"],
}
DEFAULT_DISH = "anything"   # the title names no kind of dish
SWEET_MAINS = {"chocolate", "banana"}
# Dessert ingredients: they almost never belong in a savoury dish. Sweet condiments are
# not here on purpose (honey, soy, sweet chilli, plum, hoisin, chutney, apple sauce,
# cranberry sauce, glazes): honey soy chicken and glazed ham are Australian staples.
# Not "cake": in an ingredient list it is nearly always cake flour or a savoury cake (rice
# cakes, fish cakes). Not "whipped cream cheese" or "a sprinkle of cayenne".
DESSERT_INGREDIENT = re.compile(
    r"\bvanilla\b|\bmarshmallows?\b|\bwhipped topping\b|(?<!not )\bwhipped cream\b(?! cheese)|"
    r"\bpudding mix\b|\binstant pudding\b|\bmaraschino\b|\bcondensed milk\b|\bicing\b|"
    r"\bsprinkles\b(?! of)|\bchocolate chips?\b|\blollies\b|\bcandy\b|\bcustard powder\b|"
    r"\bjelly crystals\b|\b(?:lime|lemon|strawberry|cherry|raspberry|orange) jelly\b|"
    r"\bvanilla wafers?\b", re.I)
# Mains that have real desserts (pumpkin pie, rice pudding, egg custard, potato cakes).
CAN_BE_DESSERT = {"pumpkin", "rice", "eggs", "potato"}
DROP_SITES = ["cookbooks.com", "kraftrecipes.com"]
US_CONVENIENCE = re.compile(
    r"\b(cake mix|velveeta|jell-?o|"
    r"cool whip|bisquick|crisco|ro-?tel|grits|marshmallow creme|miracle whip|cheez whiz|"
    r"kraft|campbell'?s|pillsbury|lipton|crocker|pkg\.|potato chips|tater tots|"
    r"american cheese|ranch|onion soup mix|cornbread mix|stove top|cheerios|chex|"
    r"simply potatoes|cheese soup|"
    r"(?:hot |zesty )?italian dressing|french dressing|catalina|thousand island|"
    r"bottled (?:\w+ )?dressing)", re.I)
# Canned cream soups are a real product and fine in a bake or a casserole, but not in a
# salad (the US potato salad made with cream of celery soup).
CREAM_SOUP = re.compile(r"\bcream (?:of )?(?:mushroom|chicken|celery|potato|shrimp) soup", re.I)
# Cream on its own does not come in a can ("1 can light cream"); cream soups do.
CANNED_CREAM = re.compile(
    r"^- .*\bcans?\b(?:\s*\([^)]*\))?\s+(?:of\s+)?(?:light |heavy |thickened |whipping |pouring |"
    r"single |double )?cream\b(?! of| style|-style| soup| cheese| condensed)", re.I | re.M)
# Brand-site recipes mark product names: "ProgressoTM", "Spread(R)".
BRAND_MARK = re.compile(r"\(R\)|\u00ae|\u2122|\\u00ae|\\u2122|[A-Za-z]TM\b|\bTM\b")
AU_STYLE = re.compile(
    r"\b(capsicum|caster sugar|plain flour|self.raising|coriander|frypan|bicarb|icing sugar|"
    r"spring onions?|rocket|tasty cheese|vegemite|golden syrup|desiccated|cornflour|"
    r"thickened cream|lamingtons?|pavlova|anzac|grams?|\d+\s?g\b|\d+\s?ml\b|\d{3}\s?(?:°\s?)?c\b)", re.I)
SAVOURY_MAINS = {"chicken", "beef", "lamb", "pork", "prawns", "fish", "pasta", "rice", "eggs",
                 "potato", "mushroom"}

# US to Australian names. Whole words, case kept for a leading capital.
NAMES = [
    # Earlier entries win: "biscuit" (a US scone) must change before "cookie" becomes "biscuit".
    ("biscuit mix", "scone mix"), ("biscuits", "scones"), ("biscuit", "scone"),
    ("cookie sheets", "baking trays"), ("cookie sheet", "baking tray"),
    ("waxed paper", "baking paper"), ("wax paper", "baking paper"), ("plastic wrap", "cling wrap"),
    ("frosting", "icing"), ("self rising flour", "self-raising flour"),
    ("red pepper flakes", "chilli flakes"), ("crushed red pepper", "chilli flakes"),
    ("center", "centre"), ("centers", "centres"), ("coloring", "colouring"), ("color", "colour"),
    ("flavoring", "flavouring"), ("flavor", "flavour"), ("flavors", "flavours"),
    ("favorite", "favourite"), ("grnd", "ground"),
    # US "mincemeat" is the Christmas fruit filling, which Australians call fruit mince.
    ("mock mincemeat", "fruit mince"), ("mincemeat", "fruit mince"),
    # US "squash" covers what Australians call pumpkin (the big winter kinds) and squash
    # (the small yellow and green summer kinds). Spaghetti squash keeps its name.
    ("butternut squash", "butternut pumpkin"), ("butternut squashes", "butternut pumpkins"),
    ("winter squash", "pumpkin"), ("hubbard squash", "pumpkin"),
    ("kabocha squash", "Japanese pumpkin"), ("kabocha", "Japanese pumpkin"),
    ("acorn squashes", "golden nugget pumpkins"), ("acorn squash", "golden nugget pumpkin"),
    ("yellow summer squash", "yellow squash"), ("summer squash", "yellow squash"),
    ("cilantro", "coriander"), ("bell peppers", "capsicums"), ("bell pepper", "capsicum"),
    ("green peppers", "green capsicums"), ("green pepper", "green capsicum"),
    ("red peppers", "red capsicums"), ("red pepper", "red capsicum"),
    ("zucchini", "zucchini"), ("eggplant", "eggplant"),
    ("shrimp", "prawns"), ("scallions", "spring onions"), ("scallion", "spring onion"),
    ("green onions", "spring onions"), ("green onion", "spring onion"),
    ("ground beef", "beef mince"), ("ground pork", "pork mince"), ("ground turkey", "turkey mince"),
    ("hamburger meat", "beef mince"), ("all-purpose flour", "plain flour"), ("all purpose flour", "plain flour"),
    ("self-rising flour", "self-raising flour"), ("powdered sugar", "icing sugar"),
    ("confectioners' sugar", "icing sugar"), ("confectioners sugar", "icing sugar"),
    ("granulated sugar", "caster sugar"), ("heavy cream", "thickened cream"),
    ("whipping cream", "thickened cream"), ("half-and-half", "light cream"),
    ("cornstarch", "cornflour"), ("baking soda", "bicarbonate of soda"),
    ("arugula", "rocket"), ("romaine", "cos lettuce"), ("snow peas", "snow peas"),
    # US "tomato sauce" is passata. This must come before ketchup becomes tomato sauce.
    ("tomato sauce", "tomato passata"),
    # "Tomato ketchup" first, or it would become "tomato tomato sauce".
    ("tomato ketchup", "tomato sauce"), ("tomato catsup", "tomato sauce"),
    ("garbanzo beans", "chickpeas"), ("catsup", "tomato sauce"), ("ketchup", "tomato sauce"),
    ("broil", "grill"), ("broiler", "grill"), ("skillet", "frying pan"),
    ("liters", "litres"), ("liter", "litre"),
    ("chilies", "chillies"), ("chilis", "chillies"), ("chiles", "chillies"), ("chili", "chilli"),
    # A crock pot is a slow cooker; Australians say slow cooker.
    ("crock pots", "slow cookers"), ("crockpots", "slow cookers"), ("crock-pots", "slow cookers"),
    ("crock pot", "slow cooker"), ("crockpot", "slow cooker"), ("crock-pot", "slow cooker"),
    ("crockery cooker", "slow cooker"), ("crockery pot", "slow cooker"), ("crock", "slow cooker"),
    ("canola oil", "canola oil"), ("cookies", "biscuits"), ("cookie", "biscuit"),
    ("oleo", "margarine"), ("oleomargarine", "margarine"), ("jello", "jelly"), ("jell-o", "jelly"),
    # Found by audit_data.py: US terms still common in the data.
    ("broths", "stocks"), ("broth", "stock"),
    ("bouillon cubes", "stock cubes"), ("bouillon cube", "stock cube"),
    ("bouillon granules", "stock powder"), ("bouillon powder", "stock powder"), ("bouillon", "stock"),
    ("yogurt", "yoghurt"), ("yogurts", "yoghurts"), ("whole wheat", "wholemeal"),
    ("whole-wheat", "wholemeal"), ("aluminum", "aluminium"), ("parchment paper", "baking paper"),
    ("parchment", "baking paper"),
    ("pie crusts", "pastry cases"), ("pie crust", "pastry case"), ("pie shells", "pastry cases"),
    ("pie shell", "pastry case"),
    ("graham cracker crumbs", "digestive biscuit crumbs"), ("graham crackers", "digestive biscuits"),
    ("graham cracker", "digestive biscuit"), ("light corn syrup", "glucose syrup"),
    ("dark corn syrup", "golden syrup"), ("corn syrup", "glucose syrup"),
    ("superfine sugar", "caster sugar"), ("cornmeal", "polenta"), ("corn meal", "polenta"),
    ("hamburger buns", "burger buns"), ("hamburger bun", "burger bun"),
    ("hamburger patties", "burger patties"), ("hamburgers", "burgers"), ("hamburger", "beef mince"),
    ("canadian bacon", "shortcut bacon"), ("navy beans", "cannellini beans"),
    ("great northern beans", "cannellini beans"), ("pinto beans", "borlotti beans"),
    ("lima beans", "butter beans"), ("fava beans", "broad beans"), ("beets", "beetroot"),
    ("beet", "beetroot"), ("cantaloupe", "rockmelon"), ("swiss chard", "silverbeet"),
    ("rutabaga", "swede"), ("popsicles", "icy poles"), ("popsicle", "icy pole"),
    ("frankfurters", "frankfurts"), ("frankfurter", "frankfurt"),
    ("french fries", "chips"), ("steak fries", "chips"), ("shoestring fries", "chips"),
    ("saltine crackers", "water crackers"), ("saltines", "water crackers"),
    ("saltine", "water cracker"), ("grape jelly", "grape jam"),
    ("candy thermometer", "sugar thermometer"), ("hard candies", "boiled lollies"),
    ("hard candy", "boiled lollies"), ("candies", "lollies"),
    ("monterey jack cheese", "colby cheese"), ("monterey jack", "colby"),
    ("vegetable shortening", "Copha"), ("shortening", "Copha"),
    ("cheesecloth", "muslin"), ("jelly roll pan", "Swiss roll tin"), ("loaf pan", "loaf tin"),
    ("loaf pans", "loaf tins"), ("sheet pan", "baking tray"), ("tube pan", "ring tin"),
    ("springform pan", "springform tin"), ("bundt pan", "bundt tin"), ("muffin pan", "muffin tin"),
    ("muffin pans", "muffin tins"), ("cake pan", "cake tin"), ("cake pans", "cake tins"),
    ("pie plate", "pie dish"),
    ("vegetable oil cooking spray", "vegetable oil spray"), ("olive oil cooking spray", "olive oil spray"),
    ("canola oil cooking spray", "canola oil spray"),
    ("nonstick cooking spray", "cooking oil spray"), ("non-stick cooking spray", "cooking oil spray"),
    ("cooking spray", "cooking oil spray"), ("nonstick spray", "cooking oil spray"),
    ("old bay seasoning", "seafood seasoning"),
    ("old bay", "seafood seasoning"), ("mrs. dash", "salt-free seasoning"),
    ("savory", "savoury"), ("omelets", "omelettes"), ("omelet", "omelette"),
    ("molds", "moulds"), ("mold", "mould"), ("fiber", "fibre"), ("gray", "grey"),
    ("donuts", "doughnuts"), ("donut", "doughnut"), ("colors", "colours"),
    ("appetizers", "starters"), ("appetizer", "starter"),
    ("chile peppers", "chillies"), ("chile pepper", "chilli"), ("chile", "chilli"),
    ("whole milk", "full-cream milk"), ("sharp cheddar", "vintage cheddar"),
    ("gingerroot", "fresh ginger"), ("ginger root", "fresh ginger"),
    ("purple onions", "red onions"), ("purple onion", "red onion"),
    ("ground chuck", "beef mince"), ("ground round", "beef mince"), ("ground sirloin", "beef mince"),
    ("fries", "chips"), ("a stick of butter", "125 g butter"), ("one stick of butter", "125 g butter"),
    ("candy bars", "chocolate bars"), ("candy bar", "chocolate bar"),
]
NAME_RES = [(re.compile(r"\b" + re.escape(us) + r"\b", re.I), au) for us, au in NAMES if us != au]
# US brand names in front of a plain ingredient: "Hellmann's mayonnaise" -> "mayonnaise".
BRANDS = re.compile(r"\b(?:hershey'?s?|nestle'?s?|land o'? ?lakes|heinz|hellmann'?s?|best foods|"
                    r"mccormick'?s?|lawry'?s?|smucker'?s?)\s*", re.I)
# American -ize spellings: caramelized -> caramelised. Not size, prize, seize, maize.
IZE = re.compile(r"\b(?!(?:si|pri|sei|mai|capsi|downsi|oversi|bitesi|resi)z)([a-z]+i)z(e|es|ed|ing|er|ers)\b", re.I)
MISSPELT_CARAMEL = re.compile(r"\bcar(?:a?mel|mal)i[sz](e|es|ed|ing)\b", re.I)

FRACTIONS = {"1/2": 0.5, "1/3": 1 / 3, "2/3": 2 / 3, "1/4": 0.25, "3/4": 0.75, "1/8": 0.125}
NUM = r"(\d+(?:\.\d+)?(?:\s+\d/\d)?|\d/\d)"


def to_number(s):
    s = s.strip()
    total = 0.0
    for part in s.split():
        if "/" in part:
            a, b = part.split("/")
            total += int(a) / int(b) if int(b) else 0
        else:
            total += float(part)
    return total


LB_G, OZ_G = 500.0, 31.25


def nice_grams(g):
    if g >= 1000:
        kg = round(g / 100) / 10
        return f"{kg:g} kg"
    if g >= 100:
        return f"{int(round(g / 25) * 25)} g"
    return f"{int(round(g / 5) * 5) or 5} g"


def convert_units(text):
    # Temperatures: 350F, 350 degrees, 350 degrees F, 350°, and ranges like 325-350°F.
    # Oven settings round to the nearest 10C, as on an oven dial. Anything else
    # (sugar stages, frying oil) rounds to the nearest 5C.
    oven = re.search(r"\b(?:oven|bake|baked|baking|preheat|roast)", text, re.I) is not None

    def to_c(f):
        c = (f - 32) * 5 / 9
        step = 10 if oven else 5
        return int(round(c / step) * step)

    def temp(m):
        fs = [int(g) for g in m.groups() if g]
        if any(f < 200 or f > 700 for f in fs):
            return m.group(0)
        return "-".join(str(to_c(f)) for f in fs) + "C"

    UNIT_F = r"\s*(?:°|degrees?|deg\.?)?\s*F\b"
    UNIT_DEG = r"\s*(?:°|degrees?)(?!\s*C)"
    RANGE = r"\b(\d{3})\s*(?:-|to|or)\s*(\d{3})"
    text = re.sub(RANGE + UNIT_F, temp, text, flags=re.I)
    text = re.sub(RANGE + UNIT_DEG, temp, text, flags=re.I)
    text = re.sub(r"\b(\d{3})" + UNIT_F, temp, text, flags=re.I)
    text = re.sub(r"\b(\d{3})" + UNIT_DEG, temp, text, flags=re.I)

    # Meat thermometer readings are below the oven range, so convert them separately.
    text = re.sub(r"\b(thermometer (?:reads|registers|reaches)|internal temperature (?:of|reaches)?)\s*"
                  r"(\d{3})\s*(?:degrees?|F\b)(?:\s*F\b)?",
                  lambda m: f"{m.group(1)} {int(round((int(m.group(2)) - 32) * 5 / 9 / 5) * 5)}C",
                  text, flags=re.I)

    # Anything else marked as Fahrenheit: meat and slow cooker temperatures
    # ("145 degrees F", "165 degreesF", "140F"). Nearest 5C.
    low_c = lambda f: int(round((int(f) - 32) * 5 / 9 / 5) * 5)
    text = re.sub(r"\b(\d{2,3})\s*-\s*(\d{2,3})(?:\s*(?:degrees?|deg\.?)\s*F|F)\b",
                  lambda m: f"{low_c(m.group(1))}-{low_c(m.group(2))}C", text, flags=re.I)
    text = re.sub(r"\b(\d{2,3})(?:\s*(?:degrees?|deg\.?)\s*F|F)\b",
                  lambda m: f"{int(round((int(m.group(1)) - 32) * 5 / 9 / 5) * 5)}C"
                  if 32 <= int(m.group(1)) <= 700 else m.group(0), text, flags=re.I)
    text = re.sub(r"\b(\d+C) 0F\b", r"\1", text)   # "180C 0F": the rest of a lost degree sign

    # Weights, including ranges such as "4-5 lb".
    W_LB = r"\s*(?:lb|lbs|pound|pounds)\b\.?"
    W_OZ = r"\s*(?:-\s*)?(?:oz|ounce|ounces)\b\.?"

    def weight_range(m, per):
        a, b = to_number(m.group(1)) * per, to_number(m.group(2)) * per
        lo, hi = nice_grams(a), nice_grams(b)
        if lo.split()[1] == hi.split()[1]:
            return f"{lo.split()[0]}-{hi}"
        return f"{lo} to {hi}"
    # A size in brackets is a product's real weight ("1 (15 oz) can"): convert it exactly,
    # so standard_cans can snap it to the right Australian size (15 oz = 425 g -> 420 g).
    text = re.sub(r"\(\s*" + NUM + r"\s*(?:-\s*)?(?:fl\.?|fluid)\s*(?:oz|ounces?)\b\.?\s*\)",
                  lambda m: f"({to_number(m.group(1)) * 29.57:.0f} ml)", text, flags=re.I)
    CONTAINER = (r"(?=\s*(?:cans?|tins?|packages?|packets?|pkts?|jars?|bottles?|box(?:es)?|"
                 r"bags?|tubs?|containers?|cartons?|envelopes?)\b)")
    text = re.sub(r"\(\s*" + NUM + W_OZ + r"\s*\)" + CONTAINER,
                  lambda m: f"({to_number(m.group(1)) * 28.35:.0f} g)", text, flags=re.I)
    text = re.sub(r"\(\s*" + NUM + W_LB + r"\s*\)" + CONTAINER,
                  lambda m: f"({to_number(m.group(1)) * 453.6:.0f} g)", text, flags=re.I)
    # Loose fluid ounces: "3-4 fluid ounces" (a US fluid ounce is 30 ml, near enough).
    text = re.sub(NUM + r"\s*(?:-|to)\s*" + NUM + r"\s*(?:fl\.?|fluid)\s*(?:oz|ounces?)\b\.?",
                  lambda m: f"{to_number(m.group(1)) * 30:.0f}-{to_number(m.group(2)) * 30:.0f} ml",
                  text, flags=re.I)
    text = re.sub(NUM + r"\s*(?:fl\.?|fluid)\s*(?:oz|ounces?)\b\.?",
                  lambda m: f"{to_number(m.group(1)) * 30:.0f} ml", text, flags=re.I)
    # Loose weights use the Australian cookbook convention, not the exact factor:
    # 1 lb = 500 g, 1 oz = 31.25 g (8 oz = 250 g, 4 oz = 125 g).
    text = re.sub(NUM + r"\s*(?:-|to)\s*" + NUM + W_LB, lambda m: weight_range(m, LB_G), text, flags=re.I)
    text = re.sub(NUM + r"\s*(?:-|to)\s*" + NUM + W_OZ, lambda m: weight_range(m, OZ_G), text, flags=re.I)
    text = re.sub(NUM + W_LB, lambda m: nice_grams(to_number(m.group(1)) * LB_G), text, flags=re.I)
    text = re.sub(NUM + W_OZ, lambda m: nice_grams(to_number(m.group(1)) * OZ_G), text, flags=re.I)
    # Lengths: "9 x 13-inch" first, then single sizes. A bare "9 X 13 pan" is inches too.
    text = re.sub(r"\b(\d+)\s*[xX]\s*(\d+)(?=\s*(?:-?\s*)?(?:pan|dish|tin|baking|casserole|glass|tray)\b)",
                  lambda m: f"{int(round(int(m.group(1)) * 2.54))} x {int(round(int(m.group(2)) * 2.54))} cm",
                  text)
    text = re.sub(r"\b(\d+)in\b", r"\1 inch", text)              # "7in frying pan"
    text = re.sub(r'\b(\d+(?:\.\d+)?)\s?(?:"|\'\')(?=[\s,.)]|$)', r"\1 inch", text)   # '1" cubes'
    text = re.sub(r"\b(\d+)\s*x\s*(\d+)\s*(?:-\s*)?(?:inch|inches|in\.)",
                  lambda m: f"{int(round(int(m.group(1)) * 2.54))} x {int(round(int(m.group(2)) * 2.54))} cm",
                  text, flags=re.I)
    text = re.sub(NUM + r"\s*(?:-\s*)?(?:inch|inches|in\.)(?=\W|$)",
                  lambda m: f"{max(1, int(round(to_number(m.group(1)) * 2.54)))} cm", text, flags=re.I)
    # Cups and spoons are used in Australia too; write them out the same way.
    text = re.sub(r"\b(\d+(?:\s+\d/\d)?|\d/\d)\s*c\.(?=\s|$)",
                  lambda m: m.group(1) + (" cup" if to_number(m.group(1)) <= 1 else " cups"), text)
    text = re.sub(r"\b(?:tbsp|tbs|tbl)\b\.?", "tbsp", text, flags=re.I)
    text = re.sub(r"\btsp\b\.?", "tsp", text, flags=re.I)
    text = re.sub(r"\bT\.(?=\s)", "tbsp", text)
    text = re.sub(r"\bt\.(?=\s)", "tsp", text)
    # The source lost the slash in some fractions: "12 cup" is 1/2 cup, "1 12 tablespoons" is 1 1/2.
    broken = {"12": "1/2", "13": "1/3", "14": "1/4", "23": "2/3", "34": "3/4", "18": "1/8"}
    text = re.sub(r"\b(12|13|14|23|34|18) (cup|teaspoon|tablespoon|tsp|tbsp)\b(?!s)",
                  lambda m: f"{broken[m.group(1)]} {m.group(2)}", text)
    # Quarts and sticks of butter.
    text = re.sub(NUM + r"\s*(?:-\s*)?(?:quarts?|qts?\.?)(?=\W|$)",
                  lambda m: f"{to_number(m.group(1)) * 0.95:.1f}".rstrip("0").rstrip(".") + " litre", text,
                  flags=re.I)
    text = re.sub(NUM + r"\s*sticks?\b(?:\s+of)?(?=\s+(?:butter|margarine|oleo|unsalted|salted))",
                  lambda m: nice_grams(to_number(m.group(1)) * 113), text, flags=re.I)
    text = re.sub(r"\b(a|per|each|one)\s+quart\b", r"\1 litre", text, flags=re.I)
    # Bare settings: "cook at 350 for 45 minutes", "deep fry at 375". Not "at 270 calories".
    text = re.sub(r"\b(at|to)\s+(\d{3})\b(?!\s*(?:C\b|g\b|ml|cm|kg|-|x|calories|cal\b|mg))",
                  lambda m: f"{m.group(1)} {to_c(int(m.group(2)))}C" if 250 <= int(m.group(2)) <= 500
                  else m.group(0), text, flags=re.I)
    text = re.sub(r"\b(\d+C)\s*/\s*\d+C\b", r"\1", text)     # "325F/160C" ends up "160C/160C"
    text = re.sub(r"\b(\d{3})\.C\b", r"\1C", text)              # "220.C"
    # "375F (190C)" ends up as "190C (190C)".
    text = re.sub(r"\b(\d+C)\s*\(\1\)", r"\1", text)
    # "350 degrees F (175 degrees C)" ends up as "180C (175 degrees C)".
    text = re.sub(r"\b(\d+(?:-\d+)?C)\s*\(\s*\d+\s*(?:degrees?\s*)?C\s*\)", r"\1", text, flags=re.I)
    return text


# Slow cooker spellings the word list misses: the Crockette brand, misspellings
# ("crockpt", "crockport") and words run together ("crockpotwith", "Cancrockpot").
CROCK_FIXES = [
    (re.compile(r"\bcan\s?crock-?\s?pots?\b", re.I), "slow cooker"),     # "Cancrockpot Chicken"
    (re.compile(r"\bcrock-?\s?pot(?:t?ing)\b|\bcrocking\b", re.I), "slow cooking"),
    (re.compile(r"\bcrocked\b", re.I), "slow-cooked"),
    (re.compile(r"\bcrockettes?\b|\bcrocket\s?pots?\b", re.I), "slow cooker"),
    (re.compile(r"\bcrocketts?\b|\bcroquets\b", re.I), "croquettes"),   # misspelt croquettes
    (re.compile(r"\bpam\b(?:\s+(?:non-?stick\s+)?(?:cooking\s+)?spray)?", re.I),
     "cooking oil spray"),                                                # the PAM brand
    (re.compile(r"crock-?\s?(?:pot|pt|port)s?(?=[a-z])", re.I), "slow cooker "),
    (re.compile(r"(?<=[a-z])crock-?\s?(?:pot|pt|port)s?", re.I), " slow cooker"),
    (re.compile(r"\bcrock-?\s?(?:pt|port)s?\b", re.I), "slow cooker"),
]


def australian(text):
    for rx, au in CROCK_FIXES:
        def repl(m, au=au):
            # Capitals only in a title ("Crockette Macaroni" -> "Slow Cooker Macaroni") or at
            # the start of a sentence, not for a brand name mid-sentence ("in Crockette.").
            w = m.group(0).strip()
            before = m.string[:m.start()].rstrip()
            prev = before.split()[-1] if before.split() else ""
            if not w[:1].isupper():
                return au
            after = m.string[m.end():].split()
            nxt = after[0] if after else ""
            if not before or before.endswith((".", "!", "?")):
                # A title when the next word is capitalised too ("Crockette Macaroni").
                return au.title() if nxt[:1].isupper() else au[0].upper() + au[1:]
            return au.title() if prev[:1].isupper() else au
        text = rx.sub(repl, text)
    text = BRANDS.sub("", text)
    text = MISSPELT_CARAMEL.sub(lambda m: "caramelis" + m.group(1), text)
    text = IZE.sub(lambda m: m.group(1) + "s" + m.group(2), text)
    for rx, au in NAME_RES:
        def repl(m, au=au):
            w = m.group(0)
            if w.istitle():
                return au.title()        # "Skillet Cakes" -> "Frying Pan Cakes"
            return au[0].upper() + au[1:] if w[0].isupper() else au
        text = rx.sub(repl, text)
    text = re.sub(r"\b(\d+)-\1C\b", r"\1C", text)   # "55-55C" after rounding
    # US "half and half" (half milk, half cream) is light cream. Not "cut in half and half again".
    text = re.sub(r"\bhalf (?:and|&) half\b(?! again)", "light cream", text, flags=re.I)
    return text


# Can sizes sold in Australia. US cans converted from ounces give 153 different sizes
# (8 oz -> 225 g, 10 oz -> 275 g), and the model blends them into cans that do not exist
# ("1.8 kg can"). Every can is snapped to the nearest standard size.
CAN_G = [95, 140, 185, 400, 800]
CAN_ML = [165, 270, 375, 400]
LIQUID_CAN = re.compile(r"\b(?:coconut milk|coconut cream|evaporated milk|milk|stock|broth|"
                        r"consomme|juice|nectar|soda|beer|water)\b")
CAN_RX = re.compile(r"\((\d+(?:\.\d+)?)\s?(g|kg|ml|litres?)\)(\s+)(cans?|tins?)\b", re.I)
# Packets, jars, bottles, boxes and bags: the same idea with packet sizes sold here.
PACK_G = [30, 40, 100, 125, 200, 250, 300, 375, 500, 750, 1000]
PACK_ML = [250, 300, 375, 500, 600, 750, 1000, 1250, 2000]
PACK_RX = re.compile(r"\((\d+(?:\.\d+)?)\s?(g|kg|ml|litres?)\)(\s+)"
                     r"(packages?|packets?|pkts?|jars?|bottles?|box(?:es)?|bags?|tubs?|containers?)\b", re.I)


def fmt_size(n, unit):
    if n >= 1000:
        return f"{n / 1000:g} {'kg' if unit == 'g' else 'litres' if n > 1000 else 'litre'}"
    return f"{n} {unit}"


CUP_WORDS = {0.25: "1/4 cup", 0.5: "1/2 cup", 0.75: "3/4 cup", 1: "1 cup"}


def cups(x):
    if x in CUP_WORDS:
        return CUP_WORDS[x]
    whole, frac = int(x), x - int(x)
    part = {0.25: " 1/4", 0.5: " 1/2", 0.75: " 3/4"}.get(round(frac, 2), "")
    return f"{whole}{part} cups"


def ingredient_line(line):
    """Fixes that only make sense in an ingredient line."""
    # An empty field in the source became the word "None": "1 None egg", "None None oil".
    line = re.sub(r"\bNone\s*", "", line).strip()
    # A US pint is 2 cups.
    line = re.sub(r"^" + NUM + r"\s*pints?\b\.?", lambda m: cups(to_number(m.group(1)) * 2), line, flags=re.I)
    # Abbreviations after the amount: "1 c sugar", "1 t vanilla", "2 T butter", "1 lg. egg".
    line = re.sub(r"^(" + NUM[1:-1] + r")\s?c\b\.?(?=\s)",
                  lambda m: m.group(1) + (" cup" if to_number(m.group(1)) <= 1 else " cups"), line)
    line = re.sub(r"^(" + NUM[1:-1] + r")\s?t\b\.?(?=\s)", r"\1 tsp", line)
    line = re.sub(r"^(" + NUM[1:-1] + r")\s?T\b\.?(?=\s)", r"\1 tbsp", line)
    line = re.sub(r"\blg\.?(?=\s)", "large", line, flags=re.I)
    line = re.sub(r"\bmed\.(?=\s)", "medium", line, flags=re.I)
    line = re.sub(r"\bsm\.(?=\s)", "small", line, flags=re.I)
    return line


def standard_cans(text):
    """Snap can and packet sizes to the nearest size sold in Australia."""
    def snapper(grams, mls):
        def snap(m):
            n, unit = float(m.group(1)), m.group(2).lower()
            if unit in ("kg", "litre", "litres"):
                n *= 1000
            # A bottle holds a liquid: its ounces were fluid ounces, so it is ml. Cans of
            # coconut milk, evaporated milk, stock or juice are labelled in ml here too
            # (condensed milk and creamed corn are not: they are sold by weight).
            after = m.string[m.end():m.end() + 40].lower()
            liquid = (unit in ("ml", "litre", "litres") or m.group(4).lower().startswith("bottle")
                      or (LIQUID_CAN.search(after) is not None and "condensed" not in after
                          and "creamed" not in after))
            sizes, u = (mls, "ml") if liquid else (grams, "g")
            if liquid and m.group(4).lower().startswith(("can", "tin")) and "coconut" in after:
                sizes = [165, 270, 400]          # coconut milk and cream cans
            best = min(sizes, key=lambda c: abs(math.log(n / c)) if n > 0 else c)
            return f"({fmt_size(best, u)}){m.group(3)}{m.group(4)}"
        return snap
    text = CAN_RX.sub(snapper(CAN_G, CAN_ML), text)
    return PACK_RX.sub(snapper(PACK_G, PACK_ML), text)


def clean(text):
    text = text.replace("°", " degrees").replace("½", " 1/2").replace("¼", " 1/4")
    text = text.replace("¾", " 3/4").replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    text = re.sub(r"(\d)\s*\*\s*F\b", r"\1 degrees F", text)   # "350*F"
    # A lost degree sign: "3501F", "3750 degrees F", "4250F" are 350, 375 and 425 F.
    text = re.sub(r"(?<!\d)([2-5]\d[05])[01](\s*(?:degrees?\s*)?F)\b", r"\1\2", text)
    text = re.sub(r"(?<!\d)(1\d\d)(1\d\d)(\s*(?:degrees?\s*)?F)\b", r"\1-\2\3", text)  # "130135F"
    text = re.sub(r"(?<=[a-z])(\d{3}\s*(?:degrees?\s*)?F)\b", r" \1", text)   # "oven450F"
    text = re.sub(r"(?<!\d)([2-5]\d[05])\s*(?:degrees?\s*)?0F\b", r"\1 degrees F", text)  # "350 0F"
    text = re.sub(r"\b(\d+)\*(\d+)\b", r"\1 x \2", text)              # "15*25 cm"
    text = re.sub(r"\b(\d+)\s*\*\s*(\d+\s*cm)\b", r"\1 x \2", text)  # "13 * 23 cm"
    text = re.sub(r"\b(\d{2,3})\s*\*", r"\1 degrees", text)          # "bake 350*"
    text = re.sub(r"\b(\d{2,3}C)\*", r"\1", text)                     # "190C*"
    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_key(table, text):
    low = text.lower()
    for key, words in table.items():
        for w in words:
            # Keywords are regex fragments, so one can carry a lookahead.
            if re.search(r"\b" + w + r"(?:e?s)?\b", low):    # potato, potatoes
                return key
    return None


def tag(title, ner, ings=()):
    # In these US recipes "mincemeat" is the fruit filling (Australian "fruit mince"), and
    # old ones stir beef into it: drop them. A "mince pie" is left alone: with beef in it,
    # it is a beef bake.
    if re.search(r"\bmince\s*meat\b", title, re.I):
        return None, None
    main = find_key(MAINS, title)
    if main is None:
        # Fall back to the first three named ingredients, which are usually the main ones.
        # Eggs are in most baking, so they only count when the title names them.
        main = find_key({k: v for k, v in MAINS.items() if k != "eggs"}, " ".join(ner[:3]))
    if main is None:
        return None, None
    # The main ingredient must be in the ingredient list: a lamb cake has no lamb in it.
    if ings and find_key({main: MAINS[main]}, " ".join(ings)) is None:
        return None, None
    dish = find_key(DISHES, title)
    all_ings = " ".join(ings)
    sweet = re.search(r"\b(?:vanilla|icing|frosting|cake mix|coconut|jelly beans|cinnamon|nutmeg)\b",
                      all_ings, re.I)
    if dish is None:
        dish = "dessert" if main in SWEET_MAINS else DEFAULT_DISH
    # Sweet pies are desserts: chocolate, banana cream and pumpkin pie.
    if dish == "pie" and (main in SWEET_MAINS or (main == "pumpkin" and sweet)):
        dish = "dessert"
    if dish == "dessert" and main in SAVOURY_MAINS:
        if re.search(r"\bcakes?\b", title, re.I) and not sweet:
            dish = "patties"         # fish cakes, potato cakes, savoury lamb cakes
        elif re.search(r"\b(?:loaf|bread)\b", title, re.I) and not sweet:
            dish = DEFAULT_DISH      # meatloaf, salmon loaf
        else:
            return None, None        # the US Easter "lamb cake" and other sweet oddities
    if main in SWEET_MAINS and dish not in ("dessert", "salad", "pie", DEFAULT_DISH):
        return None, None            # chocolate soup, banana stir-fry
    return main, dish


def parse_list(s):
    try:
        v = json.loads(s)
        return [str(x) for x in v] if isinstance(v, list) else None
    except (ValueError, TypeError):
        return None


def convert_row(row, max_chars):
    # Less American: drop the old US community cookbook site and brand sites, and any
    # recipe built on US convenience products, before doing any other work.
    if any(site in row.get("link", "") for site in DROP_SITES):
        return None, "us site"
    raw = row.get("ingredients", "") + " " + row.get("directions", "")
    if US_CONVENIENCE.search(raw + " " + row.get("title", "")):
        return None, "convenience"
    if BRAND_MARK.search(raw + " " + row.get("title", "")):
        return None, "brand"
    title = clean(row.get("title", ""))
    ings = parse_list(row.get("ingredients", ""))
    steps = parse_list(row.get("directions", ""))
    ner = parse_list(row.get("NER", "")) or []
    if not title or not ings or not steps:
        return None, "missing"
    # Written in Australian or British style to begin with (checked before our own
    # conversion adds grams and Celsius): these are repeated in training.
    aussie = len(AU_STYLE.findall(raw)) >= 3
    main, dish = tag(title, ner, ings)
    if main is None:
        return None, "no pick"
    # Dessert ingredients in a savoury pick. A pumpkin, rice, egg or potato recipe with no
    # dish in its title is a dessert filed in the wrong place (Pumpkin Cannoli, rice
    # crispy treats): file it as dessert. Anywhere else it is a sweet-savoury blend (pork
    # with chocolate chips, vanilla soup): drop it.
    if dish != "dessert" and main not in SWEET_MAINS and DESSERT_INGREDIENT.search(" ".join(ings)):
        if main in CAN_BE_DESSERT and dish in (DEFAULT_DISH, "pie"):
            dish = "dessert"
        else:
            return None, "sweet blend"
    if dish == "salad" and CREAM_SOUP.search(raw):
        return None, "convenience"
    # Two or three cream soups in one list (US casseroles) teach the model to copy the
    # same can line again and again: keep recipes with at most one.
    if sum(bool(CREAM_SOUP.search(i)) for i in ings) > 1:
        return None, "two soups"

    def fix(s):
        return standard_cans(australian(convert_units(clean(s))))

    # Tidy titles: drop "(Low-Fat, Heart Healthy)", "--Low Fat And Delicious", a trailing
    # "Recipe" and quotes, and fix "Ball'S".
    title = re.sub(r"\s*\([^)]*\)?", " ", title)
    title = re.sub(r"\s*(?:--|!|:).*$", "", title)
    # Weights in a title ("1 Pound Lasagna", "Bread 1 Lb", "6 Oz. Chocolate Chips"): the
    # ingredient list carries the amounts, so drop them rather than convert them.
    title = re.sub(r"\b\d+(?:\.\d+)?\s*(?:lbs?|pounds?|oz|ounces?)\b\.?", " ", title, flags=re.I)
    title = re.sub(r"\s+recipe\s*$", "", title, flags=re.I)
    title = re.sub(r"[\"*#~]", "", title).strip(" .,-'")
    title = re.sub(r"\s+", " ", title)
    title = australian(title).title() if title.isupper() or title.islower() else australian(title)
    title = re.sub(r"'S\b", "'s", title)
    title = re.sub(r"\bPrawns (?=[A-Z])", "Prawn ", title)
    if len(title) < 3:
        return None, "shape"
    if any(re.search(r"\d \. set\b", i) for i in ings):
        return None, "broken"       # source garbage: "1 . set 1 . 2.5 kg leg of lamb"
    ings = [ingredient_line(fix(i).replace("*", "").strip()) for i in ings if clean(i)]
    ings = [i for i in ings if re.search(r"[A-Za-z]", i)]
    # Drop steps that are only punctuation, such as a stray ")."
    # Steps already numbered ("1. Heat the oil") would come out as "1. 1. Heat the oil".
    steps = [re.sub(r"^(?:\s*(?:step\s*)?\d+\s*[.)]\s*)+", "", s, flags=re.I) for s in steps]
    # Footnote steps ("*For testing purposes, we used ...", "*Find harissa in the
    # international aisle") are magazine notes, not method.
    steps = [s for s in steps if not s.lstrip().startswith("*")]
    steps = [fix(s) for s in steps if len(re.findall(r"[A-Za-z]", s)) >= 3]
    # A recipe whose list has pumpkin and no other squash: the method's "squash" is that
    # pumpkin (the list said "butternut squash", now "butternut pumpkin").
    ing_text = " ".join(ings).lower()
    if "pumpkin" in ing_text and "squash" not in ing_text:
        steps = [re.sub(r"\b(S|s)quash(es)?\b",
                        lambda m: ("P" if m.group(1) == "S" else "p") + "umpkin" + ("s" if m.group(2) else ""), st)
                 for st in steps]
    if len(ings) < 2 or len(steps) < 1 or len(steps) > 10:
        return None, "shape"
    if sum(len(s) for s in steps) < 60:
        return None, "shape"   # a method too short to be a real one

    lines = [f"Main: {main}", f"Dish: {dish}", f"Title: {title}", "Ingredients:"]
    lines += [f"- {i}" for i in ings]
    lines.append("Method:")
    lines += [f"{n}. {s}" for n, s in enumerate(steps, 1)]
    text = "\n".join(lines)
    if CANNED_CREAM.search(text):
        return None, "canned cream"
    if re.search(r"\d\s*(?:degrees?\s*)?F\b", text):
        return None, "fahrenheit"   # a temperature the conversion could not read ("18F")
    if "*" in text:
        return None, "footnote"     # "POM Syrup*", "add the * ingredients"
    if not text.isascii():
        return None, "non-ascii"
    if len(text) > max_chars:
        return None, "too long"
    letters = re.findall(r"[A-Za-z]", text)
    if sum(c.isupper() for c in letters) > 0.4 * len(letters):
        return None, "shouting"     # all-caps recipes
    if "$" in text or re.search(r"\bthru \d", text):
        return None, "advert"       # supermarket specials in an ingredient line
    # Sweet savoury dishes (US sweet dressings, sugary sauces and glazes): a spoonful of
    # sugar is fine. Savoury mains lose recipes with 1/2 cup or more, and salads, soups,
    # curries and stir-fries with 1/4 cup or more.
    if main not in SWEET_MAINS and main != "pumpkin" and dish != "dessert":
        cups = [to_number(q) for q in re.findall(
            r"^- (\d+(?:\s\d/\d)?|\d/\d)\s*cups?\s+(?:of\s+)?(?:(?:white|brown|granulated|caster|"
            r"icing|packed|light|dark)\s+)*sugar", text, re.I | re.M)]
        limit = 0.25 if dish in ("salad", "soup", "curry", "stir-fry") else 0.5
        if cups and max(cups) >= limit:
            return None, "sweet"
    if main == "pumpkin" and dish in ("salad", "soup", "curry", "stir-fry") and re.search(
            r"^- (\d+(?:\s\d/\d)?|\d/\d)\s*cups?\s+(?:of\s+)?(?:\w+\s+)?sugar", text, re.I | re.M):
        return None, "sweet"        # pumpkin soup is not pumpkin pie
    if sum(len(s) < 12 and not s.rstrip().endswith((".", "!", ")")) for s in steps) >= 2:
        return None, "broken"       # a method split into fragments: "Boil", "noodles"
    # Big batch recipes and broken fractions ("12 lb" for 1/2 lb) give huge weights.
    for kg in re.findall(r"\b(\d+(?:\.\d+)?) kg\b", text):
        if float(kg) > 3:
            return None, "too big"
    return text, "kept au" if aussie else "kept"


def records(f):
    """Yield one CSV record at a time as raw text. A few recipes have line breaks inside a
    quoted field, so lines are joined until the quotes balance."""
    buf, quotes = [], 0
    for line in f:
        buf.append(line)
        quotes += line.count('"')
        if quotes % 2 == 0:
            yield "".join(buf)
            buf, quotes = [], 0
    if buf:
        yield "".join(buf)


_HEADER = None
_MAX_CHARS = 900


def _init(header, max_chars):
    global _HEADER, _MAX_CHARS
    _HEADER, _MAX_CHARS = header, max_chars


def _convert_batch(batch):
    rows = csv.DictReader(io.StringIO(_HEADER + "".join(batch)))
    return [convert_row(row, _MAX_CHARS) for row in rows]


def batches(recs, size):
    batch = []
    for r in recs:
        batch.append(r)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("out")
    ap.add_argument("--sample", type=int, default=0, help="keep a random sample of this many recipes")
    ap.add_argument("--max-chars", type=int, default=900,
                    help="drop recipes longer than this (about 220 tokens at a vocab of 8192)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="worker processes")
    ap.add_argument("--min-pick", type=int, default=50,
                    help="grey out main and dish pairs with fewer recipes than this")
    args = ap.parse_args()

    csv.field_size_limit(sys.maxsize)
    rng = random.Random(args.seed)
    reasons, picks = Counter(), Counter()
    seen = set()
    kept = []   # reservoir when sampling, otherwise everything
    n_kept = 0

    with open(args.csv, newline="", encoding="utf-8") as f:
        header = f.readline()
        recs = records(f)
        if args.sample:
            # Sample first, convert second: keep each recipe with a probability that should
            # give about 5 times the sample after dropping, then pick the sample from those.
            est_rows = max(1, os.path.getsize(args.csv) // 1030)
            p = min(1.0, args.sample * 15 / est_rows)
            recs = (r for r in recs if rng.random() < p)

        # Australian-style recipes also go to OUT.au.txt, which prepare_recipes.py repeats
        # in the training split.
        au_path = os.devnull if args.sample else args.out + ".au.txt"
        with open(args.out, "w", encoding="ascii") as out, open(au_path, "w") as au_out, \
                multiprocessing.Pool(args.jobs, _init, (header, args.max_chars)) as pool:
            for results in pool.imap(_convert_batch, batches(recs, 2000)):
                for text, why in results:
                    reasons[why] += 1
                    if text is None:
                        continue
                    key = hash(text.lower())
                    if key in seen:
                        reasons["duplicate"] += 1
                        reasons[why] -= 1
                        continue
                    seen.add(key)
                    picks[tuple(text.split("\n", 2)[:2])] += 1
                    n_kept += 1
                    if args.sample:
                        if len(kept) < args.sample:
                            kept.append(text)
                        else:
                            j = rng.randrange(n_kept)
                            if j < args.sample:
                                kept[j] = text
                    else:
                        out.write(text + "\n<|endoftext|>\n")
                        if why == "kept au":
                            au_out.write(text + "\n<|endoftext|>\n")
            for text in kept:
                out.write(text + "\n<|endoftext|>\n")

    print("rows" + (" sampled" if args.sample else "") + ":",
          sum(v for k, v in reasons.items() if k != "duplicate"))
    for k, v in reasons.most_common():
        print(f"  {k:10s} {v}")
    print("written:", len(kept) if args.sample else n_kept)
    if args.sample and len(kept) < args.sample:
        print("warning: fewer recipes than asked for; raise the sampling rate")
    print("picks (main, dish) with the fewest recipes:")
    for (m, d), v in sorted(picks.items(), key=lambda x: x[1])[:10]:
        print(f"  {m[6:]:10s} {d[6:]:10s} {v}")

    # Recipe counts for every main and dish pair, so the device picker can grey out pairs
    # with too few recipes to learn from. Only meaningful for a full run.
    if not args.sample:
        counts = args.out + ".picks.tsv"
        with open(counts, "w") as f:
            f.write("main\tdish\trecipes\tenabled\n")
            for m in MAINS:
                for d in list(DISHES) + [DEFAULT_DISH]:
                    v = picks.get((f"Main: {m}", f"Dish: {d}"), 0)
                    f.write(f"{m}\t{d}\t{v}\t{'yes' if v >= args.min_pick else 'no'}\n")
        print(f"pick counts: {counts} (pairs under {args.min_pick} are disabled)")


if __name__ == "__main__":
    main()
