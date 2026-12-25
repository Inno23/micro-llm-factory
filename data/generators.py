"""Synthetic training examples for each niche.

Every example is computed from known facts, so the target is correct by construction.
Names, SKUs, fault codes and shipments are invented. No customer or patient data is used.
Each task function takes a random.Random and returns (prompt, completion).
"""
from __future__ import annotations

import json
import math
import random
from fractions import Fraction


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------- 1. Sunny Owl puzzles
CAPITALS = dict(p.split(":") for p in (
    "Alabama:Montgomery|Alaska:Juneau|Arizona:Phoenix|Arkansas:Little Rock|California:Sacramento|"
    "Colorado:Denver|Connecticut:Hartford|Delaware:Dover|Florida:Tallahassee|Georgia:Atlanta|"
    "Hawaii:Honolulu|Idaho:Boise|Illinois:Springfield|Indiana:Indianapolis|Iowa:Des Moines|"
    "Kansas:Topeka|Kentucky:Frankfort|Louisiana:Baton Rouge|Maine:Augusta|Maryland:Annapolis|"
    "Massachusetts:Boston|Michigan:Lansing|Minnesota:Saint Paul|Mississippi:Jackson|"
    "Missouri:Jefferson City|Montana:Helena|Nebraska:Lincoln|Nevada:Carson City|"
    "New Hampshire:Concord|New Jersey:Trenton|New Mexico:Santa Fe|New York:Albany|"
    "North Carolina:Raleigh|North Dakota:Bismarck|Ohio:Columbus|Oklahoma:Oklahoma City|"
    "Oregon:Salem|Pennsylvania:Harrisburg|Rhode Island:Providence|South Carolina:Columbia|"
    "South Dakota:Pierre|Tennessee:Nashville|Texas:Austin|Utah:Salt Lake City|Vermont:Montpelier|"
    "Virginia:Richmond|Washington:Olympia|West Virginia:Charleston|Wisconsin:Madison|"
    "Wyoming:Cheyenne").split("|"))
WORDS = {
    "noun": "dog cat owl teacher robot turtle farmer pirate dragon rabbit baker penguin astronaut fox".split(),
    "verb": "jumps runs sings sleeps dances swims climbs laughs reads paints waits skips".split(),
    "adjective": "happy tiny brave sleepy silly quiet green clever fuzzy gentle proud hungry".split(),
    "adverb": "quickly slowly loudly softly bravely happily neatly calmly gladly often".split(),
}
PLACES = ["at school", "in the park", "by the lake", "near the barn", "on the hill", "after lunch"]
COLORS = "red blue green yellow orange purple brown pink black gray".split()
SHAPES = "heart diamond circle square tree house cross smiley".split()


def arithmetic(r: random.Random, grade: str) -> tuple[str, int]:
    if grade == "K":
        a, b = r.randint(0, 5), r.randint(0, 5)
        return (f"{a} + {b}", a + b) if r.random() < .6 else (f"{max(a, b)} - {min(a, b)}", abs(a - b))
    if grade in "12":
        hi = 10 if grade == "1" else 50
        a, b = r.randint(1, hi), r.randint(1, hi)
        return (f"{a} + {b}", a + b) if r.random() < .5 else (f"{a + b} - {b}", a)
    if grade == "3":
        a, b = r.randint(2, 10), r.randint(2, 10)
        op = r.choice("+-x/")
        if op == "x":
            return f"{a} x {b}", a * b
        if op == "/":
            return f"{a * b} / {b}", a
        a, b = r.randint(100, 499), r.randint(100, 499)
        return (f"{a} + {b}", a + b) if op == "+" else (f"{a + b} - {b}", a)
    a, b = (r.randint(12, 99), r.randint(2, 9)) if grade == "4" else (r.randint(12, 99), r.randint(11, 40))
    return (f"{a} x {b}", a * b) if r.random() < .5 else (f"{a * b} / {b}", a)


def shape_region(shape: str, n: int) -> list[list[int]]:
    """0 = background, 1 = main area, 2 = detail."""
    out = []
    for i in range(n):
        row = []
        for j in range(n):
            x, y = (2 * j + 1) / n - 1, 1 - (2 * i + 1) / n
            ax = abs(x)
            v = 0
            if shape == "heart":
                X, Y = x * 1.25, y * 1.2 + .1
                v = int((X * X + Y * Y - 1) ** 3 - X * X * Y ** 3 <= 0)
                v = 2 if v and X * X + Y * Y < .2 else v
            elif shape == "diamond":
                d = ax + abs(y)
                v = 2 if d < .45 else int(d <= 1)
            elif shape == "circle":
                d = math.hypot(x, y)
                v = 2 if d < .45 else int(d <= .95)
            elif shape == "square":
                d = max(ax, abs(y))
                v = 2 if d < .4 else int(d <= .85)
            elif shape == "tree":
                v = 2 if y < -.5 and ax < .25 else int(y >= -.5 and ax <= (.95 - y) * .6)
            elif shape == "house":
                v = int(ax <= 1.15 * (1 - y)) if y > .1 else int(ax <= .8)
                v = 2 if v and y < -.3 and ax < .27 else v
            elif shape == "cross":
                v = int(ax < .35 or abs(y) < .35)
                v = 2 if ax < .35 and abs(y) < .35 else v
            elif shape == "smiley":
                v = int(math.hypot(x, y) <= 1)
                eye = .2 < ax < .5 and .2 < y < .55
                mouth = -.6 < y < -.25 and ax < .5
                v = 2 if eye or mouth else v
            row.append(v)
        out.append(row)
    return out


def math_set(r):
    g, n = r.choice("K12345"), r.randint(3, 6)
    qs = {}
    while len(qs) < n:
        q, a = arithmetic(r, g)
        qs[q] = a
    return f"<GRADE>{g}<PROBLEM>math, {n} questions", "<ANSWER>" + dumps([{"q": q, "a": a} for q, a in qs.items()])


def grammar_set(r):
    pos, n = r.choice(list(WORDS)), r.randint(3, 5)
    items = []
    for _ in range(n):
        w = {k: r.choice(v) for k, v in WORDS.items()}
        items.append({"q": f"The {w['adjective']} {w['noun']} {w['verb']} {w['adverb']} {r.choice(PLACES)}.", "a": w[pos]})
    return f"<GRADE>{r.choice('2345')}<PROBLEM>grammar, find the {pos}, {n} questions", "<ANSWER>" + dumps(items)


def capitals_set(r):
    n = r.randint(4, 8)
    return (f"<GRADE>{r.choice('45')}<PROBLEM>state capitals, {n} questions",
            "<ANSWER>" + dumps([{"q": s, "a": CAPITALS[s]} for s in r.sample(sorted(CAPITALS), n)]))


def color_grid(r):
    g, shape = r.choice("K12345"), r.choice(SHAPES)
    size = {"K": 9, "1": 9, "2": 12, "3": 12}.get(g, 16)
    key, used = {}, set()
    for code, color in zip("012", r.sample(COLORS, 3)):
        q, a = arithmetic(r, g)
        while a in used:
            q, a = arithmetic(r, g)
        used.add(a)
        key[code] = {"color": color, "q": q, "a": a}
    rows = ["".join(map(str, row)) for row in shape_region(shape, size)]
    return f"<GRADE>{g}<PROBLEM>color by code, {shape}, {size}x{size}", f"<COLOR_KEY>{dumps(key)}<GRID>{dumps(rows)}"


# ---------------------------------------------------------------- 2. STEM tutor
def _signed(n: int) -> str:
    return f"+ {n}" if n >= 0 else f"- {-n}"


def linear_equation(r):
    a, x, b = r.randint(2, 12), r.randint(-12, 20), r.choice([-1, 1]) * r.randint(1, 40)
    c = a * x + b
    return (f"<PROBLEM>Solve for x: {a}x {_signed(b)} = {c}",
            f"<STEP>{'Subtract' if b > 0 else 'Add'} {abs(b)} on both sides: {a}x = {c - b}"
            f"<STEP>Divide both sides by {a}: x = {x}<ANSWER>x = {x}")


def oops_linear(r):
    a, x, b = r.randint(2, 12), r.randint(1, 20), r.randint(1, 40)
    c = a * x + b
    kind = r.choice(["ok", "sign", "arith"])
    s1, s2 = c - b, x
    if kind == "sign":
        s1 = c + b
        s2 = Fraction(s1, a)
    elif kind == "arith":
        s2 = x + r.choice([-1, 1, 2])
    prompt = f"<PROBLEM>{a}x + {b} = {c}<STUDENT_WORK>1) {a}x = {s1} 2) x = {s2}"
    if kind == "ok":
        return prompt, f"<NO_ERROR>Both steps are correct.<ANSWER>x = {x}"
    why = (f"Step 1: {b} was added, but it should be subtracted from both sides." if kind == "sign"
           else f"Step 2: {s1} divided by {a} is not {s2}.")
    fix = f"{a}x = {c} - {b} = {c - b}, so x = {c - b} / {a} = {x}"
    return prompt, f"<OOPS_ERROR>{why}<FIX>{fix}<ANSWER>x = {x}"


def add_fractions(r):
    b, d = r.randint(2, 12), r.randint(2, 12)
    a, c = r.randint(1, b), r.randint(1, d)
    l = math.lcm(b, d)
    p, q = a * l // b, c * l // d
    f = Fraction(p + q, l)
    return (f"<PROBLEM>Add: {a}/{b} + {c}/{d}",
            f"<STEP>Common denominator: {l}<STEP>{a}/{b} = {p}/{l} and {c}/{d} = {q}/{l}"
            f"<STEP>{p} + {q} = {p + q}, giving {p + q}/{l}<ANSWER>{f}")


def derivative(r):
    a, n, b, c = r.randint(2, 9), r.randint(2, 6), r.randint(1, 12), r.randint(1, 20)
    d = f"{a * n}x" + (f"^{n - 1}" if n > 2 else "")
    return (f"<PROBLEM>Differentiate: f(x) = {a}x^{n} + {b}x + {c}",
            f"<STEP>Power rule: {a}x^{n} becomes {a} x {n} = {a * n}, giving {d}"
            f"<STEP>{b}x becomes {b}, and the constant {c} becomes 0<ANSWER>f'(x) = {d} + {b}")


def quadratic(r):
    p, q = sorted((r.randint(1, 12), r.randint(1, 12)))
    return (f"<PROBLEM>Solve by factoring: x^2 - {p + q}x + {p * q} = 0",
            f"<STEP>Find two numbers with product {p * q} and sum {p + q}: {p} and {q}"
            f"<STEP>(x - {p})(x - {q}) = 0<ANSWER>" + (f"x = {p}" if p == q else f"x = {p} or x = {q}"))


def physics(r):
    a, b = r.randint(2, 60), r.randint(2, 40)
    prob, law, unit = r.choice([
        (f"A {a} kg cart accelerates at {b} m/s^2. Find the net force.", "F = ma", "N"),
        (f"A current of {a} A flows through a {b} ohm resistor. Find the voltage.", "V = IR", "V"),
        (f"A train moves at {a} m/s for {b} s. Find the distance.", "d = vt", "m"),
        (f"A device draws {a} A at {b} V. Find the power.", "P = IV", "W")])
    return f"<PROBLEM>{prob}", f"<STEP>Use {law}<STEP>{a} x {b} = {a * b}<ANSWER>{a * b} {unit}"


# ---------------------------------------------------------------- 3. Dental charting
SURFACES = {"O": "occlusal", "MO": "mesial-occlusal", "DO": "distal-occlusal", "B": "buccal"}
HYGIENE = ["good", "fair", "poor"]


def dental_recall(r):
    """Shorthand to SOAP. Anything absent from the shorthand must be written 'not documented'."""
    child = r.random() < .6
    age = r.randint(3, 12) if child else r.randint(18, 80)
    sex = r.choice("MF")
    cc = r.choice([("no c/o", "No complaints."), ("c/o sens to cold", "Sensitivity to cold."),
                   ("c/o pain w/ chewing", "Pain when chewing."), (None, "Not documented.")])
    teeth = r.sample("ABIJKLST" if child else [2, 3, 14, 15, 18, 19, 30, 31], r.randint(0, 2))
    caries = [(t, r.choice(list(SURFACES))) for t in teeth]
    xray = r.choice([("BWX", "Bitewing radiographs taken."), ("PA", "Periapical radiograph taken."),
                     (None, "Radiographs not documented.")])
    oh = r.choice(HYGIENE + [None])
    ging = r.random() < .3
    fl = r.random() < .5

    parts = [f"{age}yo {sex}", "recall", cc[0], xray[0] and f"{xray[0]} taken"]
    parts += [f"caries #{t} {s}" for t, s in caries] or ["no caries"]
    parts += [oh and f"OH {oh}", "gen marg gingivitis" if ging else None, "prophy", "fl varnish" if fl else None]
    parts += [f"tx plan resto {'/'.join('#' + str(t) for t, _ in caries)}"] if caries else []

    obj = [xray[1]] + [f"Caries on tooth {t}, {SURFACES[s]}." for t, s in caries] or []
    if not caries:
        obj.append("No caries noted.")
    obj.append(f"Oral hygiene {oh}." if oh else "Oral hygiene not documented.")
    if ging:
        obj.append("Generalized marginal gingivitis.")
    assess = ([f"Dental caries, {len(caries)} tooth." if len(caries) == 1 else f"Dental caries, {len(caries)} teeth."] if caries else [])
    assess += ["Gingivitis."] if ging else []
    codes = (["K02.9"] if caries else []) + (["K05.10"] if ging else [])
    plan = ["Prophylaxis completed."] + (["Fluoride varnish applied."] if fl else [])
    plan += [f"Restore tooth {t}." for t, _ in caries]
    return (f"<CHART>{', '.join(p for p in parts if p)}",
            f"<S>{age}-year-old {'male' if sex == 'M' else 'female'}, recall visit. {cc[1]}<O>{' '.join(obj)}"
            f"<A>{' '.join(assess) or 'No disease noted.'}<P>{' '.join(plan)}"
            f"<ICD_CODE>{', '.join(codes) or 'none suggested'}")


# ---------------------------------------------------------------- 4. E-commerce
ITEMS = ["steel water bottle", "cotton t-shirt", "yoga mat", "desk lamp", "phone case", "ceramic mug",
         "canvas tote", "usb-c cable", "dog leash", "notebook set", "beanie", "cutting board"]
SELLERS = ["Harbor Goods", "Pine & Post", "Northline Supply", "Bluebird Trading", "Mesa Wholesale"]
SKU_COLORS = {"BLK": "black", "WHT": "white", "RED": "red", "NVY": "navy", "GRN": "green"}


def _sku(r, item):
    c = r.choice(list(SKU_COLORS))
    return f"{''.join(w[0] for w in item.replace('-', ' ').split()).upper()}{r.randint(100, 999)}-{c}", SKU_COLORS[c]


def _money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def invoice(r):
    seller, num = r.choice(SELLERS), r.randint(1000, 99999)
    y, m, d = r.randint(2024, 2027), r.randint(1, 12), r.randint(1, 28)
    lines, items, total = [], [], 0
    for it in r.sample(ITEMS, r.randint(1, 3)):
        sku, _ = _sku(r, it)
        q, p = r.randint(1, 60), r.randint(199, 8999)
        total += q * p
        lines.append(r.choice([f"{q} x {it} [{sku}] @ ${_money(p)}", f"{sku}  {it.upper()}  qty {q}  {_money(p)} ea",
                               f"{it} ({sku}) - {q}pcs - ${_money(p)}/unit"]))
        items.append({"sku": sku, "item": it, "qty": q, "unit_price": _money(p)})
    head = r.choice([f"{seller} INVOICE #{num}", f"inv no. {num} from {seller}", f"INV-{num} / {seller}"])
    date = r.choice([f"{m:02d}/{d:02d}/{y}", f"{y}-{m:02d}-{d:02d}"])
    sep = r.choice(["\n", " | "])
    # The total is computed in code downstream; asking a small model to sum invoices is unsafe.
    return (f"<INVOICE>{sep.join([head, date, *lines, f'TOTAL ${_money(total)}'])}",
            "<JSON>" + dumps({"seller": seller, "invoice_no": str(num), "date": f"{y}-{m:02d}-{d:02d}",
                              "items": items, "stated_total": _money(total)}))


def inventory_log(r):
    sku, _ = _sku(r, r.choice(ITEMS))
    q, bin_ = r.randint(1, 400), f"{r.choice('ABCDEF')}{r.randint(1, 40)}"
    act, words = r.choice([("received", ["rcvd", "RECV", "got in"]), ("shipped", ["shp", "SHIPPED", "sent out"]),
                           ("damaged", ["dmg", "DAMAGED", "broken"]), ("returned", ["rtn", "RETURN", "came back"])])
    h, mi, note = r.randint(0, 23), r.randint(0, 59), r.choice(["", " ok", " per JT", " chk later"])
    w = r.choice(words)
    text = r.choice([f"{h:02d}:{mi:02d} {w} {q} {sku} bin {bin_}{note}", f"{w} {sku} x{q} @{bin_} {h:02d}:{mi:02d}{note}"])
    return f"<INVENTORY_LOG>{text}", "<JSON>" + dumps({"action": act, "sku": sku, "qty": q, "bin": bin_, "time": f"{h:02d}:{mi:02d}"})


def catalog(r):
    it = r.choice(ITEMS)
    sku, color = _sku(r, it)
    p, s = r.randint(199, 8999), r.choice(["S", "M", "L", None])
    bits = [f"{color} {it}", sku, f"${_money(p)}"] + ([f"sz {s}"] if s else [])
    r.shuffle(bits)
    return f"<SKU>{r.choice(['; ', ' - ', ' / ']).join(bits)}", "<JSON>" + dumps(
        {"sku": sku, "item": it, "color": color, "size": s, "price": _money(p)})


# ---------------------------------------------------------------- 5. CNC and PLC
PLC_FAULTS = [  # invented codes for a fictional controller; replace with the plant's own table
    ("E101", "emergency stop circuit open", "Check e-stop buttons and safety relay wiring."),
    ("E204", "motor overload tripped", "Check for a jam, then motor current and overload setting."),
    ("E310", "analog input under range", "Check the 4-20 mA loop for a broken wire or lost supply."),
    ("E415", "communication timeout", "Check the network cable, switch port and node address."),
    ("E520", "low air pressure", "Check the compressor, regulator and for leaks."),
    ("E633", "guard door open", "Close the guard and check the interlock switch."),
    ("E742", "drive over temperature", "Check the cabinet fan, filter and load."),
    ("E856", "position sensor lost", "Check the proximity sensor gap, cable and target."),
]
SAFETY = "Qualified person only. Lock out and tag out before opening guards or panels."


def plc_fault(r):
    code, cause, fix = r.choice(PLC_FAULTS)
    line, st, h, m, s, n = r.randint(1, 12), r.randint(1, 30), r.randint(0, 23), r.randint(0, 59), r.randint(0, 59), r.randint(1, 9)
    text = r.choice([f"{h:02d}:{m:02d}:{s:02d} LINE{line} STN{st} FAULT {code} CNT={n}",
                     f"[{h:02d}:{m:02d}:{s:02d}] alarm={code} line={line} station={st} repeats={n}"])
    return f"<PLC_FAULT>{text}", f"<DIAGNOSIS>Line {line}, station {st}: {cause}. Seen {n} time{'s' * (n > 1)}.<FIX>{fix}<SAFETY>{SAFETY}"


def gcode_check(r):
    t, s, f, x, y, z = r.randint(1, 24), r.randint(8, 120) * 100, r.randint(2, 60) * 10, r.randint(1, 200), r.randint(1, 200), r.randint(1, 20)
    kind = r.choice(["ok", "feed", "spindle", "offset", "arc"])
    arc = kind == "arc" or r.random() < .3
    prog = ["G21 G90 G17", f"T{t} M06"]
    if kind != "spindle":
        prog.append(f"S{s} M03")
    prog.append(f"G00 X{x} Y{y}")
    prog.append("G00 Z5" if kind == "offset" else f"G43 H{t} Z5")
    prog.append(f"G01 Z-{z}" + ("" if kind == "feed" else f" F{f}"))
    if arc:
        prog.append(f"G02 X{x + 10} Y{y}" + ("" if kind == "arc" else " I5 J0"))
    prog += ["G00 Z5", "M05", "M30"] if kind != "spindle" else ["G00 Z5", "M30"]
    diag, fix = {
        "ok": ("No problem found in the checked items: spindle, feed, tool length offset, arc center.", "No change suggested."),
        "feed": (f"G01 Z-{z} has no feed rate.", f"Add an F value to the G01 Z-{z} line."),
        "spindle": ("The spindle is never started before cutting.", "Add S and M03 after the tool change."),
        "offset": (f"Tool length offset is not applied for T{t}.", f"Use G43 H{t} on the first Z move."),
        "arc": (f"G02 X{x + 10} Y{y} has no arc center or radius.", "Add I and J, or R, to the G02 line."),
    }[kind]
    return "<GCODE>" + "\n".join(prog), f"<DIAGNOSIS>{diag}<FIX>{fix}<SAFETY>Simulate and dry run before cutting."


# ---------------------------------------------------------------- 6. Freight and customs
HS = {  # six-digit international subheadings
    "laptop computers": "8471.30", "smartphones": "8517.13", "cotton t-shirts, knitted": "6109.10",
    "wooden shelving units": "9403.60", "brake pads for cars": "8708.30", "roasted coffee, not decaffeinated": "0901.21",
    "new passenger car tires": "4011.10", "plastic toys": "9503.00", "lithium-ion batteries": "8507.60",
    "plastic bottles, empty": "3923.30", "wine in 750 ml bottles": "2204.21",
}
PORTS = {"Shanghai": "CNSHA", "Los Angeles": "USLAX", "Rotterdam": "NLRTM", "Singapore": "SGSIN", "Hamburg": "DEHAM",
         "Busan": "KRPUS", "New York": "USNYC", "Santos": "BRSSZ"}
SHIPPERS = ["Orient Crest Ltd", "Vela Exports", "Kestrel Trading Co", "Lumen Industrial", "Santa Rita Foods"]
CONSIGNEES = ["Bayline Imports", "Granite Retail Inc", "Fjord Distribution", "Copperfield Stores"]


def _container(r):
    """Valid ISO 6346 number, including the check digit."""
    body = "".join(r.choice("ABCDEFGHKLMNPRSTVWXYZ") for _ in range(3)) + "U" + "".join(r.choice("0123456789") for _ in range(6))
    return body + str(iso6346_check(body))


def iso6346_check(body: str) -> int:
    vals, v = {}, 10
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if v % 11 == 0:
            v += 1
        vals[ch] = v
        v += 1
    return sum((vals[c] if c.isalpha() else int(c)) * 2 ** i for i, c in enumerate(body)) % 11 % 10


def bill_of_lading(r):
    a, b = r.sample(list(PORTS), 2)
    goods = r.choice(list(HS))
    no, sh, co, ct = f"BL{r.randint(100000, 999999)}", r.choice(SHIPPERS), r.choice(CONSIGNEES), _container(r)
    n, kg = r.randint(5, 900), r.randint(100, 24000)
    f = [f"{r.choice(['B/L', 'BOL no', 'Bill of Lading'])} {no}", f"{r.choice(['Shipper', 'SHPR'])}: {sh}",
         f"{r.choice(['Consignee', 'CNEE'])}: {co}", f"POL {a} POD {b}", f"cntr {ct}",
         f"{n} {r.choice(['ctns', 'cartons', 'CTN'])} {goods}", f"{r.choice(['GW', 'gross wt'])} {kg} kg"]
    drop = r.choice([None, None, None, 4, 6])
    if drop:
        f.pop(drop)
    return "<BOL>" + r.choice(["\n", " // "]).join(f), "<JSON>" + dumps(
        {"bl_no": no, "shipper": sh, "consignee": co, "pol": PORTS[a], "pod": PORTS[b],
         "container": None if drop == 4 else ct, "packages": n, "goods": goods, "gross_kg": None if drop == 6 else kg})


def manifest_line(r):
    goods = r.choice(list(HS))
    ct, n, kg = _container(r), r.randint(5, 900), r.randint(100, 24000)
    return (f"<MANIFEST>{r.choice([f'{ct}|{n}|{goods}|{kg}', f'{ct} {n} pkgs {goods} {kg}KG'])}",
            "<JSON>" + dumps({"container": ct, "packages": n, "goods": goods, "gross_kg": kg, "hs_code": HS[goods]}))


TASKS = {
    "sunny_owl_puzzles": {"math_set": math_set, "grammar_set": grammar_set, "capitals_set": capitals_set, "color_grid": color_grid},
    "edu_stem_tutor": {"linear_equation": linear_equation, "oops_linear": oops_linear, "add_fractions": add_fractions,
                       "derivative": derivative, "quadratic": quadratic, "physics": physics},
    "dental_clinic_soap": {"dental_recall": dental_recall},
    "ecom_sku_logs": {"invoice": invoice, "inventory_log": inventory_log, "catalog": catalog},
    "industrial_cnc_plc": {"plc_fault": plc_fault, "gcode_check": gcode_check},
    "freight_customs_bol": {"bill_of_lading": bill_of_lading, "manifest_line": manifest_line},
}

# More niches live in their own file. It must not import this one.
from data.generators_b2b import TASKS as _B2B_TASKS  # noqa: E402

TASKS.update(_B2B_TASKS)
