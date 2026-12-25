"""Checks a model's answer before anyone sees it. No reference answer is needed: each fact is worked out again from the input.

    check(persona, mode, prompt, output) -> {"status": "pass" | "review" | "blocked", "flags": [...], "data": {...}}

blocked   the answer is wrong, broken or unsafe. Don't show it as a result.
review    nothing wrong was found, but part of it could not be checked. A person must look.
pass      every check passed. That is a strong check on inputs in the trained layouts, not a guarantee.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from fractions import Fraction

from data.generators import CAPITALS, COLORS, HS, PLC_FAULTS, PORTS, SAFETY, SKU_COLORS, WORDS, iso6346_check, shape_region
from data.generators_b2b import CAUSES, FINDINGS, PLAN, SPECIES, VISIT, WORK, _database, run_select
from vault.startup_kit.personas import CONTROL, Mode, Persona, parse_prompt

SURFACE = {"MO": "mesial-occlusal", "DO": "distal-occlusal", "O": "occlusal", "B": "buccal"}
TAG = re.compile(r"<[A-Z_]+>")


class Flags(list):
    def block(self, code: str, message: str) -> None:
        self.append({"level": "blocked", "code": code, "message": message})

    def review(self, code: str, message: str) -> None:
        self.append({"level": "review", "code": code, "message": message})

    def note(self, code: str, message: str) -> None:
        self.append({"level": "note", "code": code, "message": message})


def quote(x, n: int = 60) -> str:
    s = str(x).replace("\n", " ")
    return f'"{s[:n]}…"' if len(s) > n else f'"{s}"'


def body(prompt: str) -> str:
    """The text after the first tag."""
    return TAG.sub("", prompt, count=1)


def split_tags(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Text before the first tag, then (tag, content) pairs in order."""
    parts = re.split(r"(<[A-Z_]+>)", text)
    return parts[0], [(t, c.strip()) for t, c in zip(parts[1::2], parts[2::2])]


def looping(text: str) -> bool:
    """The same piece of 6 or more characters at least five times in a row, or one line over and over."""
    if re.search(r"(.{6,80}?)\1{4,}", text, re.S):
        return True
    pieces = [x for x in re.split(r"[\n.{}]|<[A-Z_]+>", text) if len(x) > 12]
    return bool(pieces) and max(Counter(pieces).values()) >= 5


def strict_json(text: str):
    def pairs(items):
        keys = [k for k, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError("the same key appears twice")
        return dict(items)

    def constant(name):
        raise ValueError(f"{name} is not valid JSON")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def compare(f: Flags, got: dict, want: dict, names: dict | None = None) -> None:
    """Each field against what the input says. A want value of ... means it could not be read from the input."""
    if set(got) != set(want):
        lost, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        f.block("wrong_fields", "Wrong set of fields." + (f" Missing: {', '.join(lost)}." if lost else "") + (f" Unexpected: {', '.join(extra)}." if extra else ""))
        return
    for k, w in want.items():
        g, name = got[k], (names or {}).get(k, k)
        if w is ...:
            if g is not None:
                f.review("not_verified", f"{name}: could not find {quote(g)} in the input with certainty")
        elif type(g) is not type(w) or g != w:
            f.block("wrong_value", f"{name}: the answer says {quote(json.dumps(g))}, the input says {quote(json.dumps(w))}" if w is not None
                    else f"{name}: {quote(g)} is not in the input")


def one(pattern: str, text: str, flags=0):
    """The only match in the text, None if there is none, or ... if there are several different ones."""
    hits = list(dict.fromkeys(m if isinstance(m, str) else tuple(m) for m in re.findall(pattern, text, flags)))
    return None if not hits else hits[0] if len(hits) == 1 else ...


def leftovers(f: Flags, pieces: list[str]) -> None:
    if pieces := [p.strip() for p in pieces if p.strip()]:
        f.review("unread_input", "This part of the input is outside what the model was trained on, so it may be missing from the answer: "
                 + "; ".join(quote(p, 40) for p in pieces[:4]) + (f" and {len(pieces) - 4} more" if len(pieces) > 4 else ""))


def iso_date(text: str):
    found = {f"{y}-{int(m):02d}-{int(d):02d}" for y, m, d in re.findall(r"\b(\d{4})-(\d\d)-(\d\d)\b", text)}
    found |= {f"{y}-{int(m):02d}-{int(d):02d}" for m, d, y in re.findall(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text)}
    if len(found) != 1:
        return ... if found else None
    d = found.pop()
    ok = 1 <= int(d[5:7]) <= 12 and 1 <= int(d[8:]) <= 31
    return d if ok else ...


# ---------------------------------------------------------------- 1. puzzles
def solve(q: str):
    m = re.fullmatch(r"(\d+) ([-+x/]) (\d+)", q) if isinstance(q, str) else None
    if not m:
        return None
    a, b = int(m[1]), int(m[3])
    return {"+": a + b, "-": a - b, "x": a * b}[m[2]] if m[2] != "/" else Fraction(a, b) if b else None


def _sum_ok(f: Flags, q, a) -> None:
    right = solve(q)
    if right is None:
        f.block("bad_question", f"Not a question that can be checked: {quote(q)}")
    elif isinstance(a, bool) or not isinstance(a, int) or a != right:
        f.block("wrong_math", f"{q} = {right}, not {a}")


def _fits_grade(q: str, g: str) -> bool:
    m = re.fullmatch(r"(\d+) ([-+x/]) (\d+)", q)
    if not m:
        return True
    a, op, b = int(m[1]), m[2], int(m[3])
    if g in "K12":
        return op in "+-" and max(a, b) <= {"K": 5, "1": 20, "2": 100}[g] and (g == "K" or a <= {"1": 20, "2": 100}[g])
    if g == "3":
        return max(a, b) <= (998 if op in "+-" else 100)
    return op in "x/" and b <= (9 if g == "4" else 40)


def puzzles(f: Flags, m: Mode, prompt: str, out: dict, p: Persona) -> object:
    g = re.match(r"<GRADE>(.)", prompt)[1]
    if not parse_prompt(p, prompt):
        f.review("unusual_input", "The request is not one the model was trained on, so it may have made something else")
    if m.key == "color":
        shape, size = re.search(r"code, (\w+), (\d+)x", prompt).groups()
        key, rows = strict_json(out["<COLOR_KEY>"]), strict_json(out["<GRID>"])
        if not isinstance(key, dict) or not isinstance(rows, list) or not all(isinstance(r, str) for r in rows) or not all(isinstance(v, dict) and set(v) == {"color", "q", "a"} for v in key.values()):
            f.block("wrong_fields", "The color key or the grid has the wrong structure")
            return None
        for v in key.values():
            _sum_ok(f, v["q"], v["a"])
            if v["color"] not in COLORS:
                f.block("bad_color", f"Unknown color: {quote(v['color'])}")
            if not _fits_grade(str(v["q"]), g):
                f.review("grade_level", f"{v['q']} may not suit grade {g}")
        for what, vals in (("answer", [v["a"] for v in key.values()]), ("color", [v["color"] for v in key.values()])):
            if len(set(map(str, vals))) < len(vals):
                f.block("ambiguous", f"Two codes share the same {what}, so the picture cannot be colored correctly")
        if len(rows) != int(size) or any(len(r) != int(size) for r in rows):
            f.block("bad_grid", f"The grid is not {size} by {size}")
        elif set("".join(rows)) != set(key):
            f.block("bad_grid", "The grid and the color key use different codes")
        else:
            want = ["".join(map(str, r)) for r in shape_region(shape, int(size))]
            off = sum(a != b for x, y in zip(rows, want) for a, b in zip(x, y))
            if off > .02 * int(size) ** 2:
                f.block("bad_picture", f"{off} of {int(size) ** 2} squares are wrong for a {shape}")
            elif off:
                f.note("bad_picture", f"{off} square{'s are' if off > 1 else ' is'} slightly off for a {shape}")
        return {"key": key, "grid": rows}
    items = strict_json(out["<ANSWER>"])
    if not isinstance(items, list) or not all(isinstance(i, dict) and set(i) == {"q", "a"} and isinstance(i["q"], str) for i in items):
        f.block("wrong_fields", "The questions have the wrong structure")
        return None
    n = int(re.search(r"(\d+) questions", prompt)[1])
    if len(items) != n:
        f.block("wrong_count", f"{len(items)} questions instead of {n}")
    if twice := [q for q, c in Counter(i["q"] for i in items).items() if c > 1]:
        f.block("repeated", f"Repeated question: {quote(twice[0])}")
    for i in items:
        if m.key == "math":
            _sum_ok(f, i["q"], i["a"])
            if not _fits_grade(i["q"], g):
                f.review("grade_level", f"{i['q']} may not suit grade {g}")
        elif m.key == "capitals":
            if i["q"] not in CAPITALS:
                f.block("wrong_fact", f"{quote(i['q'])} is not a US state")
            elif CAPITALS[i["q"]] != i["a"]:
                f.block("wrong_fact", f"The capital of {i['q']} is {CAPITALS[i['q']]}, not {i['a']}")
        else:
            pos = re.search(r"find the (\w+)", prompt)[1]
            words = re.findall(r"\w+", i["q"])
            if i["a"] not in words:
                f.block("wrong_fact", f"{quote(i['a'])} is not in the sentence")
            elif i["a"] not in WORDS[pos]:
                f.block("wrong_fact", f"{quote(i['a'])} is not a known {pos}")
            elif sum(w in WORDS[pos] for w in words) > 1:
                f.block("ambiguous", f"The sentence has more than one {pos}: {quote(i['q'])}")
    if m.key == "grammar" and "find the noun" in prompt and any(re.search(r"\b(school|park|lake|barn|hill|lunch)\b", i["q"]) for i in items):
        f.note("two_nouns", 'Endings like "at school" hold a second noun. Drop them before printing noun questions.')
    return items


# ---------------------------------------------------------------- 2. tutor
def _signed(n) -> str:
    return f"+ {n}" if n >= 0 else f"- {-n}"


def tutor_answer(m: Mode, text: str) -> str | None:
    """The full worked answer, for problems this can solve. None otherwise."""
    if m.key == "student":
        hit = re.fullmatch(r"(\d+)x \+ (\d+) = (\d+)<STUDENT_WORK>1\) (\d+)x = (-?\d+) 2\) x = (-?\d+(?:/\d+)?)", text)
        if not hit:
            return None
        a, b, c, a2, s1 = map(int, hit.groups()[:5])
        if a != a2 or a == 0 or "/0" in hit[6]:
            return None
        s2, x = Fraction(hit[6]), Fraction(c - b, a)
        if s1 == c - b and s2 == x:
            return f"<NO_ERROR>Both steps are correct.<ANSWER>x = {x}"
        if s1 == c + b and b and s2 == Fraction(s1, a):
            why = f"Step 1: {b} was added, but it should be subtracted from both sides."
        elif s1 == c - b:
            why = f"Step 2: {s1} divided by {a} is not {hit[6]}."
        else:
            return None
        return f"<OOPS_ERROR>{why}<FIX>{a}x = {c} - {b} = {c - b}, so x = {c - b} / {a} = {x}<ANSWER>x = {x}"
    if hit := re.fullmatch(r"Solve for x: (\d+)x ([+-]) (\d+) = (-?\d+)", text):
        a, b, c = int(hit[1]), int(hit[3]) * (1 if hit[2] == "+" else -1), int(hit[4])
        if a == 0:
            return None
        x = Fraction(c - b, a)
        return f"<STEP>{'Subtract' if b > 0 else 'Add'} {abs(b)} on both sides: {a}x = {c - b}<STEP>Divide both sides by {a}: x = {x}<ANSWER>x = {x}"
    if hit := re.fullmatch(r"Add: (\d+)/(\d+) \+ (\d+)/(\d+)", text):
        a, b, c, d = map(int, hit.groups())
        if not b or not d:
            return None
        both = Fraction(1, b).denominator * Fraction(1, d).denominator // _gcd(b, d)
        p, q = a * both // b, c * both // d
        return (f"<STEP>Common denominator: {both}<STEP>{a}/{b} = {p}/{both} and {c}/{d} = {q}/{both}<STEP>{p} + {q} = {p + q}, giving {p + q}/{both}"
                f"<ANSWER>{Fraction(p + q, both)}")
    if hit := re.fullmatch(r"Differentiate: f\(x\) = (\d+)x\^(\d+) \+ (\d+)x \+ (\d+)", text):
        a, n, b, c = map(int, hit.groups())
        if n < 2:
            return None
        d = f"{a * n}x" + (f"^{n - 1}" if n > 2 else "")
        return f"<STEP>Power rule: {a}x^{n} becomes {a} x {n} = {a * n}, giving {d}<STEP>{b}x becomes {b}, and the constant {c} becomes 0<ANSWER>f'(x) = {d} + {b}"
    if hit := re.fullmatch(r"Solve by factoring: x\^2 - (\d+)x \+ (\d+) = 0", text):
        s, t = int(hit[1]), int(hit[2])
        root = next((p for p in range(1, min(s, 10 ** 5)) if p * (s - p) == t and p <= s - p), None)
        if root is None:
            return None
        q = s - root
        return (f"<STEP>Find two numbers with product {t} and sum {s}: {root} and {q}<STEP>(x - {root})(x - {q}) = 0<ANSWER>"
                + (f"x = {root}" if root == q else f"x = {root} or x = {q}"))
    for pattern, law, unit in ((r"A (\d+) kg cart accelerates at (\d+) m/s\^2\. Find the net force\.", "F = ma", "N"),
                               (r"A current of (\d+) A flows through a (\d+) ohm resistor\. Find the voltage\.", "V = IR", "V"),
                               (r"A train moves at (\d+) m/s for (\d+) s\. Find the distance\.", "d = vt", "m"),
                               (r"A device draws (\d+) A at (\d+) V\. Find the power\.", "P = IV", "W")):
        if hit := re.fullmatch(pattern, text):
            a, b = int(hit[1]), int(hit[2])
            return f"<STEP>Use {law}<STEP>{a} x {b} = {a * b}<ANSWER>{a * b} {unit}"
    return None


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def _claims(f: Flags, text: str) -> None:
    """Arithmetic written in the answer, for problems with no full solution to compare against."""
    for a, op, b, c in re.findall(r"(?<![\w./^])(-?\d+) ([-+x/]) (\d+) = (-?\d+)(?![\w./])", text):
        a, b, c = int(a), int(b), int(c)
        right = {"+": a + b, "-": a - b, "x": a * b}.get(op, Fraction(a, b) if op == "/" and b else None)
        if right is not None and right != c:
            f.block("wrong_math", f"{a} {op} {b} = {right}, not {c}")


def tutor(f: Flags, m: Mode, prompt: str, out: dict, raw: str) -> object:
    want, tags = tutor_answer(m, body(prompt)), split_tags(raw)[1]
    if want is None:
        _claims(f, raw)
        f.review("not_verified", "No automatic check covers this problem. Work it out by hand before using the answer.")
    else:
        w = split_tags(want)[1]
        if tags != w:
            right = w[-1][1]
            if out["<ANSWER>"] != right:
                f.block("wrong_math", f"The answer is {right}, not {out['<ANSWER>']}")
            for (a, x), (b, y) in zip(tags, w):
                if (a, x) != (b, y) and a != "<ANSWER>":
                    f.block("wrong_step", f"Wrong step: {quote(x, 90)} should be {quote(y, 90)}")
            if len(tags) != len(w):
                f.block("wrong_step", f"The working has {len(tags) - 1} steps instead of {len(w) - 1}")
    steps = [{"tag": t.strip("<>").replace("_", " ").lower(), "text": c} for t, c in tags if t != "<ANSWER>"]
    return {"steps": steps, "answer": out.get("<ANSWER>")}


# ---------------------------------------------------------------- 3 and 8. clinical notes
def _sentences(text: str) -> list[str]:
    return [s for s in re.findall(r"[^.]+(?:\.(?=\d)[^.]*)*\.", text)] and [s.strip() for s in re.split(r"(?<=\.)\s+", text) if s.strip()]


def _compare_note(f: Flags, out: dict, want: dict[str, list[str]], unread: list[str]) -> None:
    """Sentence by sentence: anything added is an invention, anything missing is an omission."""
    for tag, expected in want.items():
        got = _sentences(out[tag]) if tag != "<ICD_CODE>" else [x.strip() for x in out[tag].split(",")]
        name = {"<S>": "Subjective", "<O>": "Objective", "<A>": "Assessment", "<P>": "Plan", "<ICD_CODE>": "Codes"}[tag]
        extra, lost = list((Counter(got) - Counter(expected)).elements()), list((Counter(expected) - Counter(got)).elements())
        for x in extra:
            f.block("invented", f"{name}: {quote(x)} does not match the chart")
        for x in lost:
            f.block("left_out", f"{name}: should say {quote(x)}")
        if not extra and not lost and got != expected:
            f.review("order", f"{name}: the sentences are in a different order from the chart")
    leftovers(f, unread)


DENTAL = {"recall": None, "no c/o": ("<S>", "No complaints."), "c/o sens to cold": ("<S>", "Sensitivity to cold."), "c/o pain w/ chewing": ("<S>", "Pain when chewing."),
          "BWX taken": ("x", "Bitewing radiographs taken."), "PA taken": ("x", "Periapical radiograph taken."), "no caries": None, "gen marg gingivitis": None,
          "prophy": ("<P>", "Prophylaxis completed."), "fl varnish": ("<P>", "Fluoride varnish applied."), "OH good": None, "OH fair": None, "OH poor": None}


def dental(f: Flags, m: Mode, prompt: str, out: dict) -> object:
    text = body(prompt)
    parts, unread, teeth, resto, who = [re.sub(r"\s+", " ", p).strip() for p in text.split(",")], [], [], [], None
    seen = {k: False for k in DENTAL}
    for p in parts:
        if hit := re.fullmatch(r"(\d{1,3})yo ([MF])", p):
            who = hit.groups() if who is None else ...
        elif hit := re.fullmatch(r"caries #(\w+) (MO|DO|O|B)", p):
            teeth.append(hit.groups())
        elif hit := re.fullmatch(r"tx plan resto (#\w+(?:/#\w+)*)", p):
            resto += re.findall(r"#(\w+)", hit[1])
        elif p in seen and not seen[p]:
            seen[p] = True
        else:
            unread.append(p)
    if who in (None, ...):
        f.review("not_verified", "The chart has no single clear age and sex")
        leftovers(f, unread)
        _numbers(f, text, out)
        return {t.strip("<>").lower(): c for t, c in out.items()}
    if not 0 < int(who[0]) <= 110:
        f.review("odd_input", f"Age {who[0]} looks wrong")
    for t, _ in teeth:
        if not re.fullmatch(r"[A-T]|[1-9]|[12]\d|3[0-2]", t):
            f.review("odd_input", f"There is no tooth {quote(t)}")
    if seen["no caries"] and teeth:
        f.review("odd_input", 'The chart says both "no caries" and caries on a tooth')
    if len({t for t, _ in teeth}) < len(teeth) or {t for t, _ in teeth} != set(resto):
        f.review("odd_input", "The teeth with caries and the teeth to restore are not the same")
    if sum(seen[k] for k in ("no c/o", "c/o sens to cold", "c/o pain w/ chewing")) > 1 or sum(seen[f"OH {x}"] for x in ("good", "fair", "poor")) > 1:
        f.review("odd_input", "The chart contradicts itself")
    cc = next((DENTAL[k][1] for k in ("no c/o", "c/o sens to cold", "c/o pain w/ chewing") if seen[k]), "Not documented.")
    oh, ging = next((x for x in ("good", "fair", "poor") if seen[f"OH {x}"]), None), seen["gen marg gingivitis"]
    if not seen["prophy"]:
        f.review("odd_input", "The chart has no cleaning (prophy). The model was only trained on visits with one.")
    obj = [next((DENTAL[k][1] for k in ("BWX taken", "PA taken") if seen[k]), "Radiographs not documented.")]
    obj += [f"Caries on tooth {t}, {SURFACE[s]}." for t, s in teeth] or ["No caries noted."]
    obj += [f"Oral hygiene {oh}." if oh else "Oral hygiene not documented."] + ["Generalized marginal gingivitis."] * ging
    want = {"<S>": [f"{who[0]}-year-old {'male' if who[1] == 'M' else 'female'}, recall visit.", cc], "<O>": obj,
            "<A>": ([f"Dental caries, {len(teeth)} {'tooth' if len(teeth) == 1 else 'teeth'}."] if teeth else []) + ["Gingivitis."] * ging or ["No disease noted."],
            "<P>": ["Prophylaxis completed."] * seen["prophy"] + ["Fluoride varnish applied."] * seen["fl varnish"] + [f"Restore tooth {t}." for t in resto],
            "<ICD_CODE>": ["K02.9"] * bool(teeth) + ["K05.10"] * ging or ["none suggested"]}
    _compare_note(f, out, want, unread)
    return {t.strip("<>").lower(): c for t, c in out.items()}


def _numbers(f: Flags, text: str, out: dict) -> None:
    """The last line of defence when the input cannot be read: numbers in the answer must come from the input."""
    have = set(re.findall(r"\d+(?:\.\d+)?", text))
    for n in dict.fromkeys(x for t, c in out.items() if t != "<ICD_CODE>" for x in re.findall(r"\d+(?:\.\d+)?", c)):
        if n not in have:
            f.block("invented", f"The number {n} is not in the input")


def vet(f: Flags, m: Mode, prompt: str, out: dict) -> object:
    text, note = body(prompt), {t.strip("<>").lower(): c for t, c in out.items()}
    parts, unread, v = [p.strip() for p in re.split(r", | / ", text)], [], {}
    found, plan = [], []

    def keep(k, x):
        if k in v and v[k] != x:
            f.review("odd_input", f"The chart gives two different values for {k}")
        v[k] = x
    species = {"K9": "canine", "canine": "canine", "fel": "feline", "feline": "feline"}
    for p in parts:
        if hit := re.fullmatch(r"(\d{1,2})yo (MN|FS|M|F) (K9|canine|fel|feline) (\w[\w ]*)", p):
            keep("patient", (hit[1], {"MN": "neutered male", "FS": "spayed female", "M": "intact male", "F": "intact female"}[hit[2]], species[hit[3]], hit[4]))
        elif hit := re.fullmatch(r"(\d+(?:\.\d+)?)kg", p):
            keep("weight", hit[1])
        elif hit := re.fullmatch(r"(T|HR|RR) (\d+(?:\.\d+)?)", p):
            keep(hit[1], hit[2])
        elif hit := re.fullmatch(r"BCS (\d)/9", p):
            keep("BCS", hit[1])
        elif p in VISIT:
            keep("reason", p)
        elif p in FINDINGS:
            found.append(p)
        elif p in PLAN:
            plan.append(p)
        elif p not in ("BAR", "PE WNL"):
            unread.append(p)
    lost = [k for k in ("patient", "weight", "reason") if k not in v]
    if lost or "BAR" not in parts:
        f.review("not_verified", "The chart does not clearly give: " + ", ".join(lost + (["BAR"] if "BAR" not in parts else [])))
        leftovers(f, unread)
        _numbers(f, text, out)
        return note
    if found and "PE WNL" in parts:
        f.review("odd_input", "The chart says both PE WNL and a finding")
    age, sex, sp, breed = v["patient"]
    if "T" in v and not 90 <= float(v["T"]) <= 110:
        f.review("odd_input", f"Temperature {v['T']} looks wrong")
    if "HR" in v and not 20 <= float(v["HR"]) <= 350:
        f.review("odd_input", f"Heart rate {v['HR']} looks wrong")
    obj = ["Bright, alert and responsive.", f"Temperature {v['T']} F." if "T" in v else "Temperature not documented.", f"Heart rate {v['HR']}." if "HR" in v else "Heart rate not documented.",
           f"Respiratory rate {v['RR']}." if "RR" in v else "Respiratory rate not documented.", f"Weight {v['weight']} kg.",
           f"Body condition {v['BCS']}/9." if "BCS" in v else "Body condition not documented."]
    obj += [FINDINGS[x][0] for x in found] or ["Physical exam within normal limits."]
    a = [FINDINGS[x][1] for x in found] + (["Temperature above the usual range."] if "T" in v and float(v["T"]) > SPECIES[sp][1][1] else [])
    if not plan:
        f.review("odd_input", "The chart has no plan that the model knows")
    _compare_note(f, out, {"<S>": [f"{age}-year-old {sex} {sp}, {breed}.", VISIT[v["reason"]]], "<O>": obj, "<A>": a or ["No abnormalities documented."], "<P>": [PLAN[x] for x in plan]}, unread)
    return note


# ---------------------------------------------------------------- 4. e-commerce
SKU = r"\b[A-Z]{1,6}\d{3}-[A-Z]{3}\b"
ACTIONS = {"received": ["rcvd", "recv", "got in"], "shipped": ["shp", "shipped", "sent out"], "damaged": ["dmg", "damaged", "broken"], "returned": ["rtn", "return", "came back"]}


def cents(s) -> int | None:
    m = re.fullmatch(r"(\d+)\.(\d\d)", s) if isinstance(s, str) else None
    return int(m[1]) * 100 + int(m[2]) if m else None


def ecommerce(f: Flags, m: Mode, prompt: str, out: dict) -> object:
    d, text = strict_json(out["<JSON>"]), body(prompt)
    if not isinstance(d, dict):
        f.block("wrong_fields", "The answer is not a JSON object")
        return d
    if m.key == "inventory":
        rest = text
        sku, when, where = one(SKU, text), one(r"\b(\d\d:\d\d)\b", text), one(r"(?:\bbin |@)([A-Z]\d+)\b", text)
        acts = [a for a, ws in ACTIONS.items() if any(re.search(rf"\b{w}\b", text, re.I) for w in ws)]
        for piece in (sku, when, where):
            rest = rest.replace(piece, " ") if isinstance(piece, str) else rest
        qty = one(r"(?<![\w.-])x?(\d+)\b", rest)
        if isinstance(when, str) and not (int(when[:2]) < 24 and int(when[3:]) < 60):
            f.review("odd_input", f"{when} is not a time")
        if qty == "0":
            f.review("odd_input", "The quantity is 0")
        compare(f, d, {"action": acts[0] if len(acts) == 1 else ... if acts else None, "sku": sku, "qty": int(qty) if isinstance(qty, str) else qty, "bin": where, "time": when})
        words = re.sub(r"\b(bin|per JT|ok|chk later|" + "|".join(w for ws in ACTIONS.values() for w in ws) + r")\b|x?\d+|@", " ", rest, flags=re.I)
        leftovers(f, re.split(r"\s{2,}", words) if words.strip() else [])
    elif m.key == "listing":
        parts = [p.strip() for p in re.split(r"; | - | / ", text)]
        sku = one(SKU, text)
        only = lambda found: None if not found else found[0] if len(found) == 1 else ...            # noqa: E731
        price = only([p[1:] for p in parts if re.fullmatch(r"\$\d+\.\d\d", p)])
        size = only([p[3:] for p in parts if re.fullmatch(r"sz [SML]", p)])
        names = [p for p in parts if p != sku and not re.fullmatch(r"\$\d+\.\d\d|sz [SML]", p)]
        hit = re.fullmatch(rf"({'|'.join(SKU_COLORS.values())}) (.+)", names[0]) if names else None
        compare(f, d, {"sku": sku, "item": hit[2] if hit else ... if names else None, "color": hit[1] if hit else ... if names else None, "size": size, "price": price})
        if isinstance(sku, str) and hit and SKU_COLORS.get(sku[-3:]) != hit[1]:
            f.review("odd_input", f"The SKU ends in {sku[-3:]}, but the listing says {hit[1]}")
        leftovers(f, names[1:])
    else:
        lines = [x.strip() for x in re.split(r"\n| \| ", text) if x.strip()]
        head = next((x for x in lines if re.search(r"(INVOICE #|inv no\. |INV-)\d+", x)), "")
        seller = next((h[1] for p in (r"(.+) INVOICE #\d+", r"inv no\. \d+ from (.+)", r"INV-\d+ / (.+)") if (h := re.fullmatch(p, head))), ... if head else None)
        items, other = [], []
        for x in lines:
            if x == head or re.fullmatch(r"\d\d/\d\d/\d{4}|\d{4}-\d\d-\d\d|TOTAL \$\d+\.\d\d", x):
                continue
            hit = (re.fullmatch(rf"(?P<q>\d+) x (?P<i>.+) \[(?P<s>{SKU})\] @ \$(?P<p>\d+\.\d\d)", x) or re.fullmatch(rf"(?P<s>{SKU})\s+(?P<i>.+?)\s+qty (?P<q>\d+)\s+(?P<p>\d+\.\d\d) ea", x)
                   or re.fullmatch(rf"(?P<i>.+) \((?P<s>{SKU})\) - (?P<q>\d+)pcs - \$(?P<p>\d+\.\d\d)/unit", x))
            if hit:
                items.append({"sku": hit["s"], "item": hit["i"].lower(), "qty": int(hit["q"]), "unit_price": hit["p"]})
            else:
                other.append(x)
        total = one(r"TOTAL \$(\d+\.\d\d)", text)
        want = {"seller": seller, "invoice_no": one(r"(?:INVOICE #|inv no\. |INV-)(\d+)", head), "date": iso_date(text), "items": ..., "stated_total": total}
        got = d.get("items")
        compare(f, {**d, "items": None} if "items" in d else d, want)
        if not isinstance(got, list) or not all(isinstance(x, dict) and set(x) == {"sku", "item", "qty", "unit_price"} for x in got):
            f.block("wrong_fields", "The item list has the wrong structure")
        elif got != items:
            for k in range(max(len(got), len(items))):
                if k >= len(got):
                    f.block("left_out", f"Missing line: {items[k]['sku']}")
                elif k >= len(items):
                    (f.review if other else f.block)("invented", f"Line {got[k]['sku']} was not found in the invoice")
                elif got[k] != items[k]:
                    compare(f, got[k], items[k], {x: f"line {k + 1} {x}" for x in items[k]})
        if not items:
            f.review("not_verified", "No invoice line could be read for checking")
        elif isinstance(total, str) and not other and (s := sum(i["qty"] * cents(i["unit_price"]) for i in items)) != cents(total):
            f.review("does_not_add_up", f"The invoice says {total}, but its lines add up to {s // 100}.{s % 100:02d}")
        if any(i["qty"] == 0 for i in items):
            f.review("odd_input", "A line has quantity 0")
        if len({i["sku"] for i in items}) < len(items):
            f.review("odd_input", "The same SKU is billed more than once")
        leftovers(f, other)
    return d


# ---------------------------------------------------------------- 5. CNC and PLC
def industrial(f: Flags, m: Mode, prompt: str, out: dict) -> object:
    text, data = body(prompt), {t.strip("<>").lower(): c for t, c in out.items()}
    if m.key == "fault":
        want_safety = SAFETY
        hit = re.fullmatch(r"\[?(\d\d):(\d\d):(\d\d)\]? (?:LINE(\d+) STN(\d+) FAULT (E\d{3}) CNT=(\d+)|alarm=(E\d{3}) line=(\d+) station=(\d+) repeats=(\d+))", text)
        table = {c: (cause, fix) for c, cause, fix in PLC_FAULTS}
        if not hit:
            f.review("not_verified", "This is not one of the two log layouts the model knows")
            leftovers(f, [text])
            codes = set(re.findall(r"\bE\d{3}\b", text))
            if not codes & set(table):
                f.block("unknown_code", "The log has no fault code from the table, so the diagnosis is a guess")
            _numbers(f, text, {"d": data["diagnosis"]})
        else:
            line, st, code, n = (hit[4], hit[5], hit[6], hit[7]) if hit[4] else (hit[9], hit[10], hit[8], hit[11])
            if code not in table:
                f.block("unknown_code", f"{code} is not in the fault table, so the diagnosis is a guess")
            else:
                cause, fix = table[code]
                want = f"Line {line}, station {st}: {cause}. Seen {n} time{'s' * (int(n) > 1)}."
                if data["diagnosis"] != want:
                    f.block("wrong_diagnosis", f"The diagnosis should be {quote(want, 120)}")
                if data["fix"] != fix:
                    f.block("wrong_fix", f"The fix for {code} is {quote(fix, 120)}")
            if int(hit[1]) > 23 or int(hit[2]) > 59 or int(hit[3]) > 59 or "0" in (line, st, n):
                f.review("odd_input", "The time, line, station or count looks wrong")
    else:
        want_safety = "Simulate and dry run before cutting."
        lines, odd, faults, spindle, comp, tool = [x.strip() for x in text.split("\n") if x.strip()], [], [], False, False, None
        for x in lines:
            if x in ("G21 G90 G17", "M05", "M30") or re.fullmatch(r"G00( [XYZ]-?\d+)+", x):
                if re.search(r"Z-[1-9]", x):
                    f.review("odd_input", f"{x} is a rapid move below Z0, which can crash the tool. The model does not check for that.")
                if x == "M05":
                    spindle = False
                if "Z" in x and tool and not comp:
                    faults.append((f"Tool length offset is not applied for {tool}.", f"Use G43 H{tool[1:]} on the first Z move."))
                    comp = True
            elif hit := re.fullmatch(r"(T\d+) M06", x):
                tool, comp = hit[1], False
            elif hit := re.fullmatch(r"S(\d+) M03", x):
                spindle = True
            elif hit := re.fullmatch(r"G43 H(\d+) Z-?\d+", x):
                comp = True
                if tool and hit[1] != tool[1:]:
                    f.review("odd_input", f"G43 uses offset H{hit[1]} with tool {tool}")
            elif hit := re.fullmatch(r"(G01 Z-?\d+)( F\d+)?", x):
                if not spindle:
                    faults.append(("The spindle is never started before cutting.", "Add S and M03 after the tool change."))
                if not hit[2]:
                    faults.append((f"{hit[1]} has no feed rate.", f"Add an F value to the {hit[1]} line."))
            elif hit := re.fullmatch(r"(G02 X-?\d+ Y-?\d+)( I-?\d+ J-?\d+| R\d+)?", x):
                if not hit[2]:
                    faults.append((f"{hit[1]} has no arc center or radius.", "Add I and J, or R, to the G02 line."))
            else:
                odd.append(x)
        want = faults or [("No problem found in the checked items: spindle, feed, tool length offset, arc center.", "No change suggested.")]
        got = (data["diagnosis"], data["fix"])
        if got not in want:
            (f.block)("wrong_diagnosis", f"The program check finds: {quote(want[0][0], 120)}" if faults or not odd else "The diagnosis does not match the part of the program that could be checked")
        elif len(faults) > 1:
            f.block("left_out", "There is more than one problem. Also: " + "; ".join(quote(w[0], 80) for w in want if w != got))
        if re.search(r"\b[SF]0+\b", text) or "I0 J0" in text:
            f.review("odd_input", "A speed, feed or arc center is zero. The model does not check for that.")
        if not re.search(r"G0?[123]\b", text) or lines[-1:] != ["M30"]:
            f.review("odd_input", "The program has no cut or no M30 at the end")
        leftovers(f, odd)
    if data["safety"] != want_safety:
        f.block("safety", f"The safety line must be {quote(want_safety, 120)}")
    return data


# ---------------------------------------------------------------- 6. freight
def freight(f: Flags, m: Mode, prompt: str, out: dict) -> object:
    d, text = strict_json(out["<JSON>"]), body(prompt)
    if not isinstance(d, dict):
        f.block("wrong_fields", "The answer is not a JSON object")
        return d
    box = r"\b[A-Z]{4}\d{7}\b"
    if m.key == "manifest":
        hit = re.fullmatch(rf"({box})\|(\d+)\|(.+)\|(\d+)", text) or re.fullmatch(rf"({box}) (\d+) pkgs (.+) (\d+)KG", text)
        c, n, goods, kg = hit.groups() if hit else (one(box, text), ..., next((g for g in HS if g in text), ...), ...)
        num = lambda x: int(x) if isinstance(x, str) else x                                        # noqa: E731
        compare(f, d, {"container": c, "packages": num(n), "goods": goods, "gross_kg": num(kg), "hs_code": HS.get(goods, ...) if isinstance(goods, str) else ...})
        if not hit:
            leftovers(f, [text])
            _numbers(f, text, {"j": json.dumps({k: v for k, v in d.items() if k != "hs_code"})})
        elif goods not in HS:
            f.block("unknown_goods", f"{quote(goods)} is not in the HS table, so the code is a guess")
    else:
        parts, want, unread = [x.strip() for x in re.split(r"\n| // ", text) if x.strip()], dict.fromkeys(("bl_no", "shipper", "consignee", "pol", "pod", "container", "packages", "goods", "gross_kg")), []

        def put(k, x):
            want[k] = x if want[k] in (None, x) else ...
        for x in parts:
            if hit := re.fullmatch(r"(?:B/L|BOL no|Bill of Lading) (\w+)", x):
                put("bl_no", hit[1])
            elif hit := re.fullmatch(r"(?:Shipper|SHPR): (.+)", x):
                put("shipper", hit[1])
            elif hit := re.fullmatch(r"(?:Consignee|CNEE): (.+)", x):
                put("consignee", hit[1])
            elif hit := re.fullmatch(r"POL (.+) POD (.+)", x):
                for k, port in (("pol", hit[1]), ("pod", hit[2])):
                    put(k, PORTS.get(port, "?" + port))
            elif hit := re.fullmatch(r"cntr (\w+)", x):
                put("container", hit[1])
            elif hit := re.fullmatch(r"(\d+) (?:ctns|cartons|CTN) (.+)", x):
                put("packages", int(hit[1]))
                put("goods", hit[2])
            elif hit := re.fullmatch(r"(?:GW|gross wt) (\d+) kg", x):
                put("gross_kg", int(hit[1]))
            else:
                unread.append(x)
        for k in ("pol", "pod"):
            if isinstance(want[k], str) and want[k][0] == "?":
                f.block("unknown_port", f"{quote(want[k][1:])} is not in the port table, so the code is a guess")
                want[k] = ...
        if unread:                                                # a missing field may be hiding in a line that could not be read
            want = {k: ... if v is None else v for k, v in want.items()}
            _numbers(f, text, {"j": json.dumps(d)})
        compare(f, d, want)
        leftovers(f, unread)
        if isinstance(want["goods"], str) and want["goods"] not in HS:
            f.review("odd_input", f"The model was not trained on {quote(want['goods'])}")
    c = d.get("container")
    if isinstance(c, str) and not (re.fullmatch(r"[A-Z]{4}\d{7}", c) and iso6346_check(c[:10]) == int(c[10])):
        bad = c in text
        (f.review if bad else f.block)("check_digit", f"Container {c} fails its check digit" + (". The input has the same number, so it was probably mistyped there." if bad else ""))
    for k in ("packages", "gross_kg"):
        if d.get(k) == 0:
            f.review("odd_input", f"{k} is 0")
    if d.get("pol") and d.get("pol") == d.get("pod"):
        f.review("odd_input", "The loading and discharge ports are the same")
    return d


# ---------------------------------------------------------------- 7. insurance
def _estimate(text: str) -> tuple[dict, list[str], bool]:
    lines, odd, twice = {}, [], False
    for x in (y.strip() for y in text.split("\n") if y.strip()):
        hit = (re.fullmatch(r"(?P<i>[a-z ]+) (?P<q>\d+) (?P<u>[A-Z]{2}) @ (?P<p>\d+\.\d\d)", x) or re.fullmatch(r"(?P<i>[a-z ]+): (?P<q>\d+)(?P<u>[A-Z]{2}) x \$(?P<p>\d+\.\d\d)", x)
               or re.fullmatch(r"(?P<q>\d+) (?P<u>[A-Z]{2}) (?P<i>[a-z ]+) at (?P<p>\d+\.\d\d)", x))
        if not hit:
            odd.append(x)
            continue
        twice |= hit["i"] in lines
        lines[hit["i"]] = (int(hit["q"]), hit["p"], hit["u"])
    return lines, odd, twice


def insurance(f: Flags, m: Mode, prompt: str, out: dict) -> object:
    d = strict_json(out["<JSON>"])
    if not isinstance(d, dict):
        f.block("wrong_fields", "The answer is not a JSON object")
        return d
    if m.key == "diff":
        a_text, b_text = re.fullmatch(r"<ESTIMATE_A>(.*)<ESTIMATE_B>(.*)", prompt, re.S).groups()
        (a, odd1, t1), (b, odd2, t2) = _estimate(a_text), _estimate(b_text)
        want = {"unchanged": 0, "changed": [], "removed": [i for i in a if i not in b], "added": [{"item": i, "qty": q, "unit_price": p} for i, (q, p, _) in b.items() if i not in a]}
        for i in a:
            if i in b:
                diffs = [{"item": i, "field": n, "a": x, "b": y} for n, x, y in zip(("qty", "unit_price"), a[i], b[i]) if x != y]
                want["changed"] += diffs
                want["unchanged"] += not diffs
        if set(d) != set(want) or not all(isinstance(d[k], list) for k in ("changed", "removed", "added")):
            compare(f, d, want)
        else:
            order = lambda v: sorted(v, key=lambda x: json.dumps(x, sort_keys=True))               # noqa: E731
            for k in ("changed", "removed", "added"):
                lost, extra = [x for x in want[k] if x not in d[k]], [x for x in d[k] if x not in want[k]]
                for x in lost:
                    f.block("left_out", f"{k}: missing {quote(json.dumps(x), 110)}")
                for x in extra:
                    f.block("invented", f"{k}: {quote(json.dumps(x), 110)} does not match the estimates")
                if not lost and not extra and order(d[k]) != order(want[k]):
                    f.block("repeated", f"{k}: the same line is listed twice")
            if d["unchanged"] != want["unchanged"] or isinstance(d["unchanged"], bool):
                f.block("wrong_value", f"unchanged should be {want['unchanged']}, not {quote(d['unchanged'])}")
        if t1 or t2:
            f.review("odd_input", "An estimate lists the same item twice")
        if any(a[i][2] != b[i][2] for i in a if i in b) or any(i in WORK and x[2] != WORK[i] for e in (a, b) for i, x in e.items()):
            f.review("odd_input", "The units of an item do not match")
        if not a or not b:
            f.review("not_verified", "One of the estimates has no line that could be read")
        if new := [i for i in {**a, **b} if i not in WORK]:
            f.review("odd_input", f"The model was not trained on {quote(new[0])}")
        leftovers(f, odd1 + odd2)
    else:
        text, unread, want = body(prompt), [], dict.fromkeys(("claim_no", "policy_no", "loss_date", "cause", "areas", "deductible", "insured_contacted"))
        for x in (p.strip().rstrip(".") for p in re.split(r"\. |; |\n", text) if p.strip()):
            k = val = None
            if hit := re.fullmatch(r"(?:Claim|clm#) (CL-\d+)", x):
                k, val = "claim_no", hit[1]
            elif hit := re.fullmatch(r"(?:policy|pol) (HO\d+)", x):
                k, val = "policy_no", hit[1]
            elif re.fullmatch(r"(?:DOL|loss date) [\d/-]+", x):
                k, val = "loss_date", iso_date(x) or ...
            elif cause := next((c for c, ways in CAUSES.items() if x in ways), None):
                k, val = "cause", cause
            elif x.startswith("affected: "):
                k, val = "areas", x[10:].split(", ")
            elif hit := re.fullmatch(r"(?:ded \$|deductible )(\d+)", x):
                k, val = "deductible", int(hit[1])
            elif x in ("spoke w/ insured", "insured contacted", "left VM", "no contact yet"):
                k, val = "insured_contacted", x in ("spoke w/ insured", "insured contacted")
            else:
                unread.append(x)
                continue
            want[k] = val if want[k] is None or want[k] == val else ...
        if unread:
            want = {k: ... if v is None else v for k, v in want.items()}
            _numbers(f, text.replace("/", " ").replace("-", " ") + " " + str(iso_date(text)), {"j": json.dumps(d)})
        compare(f, d, want)
        leftovers(f, unread)
    return d


# ---------------------------------------------------------------- 9. SQL
DDL = re.compile(r"(?:CREATE TABLE \w+ \((?:\w+ \w+(?: PRIMARY KEY)?)(?:, \w+ \w+(?: PRIMARY KEY)?)*\);\s*)+")


def sql_reference(ddl: str, question: str) -> str | None:
    """The query for the question types the model was trained on, written from the schema. None for any other question."""
    tables = {n: [c.split()[:2] for c in cols.split(", ")] for n, cols in re.findall(r"CREATE TABLE (\w+) \((.*?)\);", ddl)}
    if len(tables) != 2:
        return None
    child = next((n for n, cs in tables.items() if any(c.endswith("_id") for c, _ in cs)), None)
    parent = next((n for n in tables if n != child), None)
    if not child or not parent:
        return None
    cols, pcols = {c for c, _ in tables[child]}, {c for c, _ in tables[parent]}
    fk, date = next(c for c in cols if c.endswith("_id")), next((c for c, k in tables[child] if k == "DATE"), None)
    fn = {"total": "SUM", "average": "AVG", "highest": "MAX"}
    q, c, p = question, re.escape(child), re.escape(parent)
    join = f"FROM {parent} p JOIN {child} c ON c.{fk} = p.id"
    if (h := re.fullmatch(rf"How many {c} since (\d{{4}}-\d\d-\d\d)\?", q)) and date:
        return f"SELECT COUNT(*) FROM {child} WHERE {date} >= '{h[1]}';"
    if (h := re.fullmatch(rf"How many {c} have (\w+) (\w+)\?", q)) and h[1] in cols:
        return f"SELECT COUNT(*) FROM {child} WHERE {h[1]} = '{h[2]}';"
    if (h := re.fullmatch(rf"List the ids of {c} with (\w+) over (\d+)\.", q)) and h[1] in cols:
        return f"SELECT id FROM {child} WHERE {h[1]} > {h[2]};"
    if (h := re.fullmatch(rf"What is the average (\w+) of {c} with (\w+) (\w+)\?", q)) and {h[1], h[2]} <= cols:
        return f"SELECT AVG({h[1]}) FROM {child} WHERE {h[2]} = '{h[3]}';"
    if (h := re.fullmatch(rf"Show the (total|average|highest) (\w+) per (\w+) of {p}\.", q)) and h[2] in cols and h[3] in pcols:
        return f"SELECT p.{h[3]}, {fn[h[1]]}(c.{h[2]}) {join} GROUP BY p.{h[3]};"
    if (h := re.fullmatch(r"Show the (total|average|highest) (\w+) per (\w+)\.", q)) and {h[2], h[3]} <= cols:
        return f"SELECT {h[3]}, {fn[h[1]]}({h[2]}) FROM {child} GROUP BY {h[3]};"
    if (h := re.fullmatch(rf"Top (\d+) {p} by total (\w+), highest first\.", q)) and h[2] in cols:
        return f"SELECT p.name, SUM(c.{h[2]}) AS total {join} GROUP BY p.id ORDER BY total DESC, p.name LIMIT {h[1]};"
    if re.fullmatch(rf"Which {p} have no {c}\?", q):
        return f"SELECT p.name FROM {parent} p LEFT JOIN {child} c ON c.{fk} = p.id WHERE c.id IS NULL;"
    if h := re.fullmatch(rf"Which {p} have more than (\d+) {c}\?", q):
        return f"SELECT p.name {join} GROUP BY p.id HAVING COUNT(*) > {h[1]};"
    return None


def _edge_rows(db: sqlite3.Connection, ddl: str, queries: str) -> None:
    """Rows right at every limit in the queries. Random data alone often cannot tell "over 5" from "over 6"."""
    tables = {n: [c.split()[:2] for c in cols.split(", ")] for n, cols in re.findall(r"CREATE TABLE (\w+) \((.*?)\);", ddl)}
    numbers = sorted({m for n in re.findall(r"(?<![\w'-])\d{1,6}(?![\w'-])", queries) for m in (int(n) - 1, int(n), int(n) + 1)})
    dates = sorted({x for y, m, d in re.findall(r"'(\d{4})-(\d\d)-(\d\d)'", queries) for x in (f"{y}-{m}-{d}", f"{y}-{m}-{int(d) + 1:02d}", f"{int(y) - 1}-12-31", f"{y}-{int(m) + 1:02d}-01")})
    words = sorted(set(re.findall(r"'([A-Za-z_]+)'", queries))) or ["alpha"]
    child = next((t for t, cs in tables.items() if any(c.endswith("_id") for c, _ in cs)), None)
    at = 1000

    def add(table, **given):
        nonlocal at
        at += 1
        row = [given.get(c, at if c == "id" else f"{c}{at}" if c == "name" else 7 if k == "INTEGER" else "2020-01-01" if k == "DATE" else words[0]) for c, k in tables[table]]
        db.execute(f"INSERT INTO {table} VALUES ({','.join('?' * len(row))})", row)
    if not child:
        return
    fk = next(c for c, _ in tables[child] if c.endswith("_id"))
    parent = next((t for t in tables if t != child), None)
    values, states, days = [c for c, k in tables[child] if k == "INTEGER" and c not in ("id", fk)], [c for c, k in tables[child] if k == "TEXT"], [c for c, k in tables[child] if k == "DATE"]
    for w in words:
        for n in numbers:
            add(child, **{fk: 1}, **dict.fromkeys(values, n), **dict.fromkeys(states, w))
        for d in dates:
            add(child, **{fk: 1}, **dict.fromkeys(days, d), **dict.fromkeys(states, w))
    if parent:
        for n in (n for n in numbers if 0 <= n <= 40):           # parents with exactly n rows
            add(parent)
            mine = at
            for _ in range(n):
                add(child, **{fk: mine})


def sql(f: Flags, m: Mode, prompt: str, out: dict) -> object:
    ddl, question = re.fullmatch(r"<SCHEMA>(.*)<QUESTION>(.*)", prompt, re.S).groups()
    q = out["<SQL>"]
    data = {"sql": q}
    if not re.match(r"(SELECT|WITH)\b", q, re.I) or re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|PRAGMA|REPLACE|VACUUM|TRUNCATE|GRANT)\b", re.sub(r"'[^']*'", "''", q), re.I):
        f.block("not_read_only", "Only a single SELECT is allowed")
        return data
    ddl = re.sub(r"\s+", " ", ddl).strip()
    if not DDL.fullmatch(ddl + " ") and not DDL.fullmatch(ddl):
        f.review("not_verified", "The schema has more than plain CREATE TABLE lines, so the query was not test-run")
        return data
    want = sql_reference(ddl, question)
    words = re.findall(r"'([^']*)'", q + (want or ""))
    for seed in range(4):
        try:
            db = _database(ddl, words, seed)
            _edge_rows(db, ddl, q + " " + (want or ""))
        except (sqlite3.Error, IndexError, ValueError) as e:
            f.review("not_verified", f"No test database could be made from this schema: {e}")
            return data
        try:
            got = run_select(db, q)
            if want:
                right = run_select(db, want)
                same = got == right if "ORDER BY" in want else sorted(got, key=repr) == sorted(right, key=repr)
                if not same:
                    f.block("wrong_result", f"The query runs but gives the wrong rows. A correct one: {want}")
                    return data
            elif seed == 0:
                data["preview"] = [list(r) for r in got[:5]]
        except (sqlite3.Error, sqlite3.Warning) as e:
            f.block("invalid_sql", f"The query does not run: {e}")
            return data
        finally:
            db.close()
    if not want:
        f.review("not_verified", "The query runs, but the question is not one of the trained types, so its meaning was not checked")
        lost = [x for x in re.findall(r"\b\d[\d-]*\b", question) if x not in q]
        if lost:
            f.block("left_out", f"The query ignores {lost[0]} from the question")
    return data


# ---------------------------------------------------------------- entry point
NICHE = {"dental_clinic_soap": dental, "ecom_sku_logs": ecommerce, "industrial_cnc_plc": industrial, "freight_customs_bol": freight,
         "insurance_claims_diff": insurance, "vet_clinic_soap": vet, "sql_schema_copilots": sql}


def check(p: Persona, m: Mode, prompt: str, output: str, finish: str = "stop", removed: list[str] | None = None) -> dict:
    f, data = Flags(), None
    for r in removed or []:
        f.review("cleaned_input", f"Removed from the input: {r}")
    before, tags = split_tags(output.strip())
    names = [t for t, _ in tags]
    if not output.strip():
        f.block("empty", "The model gave no answer")
    elif looping(re.sub(r"<GRID>.*", "", output, flags=re.S)):
        f.block("loop", "The model repeated itself")
    elif finish == "length":
        f.block("cut_off", "The answer was cut off before it was finished")
    if not f or all(x["level"] != "blocked" for x in f):
        need = list(m.answer)
        if m.key == "student":
            need = ["<NO_ERROR>", "<ANSWER>"] if "<NO_ERROR>" in names else ["<OOPS_ERROR>", "<FIX>", "<ANSWER>"]
        shape = [t for i, t in enumerate(names) if t != "<STEP>" or i == 0 or names[i - 1] != "<STEP>"]
        if before.strip() or shape != need or any(not c for _, c in tags) or CONTROL.search(TAG.sub("", output)):
            f.block("wrong_format", f"The answer must have exactly these parts: {' '.join(need)}")
        else:
            out = dict(tags)
            try:
                data = tutor(f, m, prompt, out, output.strip()) if p.key == "edu_stem_tutor" else \
                    puzzles(f, m, prompt, out, p) if p.key == "sunny_owl_puzzles" else NICHE[p.key](f, m, prompt, out)
            except json.JSONDecodeError as e:
                f.block("bad_json", f"The answer is not valid JSON: {e.msg} at character {e.pos}")
            except (ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError) as e:
                f.block("bad_answer", f"The answer could not be read: {type(e).__name__}: {e}")
    if m.trained:
        text = TAG.sub("\n", body(prompt))
        if not re.fullmatch(m.trained, text) and not any(x["code"] in ("not_verified", "unread_input") for x in f):
            f.review("unusual_input", "The input is not in a layout the model was trained on")
    unique = [x for i, x in enumerate(f) if x not in f[:i]]
    levels = {x["level"] for x in unique}
    return {"status": "blocked" if "blocked" in levels else "review" if "review" in levels else "pass", "flags": unique, "data": data}
