"""Score model output. Puzzle checks recompute every answer, so they need no reference.

check(niche, prompt, output, expected) -> {"valid": bool, "correct": bool, "field_acc": float}
"""
from __future__ import annotations

import json
import re

from data.generators import CAPITALS, COLORS, WORDS, shape_region
from data.generators_b2b import check_sql


def solve(q: str):
    m = re.fullmatch(r"(\d+) ([-+x/]) (\d+)", q)
    if not m:
        return None
    a, op, b = int(m[1]), m[2], int(m[3])
    if op == "/":
        return a // b if b and a % b == 0 else None
    return {"+": a + b, "-": a - b, "x": a * b}[op]


def sections(text: str) -> dict[str, str]:
    parts = re.split(r"(<[A-Z_]+>)", text)
    out: dict[str, str] = {}
    for tag, body in zip(parts[1::2], parts[2::2]):
        out[tag] = out[tag] + "\n" + body.strip() if tag in out else body.strip()
    return out


def _result(valid: bool, correct: bool, acc: float) -> dict:
    return {"valid": bool(valid), "correct": bool(correct), "field_acc": float(acc)}


def check_puzzle(prompt: str, output: str) -> dict:
    """Safe to use as the gate in front of a classroom app: reject anything not 'correct'."""
    s = sections(output)
    try:
        if "color by code" in prompt:
            shape, size = re.search(r"code, (\w+), (\d+)x", prompt).groups()
            size, key, rows = int(size), json.loads(s["<COLOR_KEY>"]), json.loads(s["<GRID>"])
            cells = "".join(rows)
            valid = len(rows) == size and all(len(x) == size for x in rows) and set(cells) <= set(key)
            tests = [solve(v["q"]) == v["a"] for v in key.values()]
            tests += [len({v["a"] for v in key.values()}) == len(key),
                      len({v["color"] for v in key.values()}) == len(key),
                      all(v["color"] in COLORS for v in key.values()), set(cells) == set(key)]
            if valid:
                want = "".join(str(c) for row in shape_region(shape, size) for c in row)
                tests.append(sum(a == b for a, b in zip(cells, want)) / len(want) >= .98)
        else:
            items = json.loads(s["<ANSWER>"])
            n = int(re.search(r"(\d+) questions", prompt)[1])
            valid = len(items) == n
            if "math" in prompt:
                tests = [solve(i["q"]) == i["a"] for i in items]
            elif "capitals" in prompt:
                tests = [CAPITALS.get(i["q"]) == i["a"] for i in items]
            else:
                pos = re.search(r"find the (\w+)", prompt)[1]
                tests = [i["a"] in WORDS[pos] and i["a"] in re.findall(r"\w+", i["q"]) for i in items]
            tests.append(len({i["q"] for i in items}) == len(items))
        return _result(valid, valid and all(tests), sum(tests) / len(tests))
    except (KeyError, TypeError, ValueError, AttributeError):
        return _result(False, False, 0.0)


def _flat(obj, prefix="") -> dict:
    if isinstance(obj, dict):
        return {k2: v2 for k, v in obj.items() for k2, v2 in _flat(v, f"{prefix}.{k}").items()}
    if isinstance(obj, list):
        return {k2: v2 for i, v in enumerate(obj) for k2, v2 in _flat(v, f"{prefix}[{i}]").items()}
    return {prefix: obj}


def _compare(got: dict, want: dict) -> dict:
    acc = sum(k in got and got[k] == v for k, v in want.items()) / len(want)
    return _result(set(got) == set(want), got == want, acc)


def check(niche: str, prompt: str, output: str, expected: str | None) -> dict:
    if niche == "sunny_owl_puzzles":
        return check_puzzle(prompt, output)
    if expected is None:
        raise ValueError("this niche needs an expected answer")
    if niche == "sql_schema_copilots":
        return check_sql(prompt, output, expected)
    want = sections(expected)
    got = sections(output)
    if "<JSON>" in want:
        try:
            return _compare(_flat(json.loads(got["<JSON>"])), _flat(json.loads(want["<JSON>"])))
        except (KeyError, ValueError):
            return _result(False, False, 0.0)
    return _compare(got, want)
