"""Synthetic examples for the insurance, veterinary and SQL niches. All names, numbers and claims are invented."""
from __future__ import annotations

import json
import random
import re
import sqlite3


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------- insurance
WORK = {"drywall": "SF", "interior paint": "SF", "laminate flooring": "SF", "carpet": "SF", "baseboard": "LF", "crown molding": "LF", "roof shingles": "SQ",
        "gutter": "LF", "insulation": "SF", "interior door": "EA", "window": "EA", "water extraction": "SF", "debris haul": "EA", "vinyl siding": "SF"}
CAUSES = {"water": ["pipe burst", "water from a burst pipe", "supply line leak"], "hail": ["hail", "hail storm"], "wind": ["wind", "high winds"],
          "fire": ["kitchen fire", "electrical fire"], "theft": ["break-in", "stolen items"]}


def _price(r):
    c = r.randint(85, 48000) if r.random() < .3 else r.randint(85, 1500)
    return f"{c // 100}.{c % 100:02d}"


def estimate_diff(r: random.Random):
    """Compare two repair estimates line by line. Money differences are left to code."""
    pool = r.sample(sorted(WORK), r.randint(4, 7))
    base = {i: (r.randint(1, 900), _price(r)) for i in pool[:-1]}
    other, changed, removed, added = {}, [], [], []
    for i, (q, p) in base.items():
        what = r.choices(["same", "qty", "unit_price", "removed"], [5, 2, 2, 1])[0]
        if what == "removed":
            removed.append(i)
            continue
        q2, p2 = q, p
        if what == "qty":
            while q2 == q:
                q2 = max(1, q + r.randint(-60, 90))
            changed.append({"item": i, "field": "qty", "a": q, "b": q2})
        elif what == "unit_price":
            while p2 == p:
                p2 = _price(r)
            changed.append({"item": i, "field": "unit_price", "a": p, "b": p2})
        other[i] = (q2, p2)
    if r.random() < .5:
        i = pool[-1]
        other[i] = (r.randint(1, 900), _price(r))
        added.append({"item": i, "qty": other[i][0], "unit_price": other[i][1]})
    style = r.choice(["{i} {q} {u} @ {p}", "{i}: {q}{u} x ${p}", "{q} {u} {i} at {p}"])
    show = lambda d: "\n".join(style.format(i=i, q=q, u=WORK[i], p=p) for i, (q, p) in d.items())
    # Order in B is shuffled, so lines must be matched by name and not by position.
    b = dict(r.sample(list(other.items()), len(other)))
    same = len(base) - len(removed) - len(changed)
    return (f"<ESTIMATE_A>{show(base)}<ESTIMATE_B>{show(b)}",
            "<JSON>" + dumps({"unchanged": same, "changed": changed, "removed": removed, "added": added}))


def claim_note(r: random.Random):
    """Adjuster note to fields. Anything missing from the note must be null."""
    no, pol = f"CL-{r.randint(100000, 999999)}", f"HO{r.randint(1000000, 9999999)}"
    y, m, d = r.randint(2024, 2027), r.randint(1, 12), r.randint(1, 28)
    cause = r.choice(list(CAUSES))
    ded = r.choice([500, 1000, 1500, 2500, 5000])
    rooms = r.sample(["kitchen", "bathroom", "bedroom", "garage", "roof", "basement", "living room"], r.randint(1, 3))
    has_ded, has_pol, contacted = r.random() < .7, r.random() < .7, r.random() < .5
    f = [r.choice([f"Claim {no}", f"clm# {no}"]), pol and has_pol and r.choice([f"policy {pol}", f"pol {pol}"]),
         r.choice([f"DOL {m}/{d}/{y}", f"loss date {y}-{m:02d}-{d:02d}"]), r.choice(CAUSES[cause]), "affected: " + ", ".join(rooms),
         has_ded and r.choice([f"ded ${ded}", f"deductible {ded}"]), r.choice(["spoke w/ insured", "insured contacted"]) if contacted else r.choice(["left VM", "no contact yet"])]
    return "<CLAIM_NOTE>" + r.choice([". ", "; ", "\n"]).join(x for x in f if x), "<JSON>" + dumps(
        {"claim_no": no, "policy_no": pol if has_pol else None, "loss_date": f"{y}-{m:02d}-{d:02d}", "cause": cause, "areas": rooms,
         "deductible": ded if has_ded else None, "insured_contacted": contacted})


# ---------------------------------------------------------------- veterinary
SPECIES = {"canine": ("K9", (99.5, 102.5), (60, 140), ["lab mix", "beagle", "poodle", "GSD"]),
           "feline": ("fel", (99.5, 102.5), (140, 220), ["DSH", "siamese", "maine coon"])}
FINDINGS = {"mod dental calculus": ("Moderate dental calculus.", "Dental disease."), "AU erythema w/ debris": ("Redness and debris in both ears.", "Ear inflammation."),
            "gr II/VI murmur": ("Grade 2 of 6 heart murmur.", "Heart murmur."), "LHL lameness gr 2/5": ("Grade 2 of 5 lameness, left hind limb.", "Left hind limb lameness."),
            "flea dirt": ("Flea dirt seen.", "Flea infestation.")}
VISIT = {"annual": "Annual exam.", "v/d x2d": "Vomiting and diarrhea for 2 days.", "scratching ears": "Scratching at ears.", "limping x3d": "Limping for 3 days.", "recheck": "Recheck visit."}
PLAN = {"rabies vx": "Rabies vaccine given.", "HW test neg": "Heartworm test negative.", "CBC/chem sent": "CBC and chemistry panel submitted.", "rads LHL": "Radiographs of left hind limb.",
        "ear cytology": "Ear cytology performed.", "recheck 2wk": "Recheck in 2 weeks."}


def vet_visit(r: random.Random):
    sp = r.choice(list(SPECIES))
    abbr, temp, hr, breeds = SPECIES[sp]
    age, sex = r.randint(1, 16), r.choice([("MN", "neutered male"), ("FS", "spayed female"), ("M", "intact male"), ("F", "intact female")])
    kg, t, h, rr = r.randint(25, 420) / 10, round(r.uniform(98.5, 104.5), 1), r.randint(hr[0] - 10, hr[1] + 40), r.randint(16, 60)
    has_t, has_h, has_r, bcs = r.random() < .85, r.random() < .85, r.random() < .7, r.randint(3, 8) if r.random() < .7 else None
    if sp == "feline":
        kg = round(2.5 + (kg - 2.5) * .16, 1)  # 2.5 to 8.8 kg
    cc, breed = r.choice(list(VISIT)), r.choice(breeds)
    found, plan = r.sample(list(FINDINGS), r.choice([0, 1, 1, 2])), r.sample(list(PLAN), r.randint(1, 3))
    parts = [f"{age}yo {sex[0]} {r.choice([abbr, sp])} {breed}", f"{kg}kg", cc, "BAR", has_t and f"T {t}", has_h and f"HR {h}", has_r and f"RR {rr}", bcs and f"BCS {bcs}/9",
             *found, *([] if found else ["PE WNL"]), *plan]
    obj = ["Bright, alert and responsive.", f"Temperature {t} F." if has_t else "Temperature not documented.", f"Heart rate {h}." if has_h else "Heart rate not documented.",
           f"Respiratory rate {rr}." if has_r else "Respiratory rate not documented.", f"Weight {kg} kg.", f"Body condition {bcs}/9." if bcs else "Body condition not documented."]
    obj += [FINDINGS[f][0] for f in found] or ["Physical exam within normal limits."]
    assess = [FINDINGS[f][1] for f in found]
    if has_t and t > temp[1]:
        assess.append("Temperature above the usual range.")
    return (f"<VET_CHART>{r.choice([', ', ' / ']).join(p for p in parts if p)}",
            f"<S>{age}-year-old {sex[1]} {sp}, {breed}. {VISIT[cc]}<O>{' '.join(obj)}<A>{' '.join(assess) or 'No abnormalities documented.'}<P>{' '.join(PLAN[p] for p in plan)}")


# ---------------------------------------------------------------- SQL
DOMAINS = [("customers", "orders", "customer_id", ["city", "segment"], ["total", "discount"], ["paid", "pending", "refunded"]),
           ("vehicles", "trips", "vehicle_id", ["depot", "type"], ["miles", "fuel_cost"], ["done", "delayed", "canceled"]),
           ("suppliers", "shipments", "supplier_id", ["country", "tier"], ["weight", "cost"], ["received", "in_transit", "lost"]),
           ("employees", "tickets", "employee_id", ["team", "office"], ["hours", "cost"], ["open", "closed", "blocked"]),
           ("products", "reviews", "product_id", ["category", "brand"], ["rating", "votes"], ["approved", "flagged", "hidden"]),
           ("clinics", "visits", "clinic_id", ["region", "network"], ["fee", "minutes"], ["completed", "no_show", "rescheduled"])]


def _schema(r):
    parent, child, fk, cats, nums, states = r.choice(DOMAINS)
    cat, num = r.choice(cats), r.choice(nums)
    state, date = r.choice(["status", "state"]), r.choice(["created_on", "date", "logged_on"])
    pc, cc = [f"{cat} TEXT", "name TEXT"] + ([f"{c} TEXT" for c in cats if c != cat] if r.random() < .5 else []), [f"{fk} INTEGER", f"{state} TEXT", f"{num} INTEGER", f"{date} DATE"]
    r.shuffle(pc), r.shuffle(cc)
    ddl = f"CREATE TABLE {parent} (id INTEGER PRIMARY KEY, {', '.join(pc)}); CREATE TABLE {child} (id INTEGER PRIMARY KEY, {', '.join(cc)});"
    return ddl, parent, child, fk, cat, num, state, date, r.choice(states)


def _sql(r, make):
    s = _schema(r)
    q, sql = make(r, *s[1:])
    return f"<SCHEMA>{s[0]}<QUESTION>{q}", f"<SQL>{sql}"


def _filter(r, p, c, fk, cat, num, st, dt, v):
    y, m = r.randint(2023, 2026), r.randint(1, 12)
    n = r.randint(5, 95)
    return r.choice([
        (f"How many {c} have {st} {v}?", f"SELECT COUNT(*) FROM {c} WHERE {st} = '{v}';"),
        (f"List the ids of {c} with {num} over {n}.", f"SELECT id FROM {c} WHERE {num} > {n};"),
        (f"How many {c} since {y}-{m:02d}-01?", f"SELECT COUNT(*) FROM {c} WHERE {dt} >= '{y}-{m:02d}-01';"),
        (f"What is the average {num} of {c} with {st} {v}?", f"SELECT AVG({num}) FROM {c} WHERE {st} = '{v}';")])


def _group(r, p, c, fk, cat, num, st, dt, v):
    fn, word = r.choice([("SUM", "total"), ("AVG", "average"), ("MAX", "highest")])
    return r.choice([
        (f"Show the {word} {num} per {st}.", f"SELECT {st}, {fn}({num}) FROM {c} GROUP BY {st};"),
        (f"Show the {word} {num} per {cat} of {p}.", f"SELECT p.{cat}, {fn}(c.{num}) FROM {p} p JOIN {c} c ON c.{fk} = p.id GROUP BY p.{cat};")])


def _join(r, p, c, fk, cat, num, st, dt, v):
    n = r.randint(3, 10)
    return r.choice([
        (f"Top {n} {p} by total {num}, highest first.", f"SELECT p.name, SUM(c.{num}) AS total FROM {p} p JOIN {c} c ON c.{fk} = p.id GROUP BY p.id ORDER BY total DESC, p.name LIMIT {n};"),
        (f"Which {p} have no {c}?", f"SELECT p.name FROM {p} p LEFT JOIN {c} c ON c.{fk} = p.id WHERE c.id IS NULL;"),
        (f"Which {p} have more than {n} {c}?", f"SELECT p.name FROM {p} p JOIN {c} c ON c.{fk} = p.id GROUP BY p.id HAVING COUNT(*) > {n};")])


def sql_filter(r):
    return _sql(r, _filter)


def sql_group(r):
    return _sql(r, _group)


def sql_join(r):
    return _sql(r, _join)


def _database(ddl: str, literals: list[str], seed: int) -> sqlite3.Connection:
    """A small in-memory database that fits the schema, filled with values that make the question meaningful."""
    r, db = random.Random(seed), sqlite3.connect(":memory:")
    db.executescript(ddl)
    words = [x for x in literals if not re.match(r"\d{4}-", x)] + ["alpha", "beta", "gamma"]
    for t, (name, cols) in enumerate(re.findall(r"CREATE TABLE (\w+) \((.*?)\);", ddl)):
        kinds = [c.split()[:2] for c in cols.split(", ")]
        for i in range(1, 13 if t == 0 else 61):
            row = [i if c == "id" else r.randint(1, 10) if c.endswith("_id") else f"{c}{i}" if c == "name" else r.randint(0, 100) if k == "INTEGER"
                   else f"{r.randint(2022, 2027)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}" if k == "DATE" else r.choice(words) for c, k in kinds]
            db.execute(f"INSERT INTO {name} VALUES ({','.join('?' * len(row))})", row)
    return db


def run_select(db: sqlite3.Connection, sql: str) -> list[tuple]:
    """Runs one read-only query. Writing, attaching files and long-running queries are refused."""
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
    ticks = iter(range(200))
    db.set_progress_handler(lambda: next(ticks, None) is None, 10_000)
    try:
        return db.execute(sql).fetchall()
    finally:
        db.set_authorizer(None)
        db.set_progress_handler(None, 0)


def check_sql(prompt: str, output: str, expected: str) -> dict:
    """Correct means the same result as the reference query on three random databases."""
    got, want = (re.fullmatch(r"<SQL>([^<]*(?:<(?![A-Z_]+>)[^<]*)*)", x.strip()) for x in (output, expected))
    bad = {"valid": False, "correct": False, "field_acc": 0.0}
    if not got or not re.match(r"\s*(SELECT|WITH)\b", got[1], re.I):
        return bad
    got, want, ddl = got[1], want[1], re.search(r"<SCHEMA>(.*?)<QUESTION>", prompt, re.S)[1]
    same = True
    for seed in range(3):
        db = _database(ddl, re.findall(r"'([^']*)'", want), seed)
        try:
            a, b = run_select(db, got), run_select(db, want)
        except (sqlite3.Error, sqlite3.Warning):
            return bad
        finally:
            db.close()
        if "ORDER BY" not in want:
            a, b = sorted(a, key=repr), sorted(b, key=repr)
        same = same and a == b
    return {"valid": True, "correct": same, "field_acc": float(same)}


TASKS = {"insurance_claims_diff": {"estimate_diff": estimate_diff, "claim_note": claim_note},
         "vet_clinic_soap": {"vet_visit": vet_visit},
         "sql_schema_copilots": {"sql_filter": sql_filter, "sql_group": sql_group, "sql_join": sql_join}}
