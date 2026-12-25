"""The nine demo personas: what a user fills in, the exact prompt each model was trained on, and its temperature.

A prompt is only ever built by build_prompt(). It adds the trained tags in the trained order and removes any control tag found
inside user text, so a pasted "<JSON>" cannot pose as part of the model's answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GRID_SIZE = {"K": 9, "1": 9, "2": 12, "3": 12, "4": 16, "5": 16}


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    options: tuple[str, ...] = ()       # a fixed list; empty means free text
    rows: int = 1                       # height of the text box
    optional: bool = False


@dataclass(frozen=True)
class Mode:
    key: str
    label: str
    template: str                       # "<TAG>{field}..."
    fields: tuple[Field, ...]
    example: dict
    trained: str = ""                   # what a user's text must look like to be in the trained format (a full-match pattern)
    answer: tuple[str, ...] = ("<JSON>",)  # tags the answer must have, in order


@dataclass(frozen=True)
class Persona:
    key: str
    title: str
    customer: str
    blurb: str
    modes: tuple[Mode, ...]
    temperature: float = 0.0
    note: str = ""
    tokens: tuple[str, ...] = field(default=())

    def mode(self, key: str | None) -> Mode:
        for m in self.modes:
            if key in (None, "", m.key):
                return m
        raise ValueError(f"{self.title} has no mode called {key}. Use one of: {', '.join(m.key for m in self.modes)}")


def _count(low: int, high: int) -> Field:
    return Field("count", "Questions", tuple(str(i) for i in range(low, high + 1)))


_DOC = "{} was trained on invented examples in a few fixed layouts. Other layouts are marked for review."
_PERSONAS = (
    Persona("sunny_owl_puzzles", "Sunny Owl Puzzles", "Teachers and activity-book makers", "Makes K-5 puzzle sets with answer keys.", (
        Mode("math", "Math", "<GRADE>{grade}<PROBLEM>math, {count} questions", (Field("grade", "Grade", tuple("K12345")), _count(3, 6)),
             {"grade": "3", "count": "4"}, answer=("<ANSWER>",)),
        Mode("grammar", "Grammar", "<GRADE>{grade}<PROBLEM>grammar, find the {find}, {count} questions",
             (Field("grade", "Grade", tuple("2345")), Field("find", "Find the", ("noun", "verb", "adjective", "adverb")), _count(3, 5)),
             {"grade": "3", "find": "verb", "count": "4"}, answer=("<ANSWER>",)),
        Mode("capitals", "State capitals", "<GRADE>{grade}<PROBLEM>state capitals, {count} questions", (Field("grade", "Grade", tuple("45")), _count(4, 8)),
             {"grade": "4", "count": "5"}, answer=("<ANSWER>",)),
        Mode("color", "Color by code", "<GRADE>{grade}<PROBLEM>color by code, {shape}, {size}x{size}",
             (Field("grade", "Grade", tuple("K12345")), Field("shape", "Picture", ("heart", "diamond", "circle", "square", "tree", "house", "cross", "smiley"))),
             {"grade": "2", "shape": "heart"}, answer=("<COLOR_KEY>", "<GRID>")),
    ), note="Each run gives a new set. If one is blocked, run it again."),
    Persona("edu_stem_tutor", "STEM Tutor", "Tutoring companies and course builders", "Solves a problem step by step, or finds the mistake in a student's work.", (
        Mode("solve", "Solve a problem", "<PROBLEM>{problem}", (Field("problem", "Problem", rows=2),), {"problem": "Solve for x: 7x + 12 = 61"},
             trained=r"Solve for x: \d+x [+-] \d+ = -?\d+|Add: \d+/\d+ \+ \d+/\d+|Differentiate: f\(x\) = \d+x\^\d+ \+ \d+x \+ \d+|"
                     r"Solve by factoring: x\^2 - \d+x \+ \d+ = 0|A \d+ kg cart accelerates at \d+ m/s\^2\. Find the net force\.|"
                     r"A current of \d+ A flows through a \d+ ohm resistor\. Find the voltage\.|A train moves at \d+ m/s for \d+ s\. Find the distance\.|"
                     r"A device draws \d+ A at \d+ V\. Find the power\.", answer=("<STEP>", "<ANSWER>")),
        Mode("student", "Check student work", "<PROBLEM>{problem}<STUDENT_WORK>{work}", (Field("problem", "Equation"), Field("work", "Student's steps", rows=2)),
             {"problem": "4x + 9 = 41", "work": "1) 4x = 50 2) x = 25/2"},
             trained=r"\d+x \+ \d+ = \d+\n1\) \d+x = \d+ 2\) x = -?\d+(/\d+)?", answer=("<ANSWER>",)),
    ), note=_DOC.format("This model")),
    Persona("dental_clinic_soap", "Dental SOAP", "Dental offices", "Turns recall-visit shorthand into a SOAP note.", (
        Mode("chart", "Recall visit", "<CHART>{chart}", (Field("chart", "Chart shorthand", rows=3),),
             {"chart": "8yo F, recall, c/o sens to cold, BWX taken, caries #A MO, OH fair, prophy, fl varnish, tx plan resto #A"},
             answer=("<S>", "<O>", "<A>", "<P>", "<ICD_CODE>")),
    ), note="Demo only, with made-up patients. A dentist must review every note and code."),
    Persona("ecom_sku_logs", "E-Commerce SKU Logs", "Online sellers and warehouses", "Turns invoices, stock logs and listings into JSON.", (
        Mode("invoice", "Invoice", "<INVOICE>{invoice}", (Field("invoice", "Invoice text", rows=6),),
             {"invoice": "Mesa Wholesale INVOICE #12766\n2024-05-13\nphone case (PC720-RED) - 58pcs - $4.53/unit\n2 x desk lamp [DL655-WHT] @ $52.53\nTOTAL $367.80"}),
        Mode("inventory", "Stock log line", "<INVENTORY_LOG>{log}", (Field("log", "Log line"),), {"log": "08:19 rtn 155 UCC213-BLK bin A12 chk later"}),
        Mode("listing", "Listing line", "<SKU>{listing}", (Field("listing", "Listing"),), {"listing": "CTS271-GRN; sz M; $60.07; green cotton t-shirt"}),
    ), note=_DOC.format("This model")),
    Persona("industrial_cnc_plc", "Industrial CNC/PLC", "Machine shops and plants", "Explains PLC faults and checks short G-code programs.", (
        Mode("fault", "PLC fault", "<PLC_FAULT>{fault}", (Field("fault", "Fault line"),), {"fault": "09:24:35 LINE9 STN4 FAULT E204 CNT=5"},
             trained=r"\d\d:\d\d:\d\d LINE\d+ STN\d+ FAULT E\d{3} CNT=\d+|\[\d\d:\d\d:\d\d\] alarm=E\d{3} line=\d+ station=\d+ repeats=\d+",
             answer=("<DIAGNOSIS>", "<FIX>", "<SAFETY>")),
        Mode("gcode", "G-code check", "<GCODE>{gcode}", (Field("gcode", "Program", rows=8),),
             {"gcode": "G21 G90 G17\nT9 M06\nS3700 M03\nG00 X125 Y19\nG43 H9 Z5\nG01 Z-8\nG00 Z5\nM05\nM30"}, answer=("<DIAGNOSIS>", "<FIX>", "<SAFETY>")),
    ), note="The fault codes are invented. A real plant needs its own code table. Never run a program on this check alone."),
    Persona("freight_customs_bol", "Freight Customs BOL", "Freight forwarders and customs brokers", "Turns bills of lading and manifest lines into JSON.", (
        Mode("bol", "Bill of lading", "<BOL>{bol}", (Field("bol", "Bill of lading", rows=7),),
             {"bol": "BOL no BL178233\nShipper: Santa Rita Foods\nCNEE: Fjord Distribution\nPOL Shanghai POD Hamburg\ncntr PCAU0831676\n120 CTN wooden shelving units\nGW 21755 kg"}),
        Mode("manifest", "Manifest line", "<MANIFEST>{manifest}", (Field("manifest", "Manifest line"),), {"manifest": "SAWU8737113|314|cotton t-shirts, knitted|3902"}),
    ), note="HS codes are suggestions. A licensed broker must confirm them."),
    Persona("insurance_claims_diff", "Insurance Claims Diff", "Adjusters and restoration contractors", "Compares two repair estimates, or turns an adjuster's note into JSON.", (
        Mode("diff", "Compare estimates", "<ESTIMATE_A>{a}<ESTIMATE_B>{b}", (Field("a", "Estimate A", rows=5), Field("b", "Estimate B", rows=5, optional=True)),
             {"a": "insulation: 537SF x $11.65\ncrown molding: 711LF x $4.75\nroof shingles: 239SQ x $24.18", "b": "crown molding: 711LF x $4.75\nroof shingles: 239SQ x $13.75"}),
        Mode("note", "Adjuster note", "<CLAIM_NOTE>{note}", (Field("note", "Note", rows=4),),
             {"note": "clm# CL-768664\nDOL 2/22/2024\nelectrical fire\naffected: living room\nded $1500\nspoke w/ insured"}),
    ), note="Use made-up claims in demos."),
    Persona("vet_clinic_soap", "Vet Clinic SOAP", "Veterinary clinics", "Turns visit shorthand into a SOAP note.", (
        Mode("chart", "Visit", "<VET_CHART>{chart}", (Field("chart", "Chart shorthand", rows=3),),
             {"chart": "4yo FS K9 beagle, 12.4kg, scratching ears, BAR, T 103.1, HR 110, RR 24, BCS 6/9, AU erythema w/ debris, ear cytology, recheck 2wk"},
             answer=("<S>", "<O>", "<A>", "<P>")),
    ), note="Demo only. A veterinarian must review every note."),
    Persona("sql_schema_copilots", "SQL Schema Copilot", "Teams with a small database", "Writes one read-only query from a schema and a question.", (
        Mode("query", "Question to SQL", "<SCHEMA>{schema}<QUESTION>{question}", (Field("schema", "Schema (CREATE TABLE lines)", rows=5), Field("question", "Question")),
             {"schema": "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT); CREATE TABLE orders (id INTEGER PRIMARY KEY, discount INTEGER, status TEXT, "
                        "created_on DATE, customer_id INTEGER);", "question": "Top 5 customers by total discount, highest first."}, answer=("<SQL>",)),
    ), note="Queries run only on a small made-up database, never on yours."),
)


def _load() -> dict[str, Persona]:
    """Temperatures and tags come from the training configs, so the demo cannot drift away from the models."""
    from dataclasses import replace
    out = {}
    for p in _PERSONAS:
        cfg = yaml.safe_load((ROOT / "configs" / f"{p.key}.yaml").read_text(encoding="utf-8"))
        out[p.key] = replace(p, temperature=float(cfg["data"]["eval_temperature"]), tokens=tuple(cfg["special_tokens"]))
    return out


PERSONAS = _load()
CONTROL = re.compile("|".join(re.escape(t) for t in sorted({t for p in PERSONAS.values() for t in p.tokens}, key=len, reverse=True)))


def persona(key: str) -> Persona:
    if key not in PERSONAS:
        raise ValueError(f"unknown persona: {key}")
    return PERSONAS[key]


def clean(text: str) -> tuple[str, list[str]]:
    """User text without control tags, control characters or odd line endings, and a list of what was removed."""
    removed = []
    text = str(text).replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "").replace("\u00a0", " ")
    while CONTROL.search(text):                                   # again, so that <JS<JSON>ON> cannot rebuild a tag
        removed += CONTROL.findall(text)
        text = CONTROL.sub("", text)
    bare = "".join(c for c in text if c == "\n" or c == "\t" or c.isprintable())
    if bare != text:
        removed.append("hidden characters")
    return bare.strip(), sorted(set(removed))


def parse_prompt(p: Persona, text: str) -> tuple[Mode, dict] | None:
    """The mode and fields of a full trained prompt, or None if the text is not one."""
    for m in p.modes:
        pattern = re.escape(m.template).replace(r"\{", "{").replace(r"\}", "}")
        for f in m.fields:
            group = "|".join(map(re.escape, f.options)) if f.options else r".*?"
            pattern = pattern.replace("{" + f.name + "}", f"(?P<{f.name}>{group})", 1)
        pattern = pattern.replace("{size}", r"\d+")
        if (hit := re.fullmatch(pattern, text.strip(), re.S)) and not any(CONTROL.search(v) for v in hit.groupdict().values()):
            d = hit.groupdict()
            try:
                if build_prompt(p, m, d)[0] == text.strip():
                    return m, d
            except ValueError:
                pass
    return None


def build_prompt(p: Persona, m: Mode, values: dict) -> tuple[str, list[str]]:
    """The exact prompt for the model, and a list of anything removed from the user's text."""
    out, removed = {}, []
    for f in m.fields:
        v, gone = clean(values.get(f.name, "") if values.get(f.name) is not None else "")
        removed += gone
        if p.key != "ecom_sku_logs":                              # one of the trained invoice layouts has double spaces; no other input does
            v = re.sub(r"[ \t]*\n[ \t]*", "\n", re.sub(r"[ \t]{2,}", " ", v))
        if not v and not f.optional:
            raise ValueError(f"{f.label} is empty")
        if f.options and v not in f.options:
            match = next((o for o in f.options if o.lower() == v.lower()), None)
            if match is None:
                raise ValueError(f"{f.label} must be one of: {', '.join(f.options)}")
            v = match
        out[f.name] = v
    if "{size}" in m.template:
        out["size"] = GRID_SIZE[out["grade"]]
    return m.template.format_map(out), sorted(set(removed))


def describe() -> list[dict]:
    """Everything the page needs."""
    return [{"key": p.key, "title": p.title, "customer": p.customer, "blurb": p.blurb, "temperature": p.temperature, "note": p.note,
             "modes": [{"key": m.key, "label": m.label, "template": m.template, "example": m.example,
                        "fields": [{"name": f.name, "label": f.label, "options": list(f.options), "rows": f.rows} for f in m.fields]} for m in p.modes]}
            for p in PERSONAS.values()]
