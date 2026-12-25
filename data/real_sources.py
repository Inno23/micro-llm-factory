"""Public Hugging Face data for `--source real` and `--source mixed`.

Files are read directly from Parquet or CSV at a pinned revision, so runs are repeatable and
unneeded columns (such as product images) are never downloaded.

| Niche              | Dataset                            | License    | Used as |
|--------------------|------------------------------------|------------|---------|
| edu_stem_tutor     | HuggingFaceFW/fineweb-edu (10BT)   | ODC-By 1.0 | plain text |
| industrial_cnc_plc | the same, filtered by keyword      | ODC-By 1.0 | plain text |
| ecom_sku_logs      | Shopify/product-catalogue          | Apache-2.0 | listing to brand and category |
| freight_customs_bol| fklc/cbp-rulings-past-2012         | MIT        | goods description to HS code |

The customs codes come from real U.S. CBP rulings, but an AI model extracted them from the ruling
text, so some labels will be wrong. FineWeb-Edu is also subject to Common Crawl's terms of use.
"""
from __future__ import annotations

import csv
import io
import re
from typing import Iterator

from data.generators import dumps

FINEWEB = ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9")
SHOPIFY = ("Shopify/product-catalogue", "002ca15536bb015ebc47b99cc2d716d7040bb09e")
RULINGS = ("fklc/cbp-rulings-past-2012", "276991818f41efcbf372a30cf45a1bc850c1e856")

INDUSTRIAL = re.compile(
    r"\b(CNC|G-code|PLC|programmable logic|lathe|milling machine|machining|servo ?motor|spindle|toolpath|conveyor|"
    r"hydraulic|pneumatic|variable frequency drive|ladder logic|SCADA|limit switch|proximity sensor|"
    r"preventive maintenance|machine tool)\b", re.I)


def _parquet(repo: tuple[str, str], pattern: str, columns: list[str], batch: int = 1000) -> Iterator[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{repo[0]}@{repo[1]}/{pattern}"))
    if not files:
        raise SystemExit(f"No files found in {repo[0]}")
    for path in files:
        with fs.open(path) as f:
            for b in pq.ParquetFile(f).iter_batches(batch_size=batch, columns=columns):
                yield from b.to_pylist()


def _clean(text: str | None) -> str:
    return re.sub(r"[ \t]+", " ", re.sub(r"<[^>]{1,200}>", " ", text or "")).strip()


def _mostly_ascii(s: str) -> bool:
    return bool(s) and sum(c.isascii() for c in s) / len(s) > .97


def fineweb_edu(limit: int) -> Iterator[dict]:
    for r in _parquet(FINEWEB, "sample/10BT/000_00000.parquet", ["text"]):
        yield {"task": "web_text", "prompt": "", "completion": r["text"]}


def industrial_text(limit: int) -> Iterator[dict]:
    # Scans one 2 GB shard and keeps roughly 1 page in 800, so this is the slowest source.
    for i, r in enumerate(_parquet(FINEWEB, "sample/10BT/000_00000.parquet", ["text"])):
        if i and i % 100_000 == 0:
            print(f"  scanned {i:,} of 726,000 pages")
        if len({m.lower() for m in INDUSTRIAL.findall(r["text"])}) >= 2:
            yield {"task": "technical_text", "prompt": "", "completion": r["text"]}


def shopify(limit: int) -> Iterator[dict]:
    cols = ["product_title", "product_description", "ground_truth_brand", "ground_truth_category"]
    for r in _parquet(SHOPIFY, "data/train-*.parquet", cols):
        title, desc = _clean(r["product_title"]), re.sub(r"\s+", " ", _clean(r["product_description"]))[:500]
        text = f"{title} | {desc}" if desc else title
        if not title or not r["ground_truth_category"] or not _mostly_ascii(text):
            continue
        brand = _clean(r["ground_truth_brand"])
        # Only ask for a brand that can be read from the listing; otherwise the target is null.
        yield {"task": "real_listing", "prompt": f"<SKU>{text}", "completion": "<JSON>" + dumps(
            {"brand": brand if brand and brand.lower() in text.lower() else None, "category": r["ground_truth_category"]})}


def customs_rulings(limit: int) -> Iterator[dict]:
    from huggingface_hub import HfFileSystem
    with HfFileSystem().open(f"datasets/{RULINGS[0]}@{RULINGS[1]}/products.csv") as f:
        rows = csv.DictReader(io.StringIO(f.read().decode("utf-8")))
    for r in rows:
        digits = r["hs_code_digits"].strip()
        if not re.fullmatch(r"\d{6,10}", digits) or not _mostly_ascii(r["product_description"]):
            continue
        name, desc = _clean(r["product_name"]), _clean(r["product_description"])[:700]
        # One ruling can cover several near-identical items, so a ruling never spans two splits.
        yield {"task": "real_hs_code", "group": r["ruling_number"], "prompt": f"<GOODS>{name}: {desc}",
               "completion": f"<HS_CODE>{digits[:4]}.{digits[4:6]}"}


SOURCES = {"edu_stem_tutor": fineweb_edu, "industrial_cnc_plc": industrial_text,
           "ecom_sku_logs": shopify, "freight_customs_bol": customs_rulings}


def load_real(cfg: dict) -> list[dict]:
    niche = cfg["niche_name"]
    if niche not in SOURCES:
        raise SystemExit(f"{niche} has no real public source. Use --source synthetic.")
    limit = cfg["data"]["real_examples"]
    # Declared tokens such as <STEP> must never appear inside outside text.
    declared = re.compile("|".join(map(re.escape, cfg["special_tokens"])))
    docs, seen = [], set()
    for d in SOURCES[niche](limit):
        if not d["prompt"]:
            d["completion"] = declared.sub(" ", d["completion"])
        else:
            tag, body = re.match(r"(<[A-Z_]+>)(.*)", d["prompt"], re.S).groups()
            d["prompt"] = tag + declared.sub(" ", body)
        key = hash(d["prompt"] or d["completion"])
        if key in seen:
            continue
        seen.add(key)
        docs.append(d)
        if len(docs) >= limit:
            break
    print(f"  real: {len(docs):,} unique examples")
    return docs
