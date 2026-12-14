"""Build the additional measured human screens with python -m sl.ingest_extra.

Requires openpyxl. All scores are oriented so that negative is synthetic sick/lethal.
Labels are 1 for SL, 0 for strict non-interactions, null for unresolved measurements.
Only individual cell-line results enter the benchmark.
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from io import BytesIO, StringIO
from urllib.request import Request, urlopen

import numpy as np
import openpyxl
import polars as pl

from sl.data import DATA_DIR

PMC = "https://pmc-oa-opendata.s3.amazonaws.com/"
KLINGBEIL = PMC + "PMC11609825.1/cd-23-1529_supplementary_table_s{}_suppst{}.xlsx"
FONG = ("https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-024-01971-9/"
        "MediaObjects/41588_2024_1971_MOESM4_ESM.xlsx")
FIELDEN = PMC + "PMC12018271.1/41586_2025_8815_MOESM6_ESM.xlsx"
FLISTER = "https://ars.els-cdn.com/content/image/1-s2.0-S2211124725012835-mmc{}.xlsx"
FORD = PMC + "PMC10175263.1/41598_2023_33329_MOESM1_ESM.xlsx"
HGNC = ("https://storage.googleapis.com/public-download-files/hgnc/archive/archive/monthly/"
        "tsv/hgnc_complete_set_2026-12-04.txt")


def _download(url: str, sha: str) -> bytes:
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0 (SLB data ingestion)"}), timeout=120) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError(f"Unexpected source checksum: {url}")
    return payload


def _book(url: str, sha: str):
    return openpyxl.load_workbook(BytesIO(_download(url, sha)), read_only=True, data_only=True)


def _symbols() -> dict[str, str]:
    """Approved symbols take priority. Never disambiguate a shared alias by row order."""
    raw = _download(HGNC, "e6f1e245ac6bf195bb71f5b7f0f19f0eff29aebb566efa93a75caae8d0d90526")
    symbols = {}
    aliases = defaultdict(set)
    for row in csv.DictReader(StringIO(raw.decode()), delimiter="\t"):
        if row["status"] != "Approved":
            continue
        symbol = row["symbol"]
        symbols[symbol] = symbol
        for col in ("prev_symbol", "alias_symbol"):
            for alias in row[col].split("|"):
                if alias:
                    aliases[alias].add(symbol)
    for alias, candidates in aliases.items():
        if len(candidates) == 1:
            symbols.setdefault(alias, next(iter(candidates)))
    return symbols


def fielden2025():
    """10.1038/s41586-025-08815-4, Table 4, focused SPIDR validation.

    Sensitive GEMINI is already negated. Methods explicitly clip non-interactions
    to zero. RPE1 in the first score column is the original spidr2025 screen.
    """
    sheet = _book(FIELDEN, "37fe1b0ec9ebdabc718613fc750b62b83b9bcf4b69e215a37ea5c5fa3cb1c3ce").active
    rows = sheet.values
    header = next(rows)
    for pair, *values in rows:
        a, b = pair.split(";")
        for cell, name, cutoff in (("HeLa S3", "Hela", -0.5), ("K562", "K562", -1.0)):
            score = values[header.index(f"{name}_GEMINI_score_sens") - 1]
            yield cell, a, b, score, 1 if score <= cutoff else 0 if score == 0 else None


def flister2025_paralogome():
    """10.1016/j.celrep.2025.116512, full enAsCas12a library, Tables S2 and S3.

    Use the authors' per-line S3 Lethal calls and S2 observed minus expected
    (H1299_diff, diff). Repeated construct rows carry the same pair-level score.
    Keep uncalled pairs in the lower half of absolute scores as strict neutrals.
    The smaller S5 library uses a different score scale and has priority on overlap.
    """
    scores = _book(FLISTER.format(3), "971af40eb583de7ceab8ef8e4bf579836ce22862998df360375b9fd48ae445de")
    calls = _book(FLISTER.format(4), "d5c47cfe758ab2d393ac7c0d2bb5709b65dc813d23f7399ae61c1f10e267defe")
    hits = {r[0]: r[1:3] for r in calls["Table S3"].iter_rows(min_row=3, values_only=True) if r[0]}
    measurements = [{}, {}]
    for row in scores["Table S2"].iter_rows(min_row=3, values_only=True):
        for values, offset in zip(measurements, (0, 17), strict=True):
            pair, score = row[offset], row[offset + 3]
            if values.setdefault(pair, score) != score:
                raise ValueError(f"Conflicting S2 pair scores for {pair}")
    for i, cell in enumerate(("NCIH1299", "MDAMB231")):
        if measurements[i].keys() != hits.keys():
            raise ValueError("Unaligned Flister S2/S3 labels")
        neutral = np.median(np.abs(list(measurements[i].values())))
        for pair, score in measurements[i].items():
            a, b = pair.split("_")
            label = 1 if hits[pair][i] == "Lethal" else 0 if abs(score) < neutral else None
            yield cell, a, b, score, label


def ford2023():
    """10.1038/s41598-023-33329-2, Supplemental File 1, Interaction_Scores.new_pi.

    No numeric significance cutoff is published for this table. Use only explicit
    line-specific calls in Results (Figs. 2b,c and 5a). Never distribute the pooled
    or network-only hits across cell lines. Other measurements stay unlabelled.
    """
    book = _book(FORD, "6b16c076ea96b4b5face602a354608a880ae4ee7c3bcdeb466edbfba11928d25")
    names = {"mda468": "MDA-MB-468", "mda231": "MDA-MB-231", "hs578t": "Hs 578T"}
    for line, a, b, score in book["Interaction_Scores"].iter_rows(min_row=2, values_only=True):
        if a == b or a.startswith("ntc") or b.startswith("ntc"):
            continue
        pair = {a, b}
        label = None
        if "PRMT5" in pair and pair & {"CDK7", "CDK9", "CDK12"}:
            label = 1
        elif pair == {"CDK4", "CDK6"}:
            label = int(line != "mda468")
        elif (pair == {"CDK2", "CDK6"} and line != "mda468") or (pair == {"CDK8", "CDK12"} and line == "hs578t"):
            label = 1
        yield names[line], a, b, score, label


def fong2024():
    """10.1038/s41588-024-01971-9, cell-line-scores and cell-line-fdrs.

    Methods, Classifying synthetic essential genes: below the 2.5th percentile
    of AAVS combinations AND FDR < 10%. The CV gate is for pooled contexts only.
    SLB strict negatives use FDR > .25 and the lower half of absolute effects.
    """
    book = _book(FONG, "4a10d978247ebc5009284ca95c7c59c096530f502638932823db17093d842230")
    header, *scores = book["cell-line-scores"].values
    other, *fdrs = book["cell-line-fdrs"].values
    if header != other or [s[:2] for s in scores] != [r[:2] for r in fdrs]:
        raise ValueError("Unaligned Fong score and FDR matrices")
    for i, cell in enumerate(header[2:], 2):
        controls = [r[i] for r in scores if "AAVS" in r[:2] and isinstance(r[i], (int, float))]
        edge = np.quantile(controls, 0.025)
        measured = [(s[0], s[1], s[i], q[i]) for s, q in zip(scores, fdrs, strict=True)
                    if s[0] != s[1] and not {"AAVS", "nontargeting"}.intersection(s[:2])
                    and isinstance(s[i], (int, float)) and isinstance(q[i], (int, float))]
        neutral = np.median([abs(score) for _, _, score, _ in measured])
        for a, b, score, q in measured:
            label = 1 if score < edge and q < 0.1 else 0 if abs(score) < neutral and q > 0.25 else None
            yield cell, a, b, score, label


def klingbeil2024():
    """10.1158/2159-8290.CD-23-1529, S2 DT10 LFC and S4 sensitive GEMINI.

    Kebabci et al. (10.64898/2026.01.19.700065), dual threshold on experimental
    measurements, not their predictions. Study-wide GEMINI >= p90 and LFC < -1.03:
    https://github.com/cancergenetics/context_specific_paralog_SL/blob/f966551eb7625ce432543e73820e978571772f24/notebooks/03_feature_annotation/05_annotate_gemini.ipynb
    Negate GEMINI. Restrict non-hits to the lower half of absolute effects per line.
    """
    lfc = _book(KLINGBEIL.format(2, 2), "897016827bef31abfc6dfd8472f19a1bf11048e739e8250042cfd0da8d7cb230")
    gem = _book(KLINGBEIL.format(4, 4), "d29cb5951e1a3675cdc1ab7980aef91395e94b5f933d9406935a4e8894fca405")
    names, *effects = lfc.active.values
    header, *scores = gem.active.values
    if names[4:] != header[1:]:
        raise ValueError("Unaligned Klingbeil cell lines")
    by_domain = {f"{a}:{da};{b}:{db}": (a, b, values) for a, da, b, db, *values in effects}
    threshold = np.quantile([v for row in scores for v in row[1:] if v != "NA"], 0.9)
    for i, cell in enumerate(header[1:]):
        if cell.startswith("H") and cell[1:].isdigit():
            cell = "NCI-" + cell
        neutral = np.median([abs(r[i+1]) for r in scores if r[i+1] != "NA"])
        for pair, *values in scores:
            value = values[i]
            if value == "NA":
                continue
            a, b, growth = by_domain[pair]
            label = 1 if value >= threshold and growth[i] < -1.03 else 0 if abs(value) < neutral else None
            yield cell, a, b, -value, label


def main() -> None:
    symbols = _symbols()
    dest = DATA_DIR / "screens_extra"
    dest.mkdir(exist_ok=True)
    sources = set(pl.scan_parquet(str(DATA_DIR / "screens/*.parquet")).select("source").unique().collect()["source"])
    for parse in (flister2025_paralogome, fielden2025, ford2023, fong2024, klingbeil2024):
        source = parse.__name__
        mechanism = {fielden2025: "CRISPRi", flister2025_paralogome: "CRISPR-Cas12a"}.get(parse, "CRISPR-KO")
        if source in sources:
            raise ValueError(f"{source} already present in screens")
        rows = []
        skipped = set()
        for cell, a, b, score, label in parse():
            if a not in symbols or b not in symbols:
                skipped.update({a, b} - symbols.keys())
                continue
            a, b = sorted((symbols[a], symbols[b]))
            if a != b and np.isfinite(score):
                if label == 1 and score >= 0:
                    raise ValueError(f"Inconsistent SL direction: {source}, {cell}, {a}, {b}")
                rows.append((cell, a, b, score, label))
        frame = pl.DataFrame(rows, schema={"context": pl.String, "gene_a": pl.String, "gene_b": pl.String,
                                           "score": pl.Float64, "label": pl.Int8}, orient="row")
        # Different assayed domains can map to the same gene pair. Retain only
        # unambiguous measurements instead of choosing the most extreme domain.
        keys = ["context", "gene_a", "gene_b"]
        frame = frame.filter(pl.len().over(keys) == 1).sort(keys).select(
            pl.lit("human").alias("species"), pl.lit(source).alias("source"), "context",
            pl.lit(mechanism).alias("mechanism"),
            "gene_a", "gene_b", "score", "label",
        )
        if parse is flister2025_paralogome:
            existing = pl.read_parquet(DATA_DIR / "screens/flister2025.parquet", columns=keys)
            existing = existing.with_columns(pl.col("gene_a", "gene_b").replace(symbols)).with_columns(
                pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
                pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
            )
            frame = frame.join(existing, on=keys, how="anti")
        print(source, frame.height, "rows,", frame["label"].sum(), "SL, excluded symbols", sorted(skipped))
        frame.write_parquet(dest / f"{source}.parquet")


if __name__ == "__main__":
    main()
