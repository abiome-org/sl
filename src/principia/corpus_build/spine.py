"""Build the canonical 7-species gene spine, certified orthogroups, unified SLB screens table,
and canonical pair universe in `/home/abiome/projects/sl/data/corpus/`.

Outputs:
- `data/corpus/genes.parquet`
- `data/corpus/orthogroups.parquet`
- `data/corpus/sl_screens.parquet`
- `data/corpus/pair_universe.parquet`
"""

from __future__ import annotations

import gzip
import hashlib
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from principia.corpus_build import (
    ALL_SPECIES,
    CALYX_PYTHON_DIR,
    CORPUS_DIR,
    DATA_DIR,
    EVOATLAS_SITES_DIR,
    KD_MECHANISMS,
    KO_MECHANISMS,
)

if str(CALYX_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(CALYX_PYTHON_DIR))

import calyx  # noqa: E402

_MONTH_TOKENS = frozenset({
    "jan", "january", "feb", "february", "mar", "march",
    "apr", "april", "may", "jun", "june", "jul", "july",
    "aug", "august", "sep", "sept", "september",
    "oct", "october", "nov", "november", "dec", "december",
})

_STRUCTURE_AF_COLS: tuple[str, ...] = (
    "n_res",
    "plddt_mean",
    "frac_lt50",
    "frac_ge90",
    "longest_disordered",
    "rg_norm",
    "asphericity",
    "mean_neighbors",
    "rel_contact_order",
    "frac_helix",
    "frac_strand",
    "frac_coil",
)


def _is_day_num(tok: str) -> bool:
    return 1 <= len(tok) <= 2 and tok.isdigit() and 1 <= int(tok) <= 31


def _is_month_num(tok: str) -> bool:
    return 1 <= len(tok) <= 2 and tok.isdigit() and 1 <= int(tok) <= 12


def _is_year_num(tok: str) -> bool:
    if len(tok) == 4 and tok.isdigit():
        return 1900 <= int(tok) <= 2100
    return len(tok) == 2 and tok.isdigit()


def is_excel_date_gene(sym: str) -> bool:
    """Mirror `calyx` `evo.ingest.is_excel_date_gene` exact separator-gated date detection."""
    t = sym.strip()
    if not t:
        return False
    seps = {ch for ch in t if ch in ("-", "/", " ")}
    if len(seps) != 1:
        return False
    sep = next(iter(seps))
    parts = t.split(sep)
    if any(not p for p in parts):
        return False
    if len(parts) == 2:
        a, b = parts
        if _is_day_num(a) and b.lower() in _MONTH_TOKENS:
            return True
        if a.lower() in _MONTH_TOKENS and (_is_day_num(b) or _is_year_num(b)):
            return True
        return False
    if len(parts) == 3:
        a, b, c = parts
        if _is_day_num(a) and b.lower() in _MONTH_TOKENS and _is_year_num(c):
            return True
        if a.lower() in _MONTH_TOKENS and _is_day_num(b) and _is_year_num(c):
            return True
        if len(a) == 4 and _is_year_num(a) and _is_month_num(b) and _is_day_num(c):
            return True
        if len(c) == 4 and _is_year_num(c):
            if (_is_month_num(a) and _is_day_num(b)) or (_is_day_num(a) and _is_month_num(b)):
                return True
    return False


def _slb_orthogroup_split(og_id: str, is_giant: bool) -> str:
    """Deterministic SLB 38 / 26 / 36 orthogroup split (`blake2b` matching `sl/data.py`)."""
    if is_giant:
        return "train"
    digest = hashlib.blake2b(f"slb_og|{og_id}".encode(), digest_size=8).hexdigest()
    bucket = int(digest, 16) % 100
    if bucket < 38:
        return "train"
    if bucket < 64:
        return "val"
    return "test"


def _clean_float_expr(col: str, dtype: pl.DataType = pl.Float32) -> pl.Expr:
    """Cast float column and turn NaN / +/-Inf into true Arrow NULL."""
    c = pl.col(col).cast(pl.Float64)
    return pl.when(c.is_finite()).then(c.cast(dtype)).otherwise(None).alias(col)


def _load_hg38_centromeres(cytoband_path: Path) -> dict[str, int]:
    """Return centromere midpoint in bp per chromosome from UCSC cytoBand_hg38.txt.gz."""
    bounds: dict[str, list[int]] = {}
    with gzip.open(cytoband_path, "rt") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5 and parts[4] == "acen":
                chrom = parts[0].removeprefix("chr")
                s, e = int(parts[1]), int(parts[2])
                if chrom not in bounds:
                    bounds[chrom] = [s, e]
                else:
                    bounds[chrom][0] = min(bounds[chrom][0], s)
                    bounds[chrom][1] = max(bounds[chrom][1], e)
    return {ch: (se[0] + se[1]) // 2 for ch, se in bounds.items()}


def _load_grch38_gtf_backfill(gtf_path: Path, missing_symbols: set[str]) -> dict[str, tuple[str, int, int, str | None]]:
    """Backfill (chrom, start_bp, end_bp, ens_id) for missing human symbols from GRCh38 GTF."""
    if not missing_symbols or not gtf_path.exists():
        return {}
    valid_chroms = {str(i) for i in range(1, 23)} | {"X", "Y", "MT"}
    found: dict[str, tuple[str, int, int, str | None]] = {}
    with gzip.open(gtf_path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 9)
            if len(parts) < 9 or parts[2] != "gene":
                continue
            attrs = parts[8]
            if 'gene_name "' not in attrs:
                continue
            gn = attrs.split('gene_name "', 1)[1].split('"', 1)[0]
            if gn not in missing_symbols:
                continue
            chrom = parts[0].removeprefix("chr")
            if chrom not in valid_chroms:
                continue
            if gn in found:
                continue
            ens_id = attrs.split('gene_id "', 1)[1].split('"', 1)[0] if 'gene_id "' in attrs else None
            found[gn] = (chrom, int(parts[3]), int(parts[4]), ens_id)
    return found


def _aggregate_evoatlas_sites() -> tuple[pl.DataFrame, dict[str, set[str]], dict[str, dict[str, str]]]:
    """Aggregate residue-level EvoAtlas site descriptors per `(species, uniprot)` across all 7 species.

    Returns:
    - aggregated per-`(species, uniprot)` DataFrame (true Arrow NULLs where unmeasured)
    - `site_uniprots_by_sp`: set of UniProt accessions present in `sites/{sp}.parquet`
    - `unique_sym_to_uniprot`: per-species map from unambiguous `symbol` -> `uniprot_accession`
    """
    agg_frames: list[pl.DataFrame] = []
    site_uniprots_by_sp: dict[str, set[str]] = {}
    unique_sym_to_uniprot: dict[str, dict[str, str]] = {}

    for sp in ALL_SPECIES:
        p = EVOATLAS_SITES_DIR / f"{sp}.parquet"
        if not p.exists():
            site_uniprots_by_sp[sp] = set()
            unique_sym_to_uniprot[sp] = {}
            continue

        lf = pl.scan_parquet(p)
        agg = (
            lf.group_by("uniprot_accession")
            .agg([
                pl.col("rsa").filter(pl.col("rsa").is_finite()).mean().cast(pl.Float32).alias("rsa_mean"),
                pl.col("rsa").filter(pl.col("rsa").is_finite()).quantile(0.90).cast(pl.Float32).alias("rsa_p90"),
                pl.col("pocket_8a_mean_omega_constraint")
                .filter(pl.col("pocket_8a_mean_omega_constraint").is_finite())
                .mean()
                .cast(pl.Float32)
                .alias("pocket_8a_mean_omega_constraint_mean"),
                pl.col("pocket_8a_mean_omega_constraint")
                .filter(pl.col("pocket_8a_mean_omega_constraint").is_finite())
                .quantile(0.90)
                .cast(pl.Float32)
                .alias("pocket_8a_mean_omega_constraint_p90"),
                pl.col("mam_omega_site_eb")
                .filter(pl.col("mam_omega_site_eb").is_finite())
                .mean()
                .cast(pl.Float32)
                .alias("mam_omega_site_eb_mean"),
                pl.col("mam_omega_site_eb")
                .filter(pl.col("mam_omega_site_eb").is_finite())
                .quantile(0.90)
                .cast(pl.Float32)
                .alias("mam_omega_site_eb_p90"),
                pl.col("functional_site_category").is_not_null().sum().cast(pl.Int32).alias("n_functional_sites"),
                pl.col("ddpca_folding_ddg")
                .filter(pl.col("ddpca_folding_ddg").is_finite())
                .mean()
                .cast(pl.Float32)
                .alias("ddpca_folding_ddg_mean"),
                pl.col("ddpca_folding_ddg")
                .filter(pl.col("ddpca_folding_ddg").is_finite())
                .quantile(0.90)
                .cast(pl.Float32)
                .alias("ddpca_folding_ddg_p90"),
                pl.col("ddpca_binding_ddg")
                .filter(pl.col("ddpca_binding_ddg").is_finite())
                .mean()
                .cast(pl.Float32)
                .alias("ddpca_binding_ddg_mean"),
                pl.col("ddpca_binding_ddg")
                .filter(pl.col("ddpca_binding_ddg").is_finite())
                .quantile(0.90)
                .cast(pl.Float32)
                .alias("ddpca_binding_ddg_p90"),
            ])
            .with_columns(pl.lit(sp).alias("species"))
            .rename({"uniprot_accession": "uniprot"})
            .collect()
        )
        site_uniprots_by_sp[sp] = set(agg["uniprot"].to_list())
        agg_frames.append(agg)

        # Unambiguous symbol -> uniprot fallback map from sites
        sym_df = (
            lf.select(["symbol", "uniprot_accession"])
            .filter(pl.col("symbol").is_not_null())
            .unique()
            .group_by("symbol")
            .agg([pl.col("uniprot_accession").n_unique().alias("n"), pl.col("uniprot_accession").first().alias("up")])
            .filter(pl.col("n") == 1)
            .collect()
        )
        unique_sym_to_uniprot[sp] = dict(zip(sym_df["symbol"].to_list(), sym_df["up"].to_list()))

    sites_agg = pl.concat(agg_frames, how="vertical")
    # Guard against any NaN surviving quantile/mean
    float_cols = [c for c in sites_agg.columns if c not in ("species", "uniprot", "n_functional_sites")]
    sites_agg = sites_agg.with_columns([_clean_float_expr(c, pl.Float32) for c in float_cols])
    return sites_agg, site_uniprots_by_sp, unique_sym_to_uniprot


def _certify_and_build_orthogroups(
    all_nodes: set[tuple[str, str]],
    slb_pairs_unique: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build certified 7-species orthogroups preserving frozen SLB 38/26/36 splits.

    Runs `calyx.orthogroup_certify` over the full SLB homology graph to certify zero
    `shared_og_violations` and zero `homology_edge_violations`, then extends the frozen
    SLB orthogroups across all canonical 7-species genes in `all_nodes` without moving
    any frozen SLB gene or introducing any training leakage.
    """
    slb_dir = DATA_DIR / "slb"
    feat_dir = DATA_DIR / "features"

    sf = pl.read_parquet(slb_dir / "families.parquet").filter(pl.col("species").is_in(ALL_SPECIES))
    orth = pl.read_parquet(slb_dir / "orthologs.parquet").filter(
        pl.col("species_a").is_in(ALL_SPECIES) & pl.col("species_b").is_in(ALL_SPECIES)
    )
    og_raw = (
        pl.scan_parquet(feat_dir / "ortho_groups.parquet")
        .filter(
            pl.col("species").is_in(ALL_SPECIES)
            & (pl.col("term").str.starts_with("orthodb:2759:") | pl.col("term").str.starts_with("eggnog:1:"))
        )
        .collect()
    )
    pd_df = pl.read_parquet(feat_dir / "paralog_diamond.parquet").filter(pl.col("species").is_in(ALL_SPECIES))
    pe_df = pl.read_parquet(feat_dir / "paralog_ensembl.parquet").filter(pl.col("species").is_in(ALL_SPECIES))

    # --- 1. Native Calyx certification over the SLB universe + all unique SLB pairs ---
    sp_to_id = {s: i for i, s in enumerate(ALL_SPECIES)}
    slb_genes = sorted(set(zip(sf["species"].to_list(), sf["gene"].to_list())))
    g_to_id = {g: i for i, g in enumerate(slb_genes)}

    obs_nodes_arr = np.array([[sp_to_id[sp], i] for i, (sp, _) in enumerate(slb_genes)], dtype=np.uint32)

    fams_uniq = sorted(set(zip(sf["species"].to_list(), sf["family"].to_list())))
    f_to_id = {f: i for i, f in enumerate(fams_uniq)}
    families_arr = np.array(
        [[sp_to_id[sp], g_to_id[(sp, g)], f_to_id[(sp, f)]] for sp, g, f in sf.select(["species", "gene", "family"]).iter_rows()],
        dtype=np.uint32,
    )

    orth_rows = [
        [sp_to_id[sa], g_to_id[(sa, ga)], sp_to_id[sb], g_to_id[(sb, gb)]]
        for sa, ga, sb, gb in orth.iter_rows()
        if (sa, ga) in g_to_id and (sb, gb) in g_to_id
    ]
    orth_arr = np.array(orth_rows, dtype=np.uint32) if orth_rows else np.empty((0, 4), dtype=np.uint32)

    term_to_id: dict[str, int] = {}
    og_rows: list[list[int]] = []
    for sp, g, t in og_raw.iter_rows():
        if (sp, g) in g_to_id:
            tid = term_to_id.setdefault(t, len(term_to_id))
            og_rows.append([tid, 1 if t.startswith("eggnog:1:") else 0, sp_to_id[sp], g_to_id[(sp, g)]])
    og_arr = np.array(og_rows, dtype=np.uint32) if og_rows else np.empty((0, 4), dtype=np.uint32)

    hom_nodes_rows: list[list[int]] = []
    hom_metrics_rows: list[list[float]] = []
    for sp, ga, gb, pident, ca, cb, ig in pd_df.select(
        ["species", "gene_a", "gene_b", "pident", "cov_a", "cov_b", "ident_global"]
    ).iter_rows():
        if (sp, ga) in g_to_id and (sp, gb) in g_to_id:
            sid = sp_to_id[sp]
            hom_nodes_rows.append([sid, g_to_id[(sp, ga)], sid, g_to_id[(sp, gb)]])
            hom_metrics_rows.append([float(pident), float(ca), float(cb), float(ig) if ig is not None else float("nan")])
    for sp, ga, gb, ia, ib in pe_df.select(["species", "gene_a", "gene_b", "identity_a", "identity_b"]).iter_rows():
        if ia is not None and ib is not None and min(ia, ib) >= 0.30 and (sp, ga) in g_to_id and (sp, gb) in g_to_id:
            sid = sp_to_id[sp]
            mi = float(min(ia, ib))
            hom_nodes_rows.append([sid, g_to_id[(sp, ga)], sid, g_to_id[(sp, gb)]])
            hom_metrics_rows.append([mi * 100.0, 1.0, 1.0, mi])
    hom_nodes_arr = np.array(hom_nodes_rows, dtype=np.uint32)
    hom_metrics_arr = np.array(hom_metrics_rows, dtype=np.float64)

    q_arr = np.array(
        [[sp_to_id[sp], g_to_id[(sp, ga)], g_to_id[(sp, gb)]] for sp, ga, gb in slb_pairs_unique.iter_rows()],
        dtype=np.uint32,
    )

    t0 = time.time()
    cert = calyx.orthogroup_certify(
        obs_nodes_arr,
        q_arr,
        families=families_arr,
        orthologs=orth_arr,
        ortho_groups=og_arr,
        hom_nodes=hom_nodes_arr,
        hom_metrics=hom_metrics_arr,
        ratios=(38, 26, 36),
    )
    t_cert = time.time() - t0
    if not cert.certified or cert.shared_og_violations != 0 or cert.homology_edge_violations != 0:
        raise RuntimeError(
            f"calyx.orthogroup_certify failed: certified={cert.certified}, "
            f"shared_og_violations={cert.shared_og_violations}, "
            f"homology_edge_violations={cert.homology_edge_violations}"
        )

    # --- 2. Preserve frozen SLB (og_id, split) and extend cleanly to all canonical spine genes ---
    sf_og: dict[tuple[str, str], str] = {}
    sf_split: dict[tuple[str, str], str] = {}
    for sp, g, og, sp_split in sf.select(["species", "gene", "orthogroup", "split"]).iter_rows():
        sf_og[(sp, g)] = str(og)
        sf_split[(sp, g)] = str(sp_split)

    # Verify frozen SLB table itself has zero shared-OG and zero homology-edge violations
    pd_hi = pd_df.filter(
        ((pl.min_horizontal("cov_a", "cov_b") >= 0.50) & ((pl.col("ident_global") >= 0.30) | (pl.col("pident") >= 50.0)))
        | (pl.col("ident_global") >= 0.50)
    ).select(["species", "gene_a", "gene_b"])
    pe_hi = pe_df.filter(pl.min_horizontal("identity_a", "identity_b") >= 0.30).select(["species", "gene_a", "gene_b"])

    slb_og_splits: dict[str, set[str]] = defaultdict(set)
    for k, og in sf_og.items():
        slb_og_splits[og].add(sf_split[k])
    slb_shared_og_v = sum(1 for v in slb_og_splits.values() if len(v) > 1)
    assert slb_shared_og_v == 0, f"Frozen SLB has {slb_shared_og_v} shared-OG split violations"

    adj: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    slb_hom_v = 0
    for df_edges in (pd_hi, pe_hi):
        for sp, ga, gb in df_edges.iter_rows():
            ka, kb = (sp, ga), (sp, gb)
            if ka in all_nodes and kb in all_nodes and ka != kb:
                adj[ka].add(kb)
                adj[kb].add(ka)
                sa, sb = sf_split.get(ka), sf_split.get(kb)
                if sa is not None and sb is not None and sa != sb:
                    slb_hom_v += 1
    assert slb_hom_v == 0, f"Frozen SLB has {slb_hom_v} cross-split homology edge violations"

    for sa, ga, sb, gb in orth.iter_rows():
        ka, kb = (sa, ga), (sb, gb)
        if ka in all_nodes and kb in all_nodes and ka != kb:
            adj[ka].add(kb)
            adj[kb].add(ka)

    # Partition non-SLB genes into connected components via direct homology + ortholog edges
    non_slb = sorted(all_nodes - set(sf_og.keys()))
    parent_ns: dict[tuple[str, str], tuple[str, str]] = {n: n for n in non_slb}

    def find_ns(x: tuple[str, str]) -> tuple[str, str]:
        while parent_ns[x] != x:
            parent_ns[x] = parent_ns[parent_ns[x]]
            x = parent_ns[x]
        return x

    def union_ns(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = find_ns(a), find_ns(b)
        if ra != rb:
            parent_ns[ra] = rb

    for g in non_slb:
        for nb in adj.get(g, ()):
            if nb in parent_ns:
                union_ns(g, nb)

    ns_comps: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for g in non_slb:
        ns_comps[find_ns(g)].append(g)

    node_og: dict[tuple[str, str], str] = dict(sf_og)
    node_split: dict[tuple[str, str], str] = dict(sf_split)
    unanchored_nodes: set[tuple[str, str]] = set()
    bridge_conflict_genes = 0

    for mems in ns_comps.values():
        slb_ogs: set[str] = set()
        slb_sps: set[str] = set()
        for g in mems:
            for nb in adj.get(g, ()):
                if nb in sf_og:
                    slb_ogs.add(sf_og[nb])
                    slb_sps.add(sf_split[nb])
        if not slb_sps:
            unanchored_nodes.update(mems)
        elif len(slb_sps) == 1:
            sp_assigned = next(iter(slb_sps))
            og_assigned = min(slb_ogs)
            for g in mems:
                node_og[g] = og_assigned
                node_split[g] = sp_assigned
        else:
            # Non-SLB component bridges two different frozen SLB splits; pin to strictest held-out split
            # under its own orthogroup ID so it never leaks held-out homologs into `train`.
            sp_assigned = "test" if "test" in slb_sps else "val"
            rep = min(mems)
            og_assigned = f"og:{rep[0]}:{rep[1]}"
            bridge_conflict_genes += len(mems)
            for g in mems:
                node_og[g] = og_assigned
                node_split[g] = sp_assigned

    # For non-SLB genes touching zero frozen SLB nodes, also group via OrthoDB Eukaryota / LUCA eggNOG
    parent_u: dict[tuple[str, str], tuple[str, str]] = {n: n for n in unanchored_nodes}

    def find_u(x: tuple[str, str]) -> tuple[str, str]:
        while parent_u[x] != x:
            parent_u[x] = parent_u[parent_u[x]]
            x = parent_u[x]
        return x

    def union_u(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = find_u(a), find_u(b)
        if ra != rb:
            parent_u[ra] = rb

    for g in unanchored_nodes:
        for nb in adj.get(g, ()):
            if nb in parent_u:
                union_u(g, nb)

    euk_grp: dict[str, list[tuple[str, str]]] = defaultdict(list)
    luca_grp: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for sp, g, t in og_raw.iter_rows():
        k = (sp, g)
        if k not in parent_u:
            continue
        if t.startswith("orthodb:2759:"):
            euk_grp[t].append(k)
        else:
            luca_grp[t].append(k)
    for grp in euk_grp.values():
        if 2 <= len(grp) <= 150:
            first = grp[0]
            for x in grp[1:]:
                union_u(first, x)
    for grp in luca_grp.values():
        if 2 <= len(grp) <= 25 and any(sp == "bsub" for sp, _ in grp):
            first = grp[0]
            for x in grp[1:]:
                union_u(first, x)

    u_comps: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for g in unanchored_nodes:
        u_comps[find_u(g)].append(g)

    for mems in u_comps.values():
        rep = min(mems)
        og_id = f"og:{rep[0]}:{rep[1]}"
        sp_assigned = _slb_orthogroup_split(og_id, is_giant=(len(mems) > 150))
        for g in mems:
            node_og[g] = og_id
            node_split[g] = sp_assigned

    # Compute final orthogroup sizes, giant flags, and WGD flags
    og_members: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for k in sorted(all_nodes):
        og_members[node_og[k]].append(k)

    # Identify WGD genes (yeast WGD pairs + vertebrate ohnologs + YGOB wgd_scer)
    wgd_genes: set[tuple[str, str]] = set()
    pe_wgd = pe_df.filter((pl.col("wgd_pair") == True) | (pl.col("ohnolog_level") >= 1)).select(  # noqa: E712
        ["species", "gene_a", "gene_b"]
    )
    for sp, ga, gb in pe_wgd.iter_rows():
        wgd_genes.add((sp, ga))
        wgd_genes.add((sp, gb))
    wgd_scer_path = DATA_DIR / "evo" / "wgd_scer" / "genes.parquet"
    if wgd_scer_path.exists():
        for g in pl.read_parquet(wgd_scer_path)["gene"].to_list():
            wgd_genes.add(("scer", str(g)))

    og_has_wgd: dict[str, bool] = {
        og_id: any(m in wgd_genes for m in mems) for og_id, mems in og_members.items()
    }

    # Final audit across all 103k genes and all SLB pairs
    final_og_splits: dict[str, set[str]] = defaultdict(set)
    for k in all_nodes:
        final_og_splits[node_og[k]].add(node_split[k])
    final_shared_og_v = sum(1 for v in final_og_splits.values() if len(v) > 1)
    assert final_shared_og_v == 0, f"Materialized orthogroups have {final_shared_og_v} shared-OG violations"

    # Build orthogroups.parquet DataFrame
    sorted_nodes = sorted(all_nodes)
    og_df = pl.DataFrame(
        {
            "species": [sp for sp, _ in sorted_nodes],
            "gene_id": [g for _, g in sorted_nodes],
            "og_id": [node_og[k] for k in sorted_nodes],
            "split": [node_split[k] for k in sorted_nodes],
            "og_size": [len(og_members[node_og[k]]) for k in sorted_nodes],
            "is_giant": [len(og_members[node_og[k]]) > 150 for k in sorted_nodes],
            "has_wgd": [og_has_wgd[node_og[k]] for k in sorted_nodes],
        },
        schema={
            "species": pl.String,
            "gene_id": pl.String,
            "og_id": pl.String,
            "split": pl.String,
            "og_size": pl.Int32,
            "is_giant": pl.Boolean,
            "has_wgd": pl.Boolean,
        },
    )

    stats = {
        "calyx_cert_seconds": round(t_cert, 2),
        "calyx_certified": cert.certified,
        "calyx_shared_og_violations": cert.shared_og_violations,
        "calyx_homology_edge_violations": cert.homology_edge_violations,
        "calyx_num_orthogroups": cert.num_orthogroups,
        "calyx_giant_og_count": cert.giant_og_count,
        "slb_frozen_shared_og_violations": slb_shared_og_v,
        "slb_frozen_homology_edge_violations": slb_hom_v,
        "total_genes": og_df.height,
        "total_orthogroups": len(og_members),
        "total_giant_ogs": sum(1 for mems in og_members.values() if len(mems) > 150),
        "total_wgd_ogs": sum(1 for v in og_has_wgd.values() if v),
        "non_slb_bridge_genes_pinned_heldout": bridge_conflict_genes,
    }
    return og_df, stats


def _build_genes_table(
    og_df: pl.DataFrame,
    fg_df: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Assemble `genes.parquet` with genomic coordinates, arms, UniProt IDs, and biophysical scalars."""
    feat_dir = DATA_DIR / "features"
    annot_dir = DATA_DIR / "evo" / "_raw" / "annot_human"

    # Base coordinates & metadata from features/genes.parquet
    fg_sub = (
        fg_df.filter(pl.col("species").is_in(ALL_SPECIES))
        .select([
            "species",
            "gene_id",
            pl.col("ens_id").cast(pl.String),
            pl.col("chrom").cast(pl.String),
            pl.col("start").cast(pl.Int64).alias("start_bp"),
            pl.col("end").cast(pl.Int64).alias("end_bp"),
            pl.col("protein_len").cast(pl.Int32),
        ])
        .unique(subset=["species", "gene_id"], keep="first")
    )

    base = og_df.select(["species", "gene_id", "og_id", "split"]).join(
        fg_sub, on=["species", "gene_id"], how="left"
    )

    # Backfill missing human genomic coordinates from GRCh38.111 GTF
    missing_h_syms = set(
        base.filter((pl.col("species") == "human") & pl.col("chrom").is_null())["gene_id"].to_list()
    )
    gtf_backfill = _load_grch38_gtf_backfill(annot_dir / "Homo_sapiens.GRCh38.111.gtf.gz", missing_h_syms)
    if gtf_backfill:
        bf_df = pl.DataFrame(
            {
                "species": ["human"] * len(gtf_backfill),
                "gene_id": list(gtf_backfill.keys()),
                "_bf_chrom": [v[0] for v in gtf_backfill.values()],
                "_bf_start": [v[1] for v in gtf_backfill.values()],
                "_bf_end": [v[2] for v in gtf_backfill.values()],
                "_bf_ens": [v[3] for v in gtf_backfill.values()],
            },
            schema={
                "species": pl.String,
                "gene_id": pl.String,
                "_bf_chrom": pl.String,
                "_bf_start": pl.Int64,
                "_bf_end": pl.Int64,
                "_bf_ens": pl.String,
            },
        )
        base = (
            base.join(bf_df, on=["species", "gene_id"], how="left")
            .with_columns([
                pl.coalesce(["chrom", "_bf_chrom"]).alias("chrom"),
                pl.coalesce(["start_bp", "_bf_start"]).alias("start_bp"),
                pl.coalesce(["end_bp", "_bf_end"]).alias("end_bp"),
                pl.coalesce(["ens_id", "_bf_ens"]).alias("ens_id"),
            ])
            .drop(["_bf_chrom", "_bf_start", "_bf_end", "_bf_ens"])
        )

    # Derive chromosome arm (`p`/`q` for human nuclear chroms via hg38 centromeres; `chrom` otherwise)
    centromeres = _load_hg38_centromeres(annot_dir / "cytoBand_hg38.txt.gz")
    cen_df = pl.DataFrame(
        {"chrom": list(centromeres.keys()), "_cen_mid": list(centromeres.values())},
        schema={"chrom": pl.String, "_cen_mid": pl.Int64},
    )
    base = (
        base.join(cen_df, on="chrom", how="left")
        .with_columns(
            pl.when(pl.col("chrom").is_null())
            .then(None)
            .when(pl.col("species") != "human")
            .then(pl.col("chrom"))
            .when(pl.col("chrom") == "MT")
            .then(pl.lit("MT"))
            .when(pl.col("_cen_mid").is_not_null() & pl.col("start_bp").is_not_null() & pl.col("end_bp").is_not_null())
            .then(
                pl.when(((pl.col("start_bp") + pl.col("end_bp")) // 2) < pl.col("_cen_mid"))
                .then(pl.lit("p"))
                .otherwise(pl.lit("q"))
            )
            .otherwise(None)
            .alias("arm")
        )
        .drop("_cen_mid")
    )

    # Aggregate EvoAtlas site-level descriptors per (species, uniprot)
    sites_agg, site_uniprots_by_sp, unique_sym_to_uniprot = _aggregate_evoatlas_sites()

    # Load structure_af.parquet (UniProt + 12 intrinsic biophysical scalars)
    saf = (
        pl.read_parquet(feat_dir / "structure_af.parquet")
        .filter(pl.col("species").is_in(ALL_SPECIES))
        .select(
            ["species", "gene_id", pl.col("uniprot").cast(pl.String).alias("_up_af")]
            + [_clean_float_expr(c, pl.Float32) for c in _STRUCTURE_AF_COLS]
        )
        .unique(subset=["species", "gene_id"], keep="first")
    )

    # Secondary UniProt map from id_map.parquet (prefer accessions present in sites/{sp})
    im_up_raw = (
        pl.scan_parquet(feat_dir / "id_map.parquet")
        .filter(pl.col("species").is_in(ALL_SPECIES) & pl.col("term").str.starts_with("uniprot:"))
        .select(["species", "gene_id", pl.col("term").str.slice(8).alias("up")])
        .unique()
        .collect()
    )
    best_im_up: dict[tuple[str, str], tuple[int, str]] = {}
    for sp, gid, up in im_up_raw.iter_rows():
        in_sites = 0 if up in site_uniprots_by_sp.get(sp, set()) else 1
        cand = (in_sites, up)
        prev = best_im_up.get((sp, gid))
        if prev is None or cand < prev:
            best_im_up[(sp, gid)] = cand
    im_up_df = pl.DataFrame(
        {
            "species": [k[0] for k in best_im_up],
            "gene_id": [k[1] for k in best_im_up],
            "_up_im": [v[1] for v in best_im_up.values()],
        },
        schema={"species": pl.String, "gene_id": pl.String, "_up_im": pl.String},
    )

    # Tertiary UniProt fallback via unambiguous symbol in sites/{sp}
    sym_rows: list[tuple[str, str, str]] = []
    for sp, smap in unique_sym_to_uniprot.items():
        for sym, up in smap.items():
            sym_rows.append((sp, sym, up))
    sym_up_df = pl.DataFrame(
        {
            "species": [r[0] for r in sym_rows],
            "gene_id": [r[1] for r in sym_rows],
            "_up_sym": [r[2] for r in sym_rows],
        },
        schema={"species": pl.String, "gene_id": pl.String, "_up_sym": pl.String},
    )

    # Load PaxDB protein abundance
    pax = (
        pl.read_parquet(feat_dir / "protein_abundance_paxdb.parquet")
        .filter(pl.col("species").is_in(ALL_SPECIES))
        .select([
            "species",
            "gene_id",
            pl.when(pl.col("log10_ppm").is_finite()).then(pl.col("log10_ppm").cast(pl.Float32)).otherwise(None).alias("paxdb_log10_ppm"),
            pl.when(pl.col("rank_pct").is_finite()).then(pl.col("rank_pct").cast(pl.Float32)).otherwise(None).alias("paxdb_rank_pct"),
        ])
        .unique(subset=["species", "gene_id"], keep="first")
    )

    genes_df = (
        base.join(saf, on=["species", "gene_id"], how="left")
        .join(im_up_df, on=["species", "gene_id"], how="left")
        .join(sym_up_df, on=["species", "gene_id"], how="left")
        .with_columns(pl.coalesce(["_up_af", "_up_im", "_up_sym"]).alias("uniprot"))
        .drop(["_up_af", "_up_im", "_up_sym"])
        .join(pax, on=["species", "gene_id"], how="left")
        .join(sites_agg, on=["species", "uniprot"], how="left")
    )

    ordered_cols = [
        "species",
        "gene_id",
        "og_id",
        "split",
        "uniprot",
        "ens_id",
        "chrom",
        "arm",
        "start_bp",
        "end_bp",
        "protein_len",
        *_STRUCTURE_AF_COLS,
        "paxdb_log10_ppm",
        "paxdb_rank_pct",
        "rsa_mean",
        "rsa_p90",
        "pocket_8a_mean_omega_constraint_mean",
        "pocket_8a_mean_omega_constraint_p90",
        "mam_omega_site_eb_mean",
        "mam_omega_site_eb_p90",
        "n_functional_sites",
        "ddpca_folding_ddg_mean",
        "ddpca_folding_ddg_p90",
        "ddpca_binding_ddg_mean",
        "ddpca_binding_ddg_p90",
    ]
    genes_df = genes_df.select(ordered_cols).sort(["species", "gene_id"])

    # Hygiene checks: Excel-date gene IDs & 64-char prefix truncation collisions
    gids = genes_df["gene_id"].to_list()
    excel_bad = [g for g in set(gids) if is_excel_date_gene(g)]
    sp_gids = [f"{sp}:{g}" for sp, g in zip(genes_df["species"].to_list(), gids)]
    trunc_map: dict[str, set[str]] = defaultdict(set)
    for sg in sp_gids:
        trunc_map[sg[:64]].add(sg)
    trunc_collisions = sum(1 for v in trunc_map.values() if len(v) > 1)
    assert len(excel_bad) == 0, f"Excel-date mangled gene_ids detected: {excel_bad[:10]}"
    assert trunc_collisions == 0, f"64-char prefix truncation collisions detected: {trunc_collisions}"

    stats = {
        "rows": genes_df.height,
        "gtf_backfilled_human_coords": len(gtf_backfill),
        "uniprot_non_null": int(genes_df["uniprot"].is_not_null().sum()),
        "sites_matched": int(genes_df["rsa_mean"].is_not_null().sum()),
        "excel_date_gene_ids": len(excel_bad),
        "truncation_collisions_64": trunc_collisions,
    }
    return genes_df, stats


def _build_sl_screens_table() -> tuple[pl.DataFrame, dict[str, Any]]:
    """Consolidate all 9 SLB pair tables into `sl_screens.parquet` preserving exact `row_id`."""
    slb_dir = DATA_DIR / "slb"
    join_key = ["split", "species", "source", "context", "mechanism", "gene_a", "gene_b"]

    main_parts: list[pl.DataFrame] = []
    xs_parts: list[pl.DataFrame] = []
    xm_parts: list[pl.DataFrame] = []
    for sp_name in ("train", "val", "test"):
        m = pl.read_parquet(slb_dir / f"pairs_{sp_name}.parquet").with_columns(pl.lit(sp_name).alias("split"))
        xs = (
            pl.read_parquet(slb_dir / f"pairs_xspecies_{sp_name}.parquet")
            .select(["row_id", "species", "source", "context", "mechanism", "gene_a", "gene_b"])
            .with_columns(pl.lit(sp_name).alias("split"), pl.lit(True).alias("in_xspecies"))
            .rename({"row_id": "row_id_xspecies"})
        )
        xm = (
            pl.read_parquet(slb_dir / f"pairs_xmech_{sp_name}.parquet")
            .select(["row_id", "species", "source", "context", "mechanism", "gene_a", "gene_b"])
            .with_columns(pl.lit(sp_name).alias("split"), pl.lit(True).alias("in_xmech"))
            .rename({"row_id": "row_id_xmech"})
        )
        main_parts.append(m)
        xs_parts.append(xs)
        xm_parts.append(xm)

    df = pl.concat(main_parts, how="vertical")
    xs_df = pl.concat(xs_parts, how="vertical")
    xm_df = pl.concat(xm_parts, how="vertical")

    # Canonicalize ordering if any row ever had gene_a > gene_b (SLB is already 100% ordered)
    n_swapped = int((df["gene_a"] > df["gene_b"]).sum())
    assert n_swapped == 0, f"Unexpected non-canonical gene_a > gene_b rows in SLB: {n_swapped}"

    df = (
        df.join(xs_df, on=join_key, how="left", validate="1:1")
        .join(xm_df, on=join_key, how="left", validate="1:1")
        .with_columns([
            pl.lit(True).alias("in_main"),
            pl.col("in_xspecies").fill_null(False),
            pl.col("in_xmech").fill_null(False),
            pl.col("row_id").cast(pl.UInt32),
            pl.col("row_id_xspecies").cast(pl.UInt32),
            pl.col("row_id_xmech").cast(pl.UInt32),
        ])
    )
    assert int(df["in_xspecies"].sum()) == xs_df.height, "xspecies row conservation mismatch"
    assert int(df["in_xmech"].sum()) == xm_df.height, "xmech row conservation mismatch"

    # Mechanism remaining dosage: 0.0 for KO mechanisms, 0.2 for KD mechanisms
    unknown_mechs = set(df["mechanism"].unique().to_list()) - (set(KO_MECHANISMS) | set(KD_MECHANISMS))
    assert not unknown_mechs, f"Unknown SLB mechanisms: {unknown_mechs}"
    df = df.with_columns(
        pl.when(pl.col("mechanism").is_in(KO_MECHANISMS))
        .then(pl.lit(0.0, dtype=pl.Float32))
        .otherwise(pl.lit(0.2, dtype=pl.Float32))
        .alias("dose_remaining")
    )

    # Within-screen robust standardized epistasis z_epi (larger = more SL, matching models/_common.py)
    # Fit screen location/scale on train rows when n_train >= 30 so val/test outcomes never influence scaling.
    sc_all = df["score"].to_numpy().astype(np.float64)
    sp_arr = df["split"].to_numpy()
    z_epi = np.full(df.height, np.nan, dtype=np.float32)

    idx_df = df.select(["species", "source", "context", "mechanism"]).with_row_index("_idx")
    for _, grp in idx_df.group_by(["species", "source", "context", "mechanism"]):
        idx = grp["_idx"].to_numpy()
        s = sc_all[idx]
        fin = np.isfinite(s)
        if not fin.any():
            continue
        tr_fin = fin & (sp_arr[idx] == "train")
        ref = s[tr_fin] if int(tr_fin.sum()) >= 30 else s[fin]
        med = float(np.median(ref))
        mad = float(np.median(np.abs(ref - med))) * 1.4826
        scale = mad if mad > 1e-4 else max(float(np.std(ref)), 1e-4)
        z_vals = np.clip(-(s[fin] - med) / scale, -6.0, 6.0).astype(np.float32)
        z_epi[idx[fin]] = z_vals

    df = df.with_columns(pl.Series("z_epi", z_epi, dtype=pl.Float32)).with_columns([
        _clean_float_expr("fit_a", pl.Float32),
        _clean_float_expr("fit_b", pl.Float32),
        _clean_float_expr("expr_min", pl.Float32),
        _clean_float_expr("score", pl.Float32),
        _clean_float_expr("z_epi", pl.Float32),
    ])

    ordered_cols = [
        "row_id",
        "row_id_xspecies",
        "row_id_xmech",
        "split",
        "in_main",
        "in_xspecies",
        "in_xmech",
        "species",
        "source",
        "context",
        "mechanism",
        "dose_remaining",
        "gene_a",
        "gene_b",
        "og_a",
        "og_b",
        "is_paralog",
        "fit_a",
        "fit_b",
        "expr_min",
        "score",
        "gi_class",
        "label",
        "z_epi",
    ]
    df = df.select(ordered_cols)

    stats = {
        "rows": df.height,
        "train_rows": int((df["split"] == "train").sum()),
        "val_rows": int((df["split"] == "val").sum()),
        "test_rows": int((df["split"] == "test").sum()),
        "xspecies_rows": int(df["in_xspecies"].sum()),
        "xmech_rows": int(df["in_xmech"].sum()),
        "n_screens": int(df.select(["species", "source", "context", "mechanism"]).n_unique()),
    }
    return df, stats


def _canonical_pairs_from_df(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.filter(pl.col("species").is_in(ALL_SPECIES))
        .select([
            pl.col("species").cast(pl.String),
            pl.min_horizontal("gene_a", "gene_b").cast(pl.String).alias("gene_a"),
            pl.max_horizontal("gene_a", "gene_b").cast(pl.String).alias("gene_b"),
        ])
        .filter(pl.col("gene_a").is_not_null() & pl.col("gene_b").is_not_null() & (pl.col("gene_a") != pl.col("gene_b")))
        .unique()
    )


def _build_pair_universe_table(
    sl_screens: pl.DataFrame,
    og_df: pl.DataFrame,
    *,
    n_random_bg: int = 200_000,
    seed: int = 20261223,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build `pair_universe.parquet` covering SLB, paralogs, PPI, complexes (size<=50), and 200k train BG pairs."""
    feat_dir = DATA_DIR / "features"

    slb_pairs = _canonical_pairs_from_df(sl_screens.select(["species", "gene_a", "gene_b"])).with_columns(
        pl.lit(True).alias("in_slb")
    )
    pd_pairs = _canonical_pairs_from_df(
        pl.read_parquet(feat_dir / "paralog_diamond.parquet", columns=["species", "gene_a", "gene_b"])
    )
    pe_pairs = _canonical_pairs_from_df(
        pl.read_parquet(feat_dir / "paralog_ensembl.parquet", columns=["species", "gene_a", "gene_b"])
    )
    paralog_pairs = pl.concat([pd_pairs, pe_pairs], how="vertical").unique().with_columns(
        pl.lit(True).alias("_in_paralog_src")
    )
    ppi_pairs = _canonical_pairs_from_df(
        pl.read_parquet(feat_dir / "ppi_physical_union_v3.parquet", columns=["species", "gene_a", "gene_b"])
    ).with_columns(pl.lit(True).alias("in_ppi"))

    # Within-complex pairs for complexes of size <= 50
    cx = (
        pl.read_parquet(feat_dir / "complexes.parquet", columns=["species", "term", "gene_id", "size"])
        .filter(pl.col("species").is_in(ALL_SPECIES) & (pl.col("size") <= 50))
        .select(["species", "term", "gene_id"])
        .unique()
    )
    cx_pairs_rows: list[tuple[str, str, str]] = []
    for (sp, _term), grp in cx.group_by(["species", "term"]):
        gs = sorted(grp["gene_id"].to_list())
        n = len(gs)
        if 2 <= n <= 50:
            for i in range(n):
                ga = gs[i]
                for j in range(i + 1, n):
                    cx_pairs_rows.append((str(sp), ga, gs[j]))
    cx_pairs = (
        pl.DataFrame(
            {
                "species": [r[0] for r in cx_pairs_rows],
                "gene_a": [r[1] for r in cx_pairs_rows],
                "gene_b": [r[2] for r in cx_pairs_rows],
            },
            schema={"species": pl.String, "gene_a": pl.String, "gene_b": pl.String},
        )
        .unique()
        .with_columns(pl.lit(True).alias("in_complex"))
    )

    union_keys = pl.concat(
        [
            slb_pairs.select(["species", "gene_a", "gene_b"]),
            paralog_pairs.select(["species", "gene_a", "gene_b"]),
            ppi_pairs.select(["species", "gene_a", "gene_b"]),
            cx_pairs.select(["species", "gene_a", "gene_b"]),
        ],
        how="vertical",
    ).unique()

    # Sample ~200,000 stratified random unlabeled `train`-orthogroup background pairs across all 7 species
    train_og = og_df.filter(pl.col("split") == "train").select(["species", "gene_id", "og_id"])
    sp_train_genes: dict[str, tuple[list[str], list[str]]] = {}
    for sp in ALL_SPECIES:
        sub = train_og.filter(pl.col("species") == sp).sort("gene_id")
        sp_train_genes[sp] = (sub["gene_id"].to_list(), sub["og_id"].to_list())

    # Allocate targets proportional to sqrt(n_train_genes) so smaller species (bsub/spom/scer) are well represented
    weights = {sp: math.sqrt(len(sp_train_genes[sp][0])) for sp in ALL_SPECIES}
    w_sum = sum(weights.values())
    quotas = {sp: int(round(n_random_bg * weights[sp] / w_sum)) for sp in ALL_SPECIES}
    quotas["human"] += n_random_bg - sum(quotas.values())

    rng = np.random.default_rng(seed)
    bg_rows_sp: list[str] = []
    bg_rows_ga: list[str] = []
    bg_rows_gb: list[str] = []
    bg_counts: dict[str, int] = {}

    for sp in ALL_SPECIES:
        quota = quotas[sp]
        glist, olist = sp_train_genes[sp]
        n_g = len(glist)
        existing_sp = set(
            union_keys.filter(pl.col("species") == sp).select(["gene_a", "gene_b"]).iter_rows()
        )
        chosen: set[tuple[str, str]] = set()
        while len(chosen) < quota:
            need = max(int((quota - len(chosen)) * 1.25), 1024)
            ia = rng.integers(0, n_g, size=need)
            ib = rng.integers(0, n_g, size=need)
            for a_i, b_i in zip(ia.tolist(), ib.tolist()):
                if a_i == b_i:
                    continue
                if a_i > b_i:
                    a_i, b_i = b_i, a_i
                if olist[a_i] == olist[b_i]:
                    continue
                pair = (glist[a_i], glist[b_i])
                if pair not in existing_sp and pair not in chosen:
                    chosen.add(pair)
                    if len(chosen) >= quota:
                        break
        bg_counts[sp] = len(chosen)
        for ga, gb in sorted(chosen):
            bg_rows_sp.append(sp)
            bg_rows_ga.append(ga)
            bg_rows_gb.append(gb)

    bg_keys = pl.DataFrame(
        {"species": bg_rows_sp, "gene_a": bg_rows_ga, "gene_b": bg_rows_gb},
        schema={"species": pl.String, "gene_a": pl.String, "gene_b": pl.String},
    )
    all_keys = pl.concat([union_keys, bg_keys], how="vertical").unique()

    og_a_df = og_df.select(["species", pl.col("gene_id").alias("gene_a"), pl.col("og_id").alias("og_a"), pl.col("split").alias("split_a")])
    og_b_df = og_df.select(["species", pl.col("gene_id").alias("gene_b"), pl.col("og_id").alias("og_b"), pl.col("split").alias("split_b")])

    pu = (
        all_keys.join(og_a_df, on=["species", "gene_a"], how="left")
        .join(og_b_df, on=["species", "gene_b"], how="left")
        .join(slb_pairs, on=["species", "gene_a", "gene_b"], how="left")
        .join(paralog_pairs, on=["species", "gene_a", "gene_b"], how="left")
        .join(ppi_pairs, on=["species", "gene_a", "gene_b"], how="left")
        .join(cx_pairs, on=["species", "gene_a", "gene_b"], how="left")
        .with_columns([
            pl.col("in_slb").fill_null(False),
            (pl.col("_in_paralog_src").fill_null(False) | (pl.col("og_a") == pl.col("og_b"))).alias("is_paralog"),
            pl.col("in_ppi").fill_null(False),
            pl.col("in_complex").fill_null(False),
            pl.when((pl.col("split_a") == "train") & (pl.col("split_b") == "train"))
            .then(pl.lit("train"))
            .when((pl.col("split_a") == "val") & (pl.col("split_b") == "val"))
            .then(pl.lit("val"))
            .when((pl.col("split_a") == "test") & (pl.col("split_b") == "test"))
            .then(pl.lit("test"))
            .otherwise(pl.lit("cross"))
            .alias("pair_split"),
        ])
        .drop("_in_paralog_src")
        .select([
            "species",
            "gene_a",
            "gene_b",
            "og_a",
            "og_b",
            "split_a",
            "split_b",
            "pair_split",
            "in_slb",
            "is_paralog",
            "in_ppi",
            "in_complex",
        ])
        .sort(["species", "gene_a", "gene_b"])
    )

    assert int(pu["og_a"].null_count()) == 0 and int(pu["og_b"].null_count()) == 0, "Unmapped gene in pair_universe"
    assert int((pu["gene_a"] >= pu["gene_b"]).sum()) == 0, "Non-canonical ordering in pair_universe"

    stats = {
        "rows": pu.height,
        "in_slb": int(pu["in_slb"].sum()),
        "is_paralog": int(pu["is_paralog"].sum()),
        "in_ppi": int(pu["in_ppi"].sum()),
        "in_complex": int(pu["in_complex"].sum()),
        "random_bg_added": bg_keys.height,
        "random_bg_by_species": bg_counts,
        "pair_split_counts": pu.group_by("pair_split").len().sort("pair_split").to_dicts(),
    }
    return pu, stats


def build_spine() -> dict[str, Any]:
    """Build and write `genes.parquet`, `orthogroups.parquet`, `sl_screens.parquet`, `pair_universe.parquet`."""
    t_start = time.time()
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load canonical gene sources & verify conservation
    fg_df = pl.read_parquet(DATA_DIR / "features" / "genes.parquet").filter(pl.col("species").is_in(ALL_SPECIES))
    sf_df = pl.read_parquet(DATA_DIR / "slb" / "families.parquet").filter(pl.col("species").is_in(ALL_SPECIES))

    fg_nodes = set(zip(fg_df["species"].to_list(), fg_df["gene_id"].to_list()))
    sf_nodes = set(zip(sf_df["species"].to_list(), sf_df["gene"].to_list()))

    sl_screens, sl_stats = _build_sl_screens_table()
    pair_nodes: set[tuple[str, str]] = set()
    for col in ("gene_a", "gene_b"):
        pair_nodes.update(sl_screens.select(["species", col]).unique().iter_rows())

    all_nodes = fg_nodes | sf_nodes | pair_nodes
    print(
        f"[spine] Gene conservation: features/genes={len(fg_nodes)}, slb/families={len(sf_nodes)}, "
        f"slb/pairs={len(pair_nodes)}, union={len(all_nodes)} (slb_only={len(sf_nodes - fg_nodes)}, "
        f"pairs_outside_sf={len(pair_nodes - sf_nodes)})",
        flush=True,
    )

    # 2. Certified orthogroups
    slb_pairs_unique = sl_screens.select(["species", "gene_a", "gene_b"]).unique()
    og_df, og_stats = _certify_and_build_orthogroups(all_nodes, slb_pairs_unique)
    og_path = CORPUS_DIR / "orthogroups.parquet"
    og_df.write_parquet(og_path)
    print(f"[spine] Wrote {og_path} ({og_df.height} rows) | {og_stats}", flush=True)

    # 3. Canonical genes.parquet
    genes_df, gene_stats = _build_genes_table(og_df, fg_df)
    assert genes_df.height == len(all_nodes), "Gene spine conservation mismatch"
    genes_path = CORPUS_DIR / "genes.parquet"
    genes_df.write_parquet(genes_path)
    print(f"[spine] Wrote {genes_path} ({genes_df.height} rows) | {gene_stats}", flush=True)

    # 4. Unified SLB screens table
    sl_path = CORPUS_DIR / "sl_screens.parquet"
    sl_screens.write_parquet(sl_path)
    print(f"[spine] Wrote {sl_path} ({sl_screens.height} rows) | {sl_stats}", flush=True)

    # 5. Pair universe
    pu_df, pu_stats = _build_pair_universe_table(sl_screens, og_df)
    pu_path = CORPUS_DIR / "pair_universe.parquet"
    pu_df.write_parquet(pu_path)
    print(f"[spine] Wrote {pu_path} ({pu_df.height} rows) | {pu_stats}", flush=True)

    elapsed = round(time.time() - t_start, 2)
    summary = {
        "elapsed_s": elapsed,
        "genes": gene_stats,
        "orthogroups": og_stats,
        "sl_screens": sl_stats,
        "pair_universe": pu_stats,
    }
    print(f"[spine] Done in {elapsed}s", flush=True)
    return summary


if __name__ == "__main__":
    build_spine()
