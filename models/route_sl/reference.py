"""Untreated references. SLB filters physical topology by benchmark context and gene coverage."""

import re
from collections import defaultdict
from functools import cache

import numpy as np
import polars as pl
from scipy import sparse

from sl.data import ALL_SPECIES, DATA_DIR

PROGRAMS = {
    "human": ("hsap_dev", "log1p_tpm"),
    "mmus": ("mmus_dev", "log1p_tpm"),
    "cele": ("cele_packer2019", "log1p_cpm"),
    "dmel": ("dmel_embryo_sc", "log1p_mean_all"),
    "scer": ("scer_isolates_svd", "svd"),
    "spom": ("spom_segregants_svd", "svd"),
    "bsub": ("bsub_growth", "signal"),
}


def table(name, species):
    path = DATA_DIR / f"features/{name}.parquet"
    return pl.scan_parquet(path).filter(pl.col("species") == species)


def manifest(species_set, law):
    """Reference paths for the given law, including donor graphs."""
    species = set(species_set)
    physical = law.binary or law.capture or law.transfer
    enabled = {
        "genes": True,
        "protein_abundance_paxdb": True,
        "gene_stability": True,
        "paralog_diamond": law.identity or law.reserve or law.isolation,
        "paralog_ensembl": law.wgd and species & {"human", "scer"},
        "conservation_phastcons": law.conservation,
        "uniprot_kw": law.keywords,
        "go_prop_clean": (law.compartment and species - {"human"}) or law.process,
        "ppi_biogrid_phys_v3": physical,
        "ppi_bioplex": physical and ("human" in species or law.transfer),
        "ppi_intact_v3": law.transfer,
        "ortho_pairs": law.transfer or law.process,
    }
    paths = [f"features/{k}.parquet" for k, use in enabled.items() if use]
    if law.correlation:
        paths.extend(f"features/expr_{PROGRAMS[sp][0]}.parquet" for sp in species)
    if "human" in species and law.x0:
        paths.extend(("x0_human.npz", "omics_human/CMP_model_list.csv"))
    return sorted(paths) if species else []


@cache
def genes(species):
    rows = table("genes", species).select("gene_id", "alias_of").collect()
    if not len(rows):
        raise ValueError(f"Unknown species {species}")
    roots = sorted(g for g, a in rows.iter_rows() if not a)
    index = {g: i for i, g in enumerate(roots)}
    index.update({g: index[a] for g, a in rows.iter_rows() if a})
    return index, len(roots), roots


def columns(species, names):
    """The last column stores the supply prior, never a gene identifier."""
    index, missing, _ = genes(species)
    return np.fromiter((index.get(g, missing) for g in names), dtype=np.int32)


def unique_genes(species, names):
    ids = columns(species, names)
    _, n, roots = genes(species)
    keep = {}
    for col, (g, i) in enumerate(zip(names, ids, strict=True)):
        if i < n and (i not in keep or g == roots[i]):
            keep[i] = col
    return np.array(list(keep), dtype=int), np.array(list(keep.values()), dtype=int)


def vector(species, name, col):
    df = table(name, species).select("gene_id", col).collect()
    ids, keep = unique_genes(species, df["gene_id"])
    values = df.to_series(1).to_numpy()[keep].astype(float)
    out = np.full((genes(species)[1] + 1, *values.shape[1:]), np.nan)
    out[ids] = values
    return out


@cache
def profile(species):
    name, col = PROGRAMS[species]
    x = vector(species, "expr_" + name, col)
    if col != "svd":
        x -= x.mean(1, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


@cache
def abundance(species):
    return vector(species, "protein_abundance_paxdb", "ppm")


@cache
def constraint(species):
    x = vector(species, "conservation_phastcons", "exon_mean")
    if not np.isfinite(x).any() or np.nanstd(x) == 0:
        return np.zeros_like(x)
    return np.nan_to_num((x - np.nanmedian(x)) / np.nanstd(x))


# The five mechanistic categories still include resistance, disease markers,
# growth/death and mutation phenotypes, and host-virus interaction.
# fmt: off
MECHANISTIC = (
    "Biological process", "Molecular function", "Cellular component", "Domain", "Ligand",
)
EXCLUDED = (
    "KW-0046", "KW-0053", "KW-0059", "KW-0079", "KW-0085", "KW-0086", "KW-0105",
    "KW-0155", "KW-0196", "KW-0204", "KW-0286", "KW-0295", "KW-0302", "KW-0338",
    "KW-0341", "KW-0359", "KW-0382", "KW-0487", "KW-0497", "KW-0515", "KW-0552",
    "KW-0562", "KW-0581", "KW-0635", "KW-0640", "KW-0666", "KW-0709", "KW-0713",
    "KW-0825", "KW-0843", "KW-0844", "KW-0919", "KW-0945", "KW-0978", "KW-1009",
    "KW-1183", "KW-1210",
)
# fmt: on


def ic_matrix(species, gene_ids, term_ids):
    n = genes(species)[1]
    ids = columns(species, gene_ids)
    valid = ids < n
    if not valid.any():
        return sparse.csr_matrix((n + 1, 0))
    terms, code = np.unique(term_ids.to_numpy()[valid], return_inverse=True)
    x = sparse.csr_matrix(
        (np.ones(len(code)), (ids[valid], code)), shape=(n + 1, len(terms))
    )
    x.data.fill(1)
    size = np.count_nonzero(np.diff(x.indptr))
    if size > 1:
        x.data = np.log(size / x.sum(0).A1[x.indices]) / np.log(size)
    else:
        x.data.fill(0)
    return x


@cache
def annotations(species, name):
    if name == "uniprot_kw":
        keep = pl.col("category").is_in(MECHANISTIC) & ~pl.col("term").is_in(EXCLUDED)
    else:
        # Experimental GO collapses IPI with IDA/HDA. Exclude human before
        # computing frequencies, and never project these terms via orthologs.
        keep = (pl.col("aspect") == "C") & (pl.col("ev") == 2)
        keep &= pl.col("species") != "human"
    df = table(name, species).filter(keep).select("gene_id", "term").collect()
    return ic_matrix(species, df["gene_id"], df["term"])


@cache
def process_terms(species):
    # Orthology-projected nonhuman experimental GO-P (never human ev=0/1/2).
    # Upstream ev=2 merges IDA/HDA with IPI; nonhuman avoids human BioPlex.
    frames = []
    keep = (pl.col("aspect") == "P") & (pl.col("ev") == 2)
    if species != "human":
        frames.append(
            table("go_prop_clean", species)
            .filter(keep)
            .select("gene_id", "term")
            .collect()
        )
    for source in ALL_SPECIES:
        if source in (species, "human"):
            continue
        a, b = sorted((species, source))
        o = (
            orthologs()
            .filter(species_a=a, species_b=b)
            .select(
                pl.col("gene_a" if species == a else "gene_b").alias("gene_id"),
                pl.col("gene_b" if species == a else "gene_a").alias("src_gene"),
            )
        )
        g = (
            table("go_prop_clean", source)
            .filter(keep)
            .select(pl.col("gene_id").alias("src_gene"), "term")
            .collect()
        )
        frames.append(o.join(g, on="src_gene").select("gene_id", "term"))
    df = pl.concat(frames).unique() if frames else pl.DataFrame()
    if not len(df):
        return sparse.csr_matrix((genes(species)[1] + 1, 0))
    return ic_matrix(species, df["gene_id"], df["term"])


def shared_ic(species, name, i, j):
    """Normalized information of the rarest shared annotation."""
    x = annotations(species, name)
    out = np.zeros(len(i))
    if not x.nnz:
        return out
    for start in range(0, len(i), 32768):
        s = slice(start, start + 32768)
        out[s] = x[i[s]].minimum(x[j[s]]).max(axis=1).toarray().ravel()
    return out


def process_lin(species, i, j):
    """Lin similarity of the rarest shared projected nonhuman GO-P term."""
    x = process_terms(species)
    out = np.zeros(len(i))
    if not x.nnz:
        return out
    row_max = x.max(axis=1).toarray().ravel()
    for start in range(0, len(i), 32768):
        s = slice(start, start + 32768)
        ii, jj = i[s], j[s]
        shared = x[ii].minimum(x[jj]).max(axis=1).toarray().ravel()
        denom = row_max[ii] + row_max[jj]
        out[s] = np.divide(
            2 * shared, denom, out=np.zeros_like(shared), where=denom > 0
        )
    return out


PRIMARY_CELLS = ("bcell", "nk", "monocyte", "hepatocyte")
HALF_LIVES = {
    "human": ["prot_hl_mathieson2018_" + t for t in PRIMARY_CELLS],
    "mmus": ["prot_hl_mathieson2018_neuron", "prot_hl_schwanhausser2011"],
    "scer": ["prot_hl_martinperez2017"],
}


@cache
def turnover(species):
    if species not in HALF_LIVES:
        return np.full(genes(species)[1] + 1, np.nan)
    hours = pl.concat_list(HALF_LIVES[species]).list.median()
    return vector(species, "gene_stability", hours)


def edges(species, frame, value=1.0):
    n = genes(species)[1] + 1
    df = frame.select("gene_a", "gene_b", value).collect()
    i, j = (columns(species, df[g]) for g in ("gene_a", "gene_b"))
    ok = (i < n - 1) & (j < n - 1) & (i != j)
    # Aliases can create duplicate edges. Keep the strongest, not their sum.
    key, inv = np.unique(
        np.minimum(i, j)[ok].astype(np.int64) * n + np.maximum(i, j)[ok],
        return_inverse=True,
    )
    w = np.zeros(len(key))
    np.maximum.at(w, inv, df.to_series(2).to_numpy()[ok])
    a = sparse.csr_matrix((w, divmod(key, n)), shape=(n, n))
    return a + a.T


def normalize(a):
    """Symmetric degree normalization, also for bipartite orthology."""

    def scale(d):
        return sparse.diags(1 / np.sqrt(np.where(d > 0, d, 1)))

    return (scale(a.sum(1).A1) @ a @ scale(a.sum(0).A1)).tocsr()


@cache
def orthologs():
    path = DATA_DIR / "features/ortho_pairs.parquet"
    cols = ["species_a", "species_b", "gene_a", "gene_b"]
    return pl.scan_parquet(path).filter(pl.col("n_methods") >= 2).select(cols).collect()


def transfer(target):
    n = genes(target)[1] + 1
    projected = sparse.csr_matrix((n, n))
    for source in ALL_SPECIES:
        if source == target:
            continue
        a, b = sorted((target, source))
        df = orthologs().filter(species_a=a, species_b=b)
        i = columns(target, df["gene_a" if target == a else "gene_b"])
        j = columns(source, df["gene_b" if target == a else "gene_a"])
        m = genes(source)[1] + 1
        ok = (i < n - 1) & (j < m - 1)
        o = sparse.csr_matrix((np.ones(ok.sum()), (i[ok], j[ok])), shape=(n, m))
        o.data.fill(1)
        o = normalize(o)
        donor = graph(source, "union")
        projected += o @ donor @ o.T
    projected.setdiag(0)
    projected.eliminate_zeros()
    return projected


@cache
def graph(species, kind):
    if kind == "identity":
        return edges(species, table("paralog_diamond", species), pl.col("ident_global"))
    if kind == "isolated":
        hits = table("paralog_diamond", species).filter(pl.col("evalue") <= 1e-30)
        a = edges(species, hits)
        single = np.diff(a.indptr) == 1
        return a.multiply(single[:, None]).multiply(single).tocsr()
    if kind == "wgd":
        strict = (
            pl.col("ohnolog_level") == 3 if species == "human" else pl.col("wgd_pair")
        )
        return edges(species, table("paralog_ensembl", species).filter(strict))
    if kind == "bioplex":
        return edges(species, table("ppi_bioplex", species))
    if kind != "transfer":
        bg = table("ppi_biogrid_phys_v3", species)
    if kind == "binary":
        a = edges(species, bg.filter(pl.col("n_binary") > 0))
    elif kind == "capture":
        capture = pl.col("systems").str.contains("Affinity Capture-MS", literal=True)
        a = edges(species, bg.filter(capture))
    elif kind == "union":
        intact = table("ppi_intact_v3", species)
        a = edges(species, bg).maximum(edges(species, intact))
    elif kind == "transfer":
        a = transfer(species)
    else:
        raise ValueError(f"Unknown graph {kind}")
    if species == "human":
        # Projection can reintroduce a masked edge. Clean both donor and
        # target graphs before their weights enter any path normalization.
        a = a - a.multiply(graph(species, "bioplex"))
    return a


def key(name):
    return re.sub("[^A-Z0-9]", "", name.upper())


@cache
def panel():
    with np.load(DATA_DIR / "x0_human.npz") as f:
        ids, keep = unique_genes("human", f["expression_genes"])
        x = f["expression_values"][:, keep].astype(float)
        lookup = {c: i for i, c in enumerate(f["ids"]) if np.isfinite(x[i]).any()}
    x = np.exp2(x) - 1
    names = defaultdict(set)
    cols = ["model_name", "BROAD_ID", "synonyms"]
    path = DATA_DIR / "omics_human/CMP_model_list.csv"
    cmp = pl.read_csv(path, columns=cols, infer_schema=False)
    for name, broad, syn in cmp.select(cols).iter_rows():
        for ach in (broad or "").split(";"):
            if ach.strip() not in lookup:
                continue
            i = lookup[ach.strip()]
            for alias in (name, *(syn or "").split(";")):
                if alias and key(alias):
                    names[key(alias)].add(i)
    lookup.update({k: next(iter(v)) for k, v in names.items() if len(v) == 1})
    return x, ids, lookup


def supply(species, contexts, law):
    values = abundance(species)
    base = np.where(np.isfinite(values), values, np.nanmedian(values))
    out = np.tile(base, (len(contexts), 1))
    unmapped, missing = [], np.zeros(out.shape, dtype=bool)
    if species == "human" and law.x0:
        x, ids, lookup = panel()
        mean = np.nansum(x, axis=0) / np.maximum(1, np.isfinite(x).sum(0))
        for i, c in enumerate(contexts):
            name, _, ach = c.partition("|")
            if ach.startswith("ACH-"):
                name = ach
            row = lookup.get(name if name.startswith("ACH-") else key(name))
            if row is None:
                unmapped.append(c)
                continue
            missing[i] = True
            missing[i, ids] = ~np.isfinite(x[row])
            out[i, ids[x[row] == 0]] = 0
            ok = np.isfinite(x[row]) & (mean > 0)
            out[i, ids[ok]] *= x[row, ok] / mean[ok]
    return base, out, unmapped, missing
