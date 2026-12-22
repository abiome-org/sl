"""RouteSL v6: unsigned interaction propensity under joint synthesis loss.

No parameters are fitted and no perturbation outcomes enter inference, though
model design was guided by validation ablations (and GO-P Lin vs cosine was
compared on test alongside validation) and uses curated annotations and
untreated expression references alongside sequence and topology data.
Output is unsigned (I >= 0); on SLB validation, 84.5% of rows sit at the unit
background (A=B=1, R=2), and annotation/isolation weights are context-static
(Context discrimination comes from x0 supply, not a new switching mechanism).
"""

import warnings
from dataclasses import dataclass, fields

import numpy as np
import polars as pl

from sl.data import KD_MECHANISMS, KO_MECHANISMS

from . import reference as refs


@dataclass(frozen=True)
class Perturbation:
    """Remaining synthesis fractions; infinite exposure is steady state."""

    u_a: float = 0.0
    u_b: float = 0.0
    hours: float = np.inf

    def __post_init__(self):
        if not (0 <= self.u_a <= 1 and 0 <= self.u_b <= 1 and self.hours >= 0):
            raise ValueError("Expected fractions in [0,1] and nonnegative time")


DEFAULT_KD = Perturbation(0.2, 0.2)
CHANNELS = ("binary", "capture", "transfer")


@dataclass(frozen=True)
class Law:
    binary: bool = True
    capture: bool = True
    transfer: bool = True
    identity: bool = True
    correlation: bool = True
    conservation: bool = True
    compartment: bool = True
    process: bool = True
    keywords: bool = True
    wgd: bool = True
    isolation: bool = True
    reserve: bool = True
    x0: bool = True


def paths(adj, i, j, *, capture=False):
    """Simple three-edge bridges, or all four-step capture walks."""
    w = refs.normalize(adj)
    left, right = np.minimum(i, j), np.maximum(i, j)
    mass = np.zeros(len(i))
    if capture:
        # Capture neighborhoods are dense after two hops; exclude isolated
        # intermediates and contract only the requested pairs of rows.
        nodes, inv = np.unique(np.r_[left, right], return_inverse=True)
        l, r = np.split(inv, 2)
        two = (w[nodes] @ w[:, np.diff(w.indptr) > 0]).toarray()
        for k in range(0, len(i), 256):
            s = slice(k, k + 256)
            mass[s] = np.einsum("ij,ij->i", two[l[s]], two[r[s]])
        return mass
    unique, inv = np.unique(left, return_inverse=True)
    for start in range(0, len(unique), 128):
        a = unique[start : start + 128]
        ix = np.flatnonzero((inv >= start) & (inv < start + len(a)))
        two = (w[a] @ w).toarray()
        for k in range(0, len(ix), 2048):
            rows = ix[k : k + 2048]
            end = w[right[rows]].tocoo()
            path = two[inv[rows[end.row]] - start, end.col]
            mass[rows] = np.bincount(end.row, path * end.data, minlength=len(rows))
    # Subtract i-j-y-j and i-x-i-j, counting i-j-i-j only once.
    d = w.power(2).sum(1).A1
    edge = w[left, right].A1
    return np.maximum(0, mass - edge * (d[left] + d[right] - edge**2))


def opportunity(sp, i, j, law):
    """Expected shared route mass per pair, before a perturbation."""
    n = refs.genes(sp)[1]
    identity = refs.graph(sp, "identity")[i, j].A1 if law.identity else np.zeros(len(i))
    # Disabling a channel renormalizes the mean over the remaining channels;
    # disabling all three retains only the 1/n baseline proximity prior.
    channels = [c for c in CHANNELS if getattr(law, c)]
    path = sum(paths(refs.graph(sp, c), i, j, capture=c == "capture") for c in channels)
    path /= max(1, len(channels))
    proximity = path + (1 - path) / n
    if law.correlation:
        corr = np.zeros(len(i))
        x = refs.profile(sp)
        for s in range(0, len(i), 8192):
            sl = slice(s, s + 8192)
            corr[sl] = (x[i[sl]] * x[j[sl]]).sum(1)
        gate = (1 + corr.clip(-1, 1)) / 2
    else:
        gate = 1.0
    use_wgd = law.wgd and sp in ("human", "scer")
    factor = 1 + refs.graph(sp, "wgd")[i, j].A1 if use_wgd else 1
    if law.conservation:
        c = refs.constraint(sp)
        factor *= np.exp(-np.tanh(abs(c[i] - c[j])))
    weight = factor * (identity + (1 - identity) * proximity * gate)
    if law.keywords:
        weight *= 1 + refs.shared_ic(sp, "uniprot_kw", i, j)
    if law.compartment and sp != "human":
        weight *= 1 + refs.shared_ic(sp, "go_prop_clean", i, j)
    if law.process:
        weight *= 1 + (1 - identity) * refs.process_lin(sp, i, j)
    if law.isolation:
        weight *= 1 + refs.graph(sp, "isolated")[i, j].A1
    return identity, weight


def interaction(r, a, b, u, v):
    """log[Z(u,1) Z(1,v) / (Z(1,1) Z(u,v))], Z = r + ua + vb."""
    return np.log1p(
        (1 - u) * (1 - v) * (a * b) / ((r + (a + b)) * (r + (u * a + v * b)))
    )


@dataclass(frozen=True)
class Routes:
    weight: np.ndarray
    r: np.ndarray
    a: np.ndarray
    b: np.ndarray
    ha: np.ndarray
    hb: np.ndarray

    def predict(self, intervention: Perturbation) -> np.ndarray:
        u = remaining(intervention.u_a, intervention.hours, self.ha)
        v = remaining(intervention.u_b, intervention.hours, self.hb)
        return self.weight * interaction(self.r, self.a, self.b, u, v)

    def benchmark(self, modes: pl.Series, kd: Perturbation = DEFAULT_KD) -> np.ndarray:
        """Supply modes in the same positional order as the prepared query rows."""
        if len(modes) != len(self.a):
            raise ValueError("Expected one mechanism per queried pair")
        if len(modes) == 0:
            return np.empty(0, dtype=float)
        if modes.null_count() or not modes.is_in(KO_MECHANISMS + KD_MECHANISMS).all():
            raise ValueError("Unknown or null mechanism; specify an intervention")
        if kd.u_a != kd.u_b:
            raise ValueError("Use predict for oriented doses")
        is_kd = modes.is_in(KD_MECHANISMS).to_numpy()
        u = remaining(kd.u_a, kd.hours, self.ha, is_kd)
        v = remaining(kd.u_b, kd.hours, self.hb, is_kd)
        value = interaction(self.r, self.a, self.b, u, v)
        # SLB sorts endpoints, so RNAi versus mutant orientation is unobserved.
        mixed = (modes == "RNAi x mutant").to_numpy()
        if mixed.any():
            a, b, r = self.a[mixed], self.b[mixed], self.r[mixed]
            value[mixed] = (
                interaction(r, a, b, u[mixed], 0) + interaction(r, a, b, 0, v[mixed])
            ) / 2
        return self.weight * value


def remaining(u, hours, half, active=True):
    if np.isfinite(hours):
        if np.any(active & np.isnan(half)):
            median = np.nanmedian(refs.turnover("human"))
            warnings.warn(f"No species half-lives; using human median ({median:.3f} h)")
            half = np.where(np.isnan(half), median, half)
        u = u + (1 - u) * np.exp2(-hours / half)
    return np.where(active, u, 0.0)


def _routes(q, sp, law, diagnostics):
    n = refs.genes(sp)[1]
    left, right = q["gene_a"], q["gene_b"]
    i, j = refs.columns(sp, left), refs.columns(sp, right)
    # Different unmapped symbols share the prior column, not an identity.
    if ((i == j) & (i < n)).any() or (left == right).any():
        raise ValueError("A route requires distinct canonical genes")
    keys, inv = np.unique(
        np.minimum(i, j).astype(np.int64) * (n + 1) + np.maximum(i, j),
        return_inverse=True,
    )
    identity, weight = opportunity(sp, *divmod(keys, n + 1), law)
    identity = identity[inv]
    labels = q["context"].fill_null("").to_numpy()
    contexts, rows = np.unique(labels, return_inverse=True)
    base, supply, unmapped, missing = refs.supply(sp, contexts, law)
    shared = (base[i] + base[j]) / 2

    def ratio(x, unit):
        return np.divide(x, unit, out=np.zeros(len(q)), where=unit > 0)

    # Private sequence uses its own native unit, conserved sequence the pair's unit.
    ua, ub = ((1 - identity) * base[k] + identity * shared for k in (i, j))
    a, b = ratio(supply[rows, i], ua), ratio(supply[rows, j], ub)
    # Freeze one untreated pair-equivalent of background across all four worlds.
    r = a + b
    if law.reserve:
        hom = refs.graph(sp, "identity")
        common = hom[i].multiply(hom[j]).tocoo()
        mass = common.data * supply[rows[common.row], common.col]
        r += ratio(np.bincount(common.row, mass, minlength=len(q)), shared)
    half = refs.turnover(sp)
    proxy = not np.isfinite(half).any()
    if diagnostics is not None:
        values = refs.abundance(sp)
        diagnostics[sp] = {
            "rows": len(q),
            "unknown": int(((i == n) | (j == n)).sum()),
            "symbols": sorted((set(left) | set(right)) - refs.genes(sp)[0].keys()),
            "imputed": int((~np.isfinite(values[i]) | ~np.isfinite(values[j])).sum()),
            "turnover_imputed": int((~(half[i] > 0) | ~(half[j] > 0)).sum()),
            "turnover_species_proxy": "human" if proxy else None,
            "unmapped": unmapped,
            "unmapped_rows": int(np.isin(labels, unmapped).sum()),
            "mapped_missing_expr": int((missing[rows, i] | missing[rows, j]).sum()),
            "zero_supply": int(((a == 0) | (b == 0)).sum()),
            "unit_background": int(((a == 1) & (b == 1) & (r == 2)).sum()),
        }
    if not proxy:
        half = np.where(half > 0, half, np.nanmedian(half))
    return Routes(weight[inv], np.where(r > 0, r, 1), a, b, half[i], half[j])


def prepare(
    query: pl.DataFrame, *, diagnostics: dict | None = None, **options
) -> Routes:
    """Prepare untreated supplies and topology once for arbitrary interventions."""
    law = Law(**options)
    required = ("gene_a", "gene_b", "species")
    if not {*required, "context"} <= set(query.columns):
        raise ValueError("Expected species, gene_a, gene_b and context")
    query = query.select(*required, "context").with_row_index()
    if query.height and any((query[c].fill_null("") == "").any() for c in required):
        raise ValueError("Genes and species are required")
    result = Routes(*(np.empty(len(query)) for _ in fields(Routes)))
    for (sp,), part in query.partition_by("species", as_dict=True).items():
        routes = _routes(part, sp, law, diagnostics)
        rows = part["index"].to_numpy()
        for f in fields(Routes):
            getattr(result, f.name)[rows] = getattr(routes, f.name)
    return result


def score(
    query: pl.DataFrame, intervention: Perturbation | None = None, **options
) -> np.ndarray:
    """Explicit synthesis fractions override SLB modes."""
    if intervention is None and "mechanism" not in query.columns:
        raise ValueError("Supply a perturbation or one mechanism per pair")
    routes = prepare(query, **options)
    if intervention is None:
        return routes.benchmark(query["mechanism"])
    return routes.predict(intervention)
