"""Mechanical guards for the Principia v2 corpus boundary."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np
import torch

_FORBIDDEN_NAMES = frozenset({
    "biogrid_genetic", "braberg2013_pemap", "costanzo2021_cond_gi",
    "flybase_gene_gi", "guenole2013_cond_gi", "gdsc_combos", "gdsc_combos_genes",
    "drugcomb", "drugcomb_genes", "nci_almanac", "nci_almanac_genes",
    "adamson2016_pairs", "norman2019_pairs", "wessels2023_pairs", "holstege_doubles",
    "string_human", "human_gene_embeddings", "yeast_gene_embeddings",
    "conditional_sl_pairs", "evoatlas_pair_priors", "evo_ko", "evo_subgraphs",
    "combo_epistasis", "pert_epi", "pair_feat_cache",
    "tf_exemplar_mat", "tf_sapiens_mat", "x_univ", "x_spec", "domain_svd", "domain_rp",
})
_FORBIDDEN_TOKENS = (
    "harrier", "qwen", "medcpt", "genept", "textmining", "timescale=perturbation",
    "emb_epistasis_graph", "emb_fused", "emb_sga_epistasis", "emb_multiscale_profile",
    "multiscale_pairs", "multiscale_genes", "cross_timescale_pairs", "cross_timescale_genes",
)


def _assert_parts(value: str) -> None:
    parts = value.lower().replace("\\", "/").split("/")
    if any(
        _FORBIDDEN_NAMES.intersection(re.split(r"[.:#?]", part))
        or part.startswith(("text_", "gene_tabular"))
        or ("_pert" in part and part.startswith((
            "scfm_", "scgpt_", "transcriptformer_", "scconcept_", "scyeast_",
            "tahoe_x1_", "state_", "stack_", "genecompass_", "geneformer_", "nicheformer_", "bmfm_", "uce_",
        )))
        or any(token in part for token in _FORBIDDEN_TOKENS)
        for part in parts
    ) or any(
        (a, b) in {("release", "perturbation"), ("principia_corpus", "meta.json"), ("data", "screens")}
        for a, b in itertools.pairwise(parts)
    ):
        raise ValueError(f"Forbidden Principia v2 source: {value}")


# Raw measurement files that the full-data builder may read although their directory
# name is quarantined. holstege_doubles was blocked wholesale because v1 packed its
# double-deletion rows into an all-gene epistasis cache; its raw expression matrix holds
# single- and double-deletion transcriptomes (no interaction scores), and the builder keeps
# only rows whose every perturbed gene is split 0. The derived p-value layer stays blocked.
REBUILT_SPLIT0_SOURCES = frozenset({
    "outcomes/holstege_doubles/X.npy",
    "outcomes/holstege_doubles/obs.parquet",
    "outcomes/holstege_doubles/var.parquet",
})


def assert_path_allowed(path: str | Path, *, allow_domain_rp: bool = False,
                        allow_rebuilt: bool = False) -> None:
    """Reject quarantined source files, including symlink targets.

    allow_domain_rp admits the rebuilt split-zero domain_rp store shard (a bare
    modality name); the raw upstream parquet carries an extension and stays blocked.
    allow_rebuilt admits the raw files in REBUILT_SPLIT0_SOURCES for a split-0 rebuild."""
    if allow_domain_rp and Path(path).name == "domain_rp":
        return
    if allow_rebuilt and all("/".join(p.parts[-3:]) in REBUILT_SPLIT0_SOURCES
                             for p in (Path(path), Path(path).resolve())):
        return
    _assert_parts(str(path))
    _assert_parts(str(Path(path).resolve()))


def assert_train_orthogroups_only(
    gene_ids: np.ndarray | torch.Tensor,
    gene_split: np.ndarray | torch.Tensor,
) -> None:
    """Require split zero for every ID, without accepting negative padding or aliases."""
    if isinstance(gene_split, torch.Tensor):
        ids = torch.as_tensor(gene_ids, device=gene_split.device)
        if ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("Training gene IDs must be integers")
        valid = bool(((ids >= 0) & (ids < len(gene_split))).all())
        if valid and bool((gene_split[ids.long()] == 0).all()):
            return
    else:
        ids = gene_ids.detach().cpu().numpy() if isinstance(gene_ids, torch.Tensor) else np.asarray(gene_ids)
        if ids.dtype.kind not in "iu":
            raise ValueError("Training gene IDs must be integers")
        if np.all((ids >= 0) & (ids < len(gene_split))) and np.all(gene_split[ids] == 0):
            return
    raise ValueError("Training gene IDs must be in bounds and belong to split 0")
