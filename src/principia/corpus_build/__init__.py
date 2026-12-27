"""Canonical corpus builders for Principia on Calyx + flat Arrow/Parquet tables."""

from __future__ import annotations

from pathlib import Path

ALL_SPECIES: tuple[str, ...] = ("human", "scer", "spom", "bsub", "cele", "dmel", "mmus")
KO_MECHANISMS: tuple[str, ...] = ("CRISPR-KO", "CRISPR-Cas12a", "SGA", "E-MAP")
KD_MECHANISMS: tuple[str, ...] = ("CRISPRi", "RNAi", "RNAi x mutant")

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
CALYX_PYTHON_DIR = Path("/home/abiome/projects/calyx/python")
EVOATLAS_SITES_DIR = Path("/home/abiome/projects/evoatlas/dist/hf_release/tables/sites")

__all__ = [
    "ALL_SPECIES",
    "CALYX_PYTHON_DIR",
    "CORPUS_DIR",
    "DATA_DIR",
    "EVOATLAS_SITES_DIR",
    "KD_MECHANISMS",
    "KO_MECHANISMS",
    "REPO_ROOT",
]
