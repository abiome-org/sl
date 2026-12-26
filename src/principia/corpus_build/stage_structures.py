#!/usr/bin/env python3
"""Stage full 7-species AFDB v6 proteomes and RCSB multi-chain PDB biological assemblies.

Produces:
  - data/corpus/_structures/afdb/<species>/AF-*-model_v*.pdb.gz
  - data/corpus/_structures/pdb_complexes/<pdb_id>.{pdb1,pdb}.gz
  - data/corpus/structures_manifest.parquet
  - data/corpus/pdb_complex_chains.parquet
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import gzip
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any

import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path("/home/abiome/projects/sl")
CORPUS_DIR = PROJECT_ROOT / "data/corpus"
STRUCT_DIR = CORPUS_DIR / "_structures"
AFDB_DIR = STRUCT_DIR / "afdb"
PDB_DIR = STRUCT_DIR / "pdb_complexes"
META_DIR = STRUCT_DIR / "_meta"
TMP_TAR_DIR = STRUCT_DIR / "_tmp_tars"

MANIFEST_PATH = CORPUS_DIR / "structures_manifest.parquet"
PDB_CHAINS_PATH = CORPUS_DIR / "pdb_complex_chains.parquet"

SITES_DIR = Path("/home/abiome/projects/evoatlas/dist/hf_release/tables/sites")

AFDB_FTP_LATEST = "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/"
AFDB_FILE_URL = "https://alphafold.ebi.ac.uk/files/AF-{uniprot}-F1-model_v6.pdb"
AFDB_API_URL = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"
SIFTS_URL = "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz"
RESOLU_URL = "https://ftp.ebi.ac.uk/pub/databases/pdb/derived_data/index/resolu.idx"
RCSB_DOWNLOAD = "https://files.rcsb.org/download"

USER_AGENT = "Principia-Structure-Stager/1.0 (Mozilla/5.0)"

SPECIES_PROTEOMES: dict[str, str] = {
    "human": "UP000005640",
    "scer": "UP000002311",
    "spom": "UP000002485",
    "bsub": "UP000001570",
    "cele": "UP000001940",
    "dmel": "UP000000803",
    "mmus": "UP000000589",
}

SPECIES_PRIORITY: dict[str, int] = {
    "human": 0,
    "scer": 1,
    "spom": 2,
    "bsub": 3,
    "mmus": 4,
    "dmel": 5,
    "cele": 6,
}

WATER_RESNAMES = frozenset({"HOH", "WAT", "DOD", "H2O"})
AFDB_FILENAME_RE = re.compile(r"^(AF-([A-Za-z0-9]+)-F(\d+)-model_v(\d+))\.pdb\.gz$")


def _make_session(pool_maxsize: int = 64, retries: int = 4) -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    retry = Retry(
        total=retries,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=pool_maxsize, pool_maxsize=pool_maxsize)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Canonical Gene <-> UniProt Mapping
# ---------------------------------------------------------------------------


def build_gene_uniprot_map() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Map canonical SLB genes to primary UniProt accessions across all 7 species.

    Returns:
      g2u: (species, gene_id, uniprot) with 1 primary UniProt per (species, gene_id)
      u2g: (species, uniprot, gene_id, in_slb) with 1 canonical SLB-prioritized gene_id per (species, uniprot)
    """
    saf = (
        pl.read_parquet(PROJECT_ROOT / "data/features/structure_af.parquet")
        .select("species", "gene_id", "uniprot")
        .drop_nulls()
        .unique()
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("prio"))
    )

    im = pl.read_parquet(PROJECT_ROOT / "data/features/id_map.parquet")
    im_up = (
        im.filter(pl.col("term").str.starts_with("uniprot:"))
        .select("species", "gene_id", pl.col("term").str.slice(8).alias("uniprot"))
        .drop_nulls()
        .unique()
        .with_columns(pl.lit(2, dtype=pl.Int8).alias("prio"))
    )

    sites_human = (
        pl.scan_parquet(SITES_DIR / "human.parquet")
        .select("uniprot_accession", "symbol")
        .drop_nulls()
        .unique()
        .collect()
    )
    m3 = sites_human.select(
        pl.lit("human").alias("species"),
        pl.col("symbol").alias("gene_id"),
        pl.col("uniprot_accession").alias("uniprot"),
        pl.lit(3, dtype=pl.Int8).alias("prio"),
    )
    im_sym = (
        im.filter((pl.col("species") == "human") & pl.col("term").str.starts_with("symbol:"))
        .select("species", "gene_id", pl.col("term").str.slice(7).alias("symbol"))
        .unique()
    )
    m4 = (
        im_sym.join(sites_human, on="symbol", how="inner")
        .select(
            "species",
            "gene_id",
            pl.col("uniprot_accession").alias("uniprot"),
            pl.lit(4, dtype=pl.Int8).alias("prio"),
        )
    )

    g2u = (
        pl.concat([saf, im_up, m3, m4])
        .filter(pl.col("species").is_in(list(SPECIES_PROTEOMES.keys())))
        .sort(["prio", "uniprot"])
        .unique(subset=["species", "gene_id"], keep="first")
        .select("species", "gene_id", "uniprot")
        .sort(["species", "gene_id"])
    )

    slb_scans = []
    for p in glob.glob(str(PROJECT_ROOT / "data/slb/pairs_*.parquet")):
        lf = pl.scan_parquet(p)
        slb_scans.append(lf.select("species", pl.col("gene_a").alias("gene_id")))
        slb_scans.append(lf.select("species", pl.col("gene_b").alias("gene_id")))
    slb_scans.append(
        pl.scan_parquet(PROJECT_ROOT / "data/slb/families.parquet").select("species", pl.col("gene").alias("gene_id"))
    )
    slb_scans.append(
        pl.scan_parquet(PROJECT_ROOT / "data/slb/single_fitness.parquet").select("species", pl.col("gene").alias("gene_id"))
    )
    slb_genes = pl.concat(slb_scans).unique().collect().with_columns(pl.lit(1, dtype=pl.Int8).alias("in_slb"))

    u2g = (
        g2u.join(slb_genes, on=["species", "gene_id"], how="left")
        .with_columns(pl.col("in_slb").fill_null(0))
        .sort(["in_slb", "gene_id"], descending=[True, False])
        .unique(subset=["species", "uniprot"], keep="first")
        .select("species", "uniprot", "gene_id", "in_slb")
        .sort(["species", "uniprot"])
    )
    return g2u, u2g


# ---------------------------------------------------------------------------
# 2. Parallel HTTP-Range EBI Downloader & AFDB v6 Proteome Staging
# ---------------------------------------------------------------------------


def download_ebi_tar_parallel(
    url: str,
    dest_path: Path,
    n_workers: int = 28,
    chunk_size: int = 4 * 1024 * 1024,
) -> Path:
    """Download an EBI FTP tarball using staggered parallel HTTP Range requests."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(".tar.part")

    # Probe exact content-length via HEAD (with retry)
    total_size = 0
    for attempt in range(6):
        try:
            r = requests.head(url, headers={"User-Agent": USER_AGENT}, allow_redirects=True, timeout=30)
            r.raise_for_status()
            total_size = int(r.headers["content-length"])
            break
        except Exception as exc:
            if attempt == 5:
                raise RuntimeError(f"HEAD failed for {url}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))

    if dest_path.exists() and dest_path.stat().st_size == total_size:
        _log(f"  [DL] {dest_path.name} already complete ({total_size / 1e6:.1f} MB)")
        return dest_path

    fd = os.open(str(part_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(fd, total_size)

    work_q: queue.Queue[tuple[int, int] | None] = queue.Queue()
    n_chunks = 0
    for start in range(0, total_size, chunk_size):
        end = min(start + chunk_size - 1, total_size - 1)
        work_q.put((start, end))
        n_chunks += 1
    actual_workers = min(n_workers, n_chunks)
    for _ in range(actual_workers):
        work_q.put(None)

    errors: list[Exception] = []
    lock = threading.Lock()
    bytes_done = [0]
    t0 = time.monotonic()
    last_log = [t0]

    def worker(wid: int) -> None:
        # Stagger initial connection burst to respect EBI SYN rate limit
        time.sleep(wid * 0.05)
        sess = _make_session(pool_maxsize=4, retries=0)
        try:
            while True:
                item = work_q.get()
                if item is None:
                    return
                with lock:
                    if errors:
                        return
                start, end = item
                expected = end - start + 1
                ok = False
                last_exc: Exception | None = None
                for attempt in range(10):
                    try:
                        with sess.get(
                            url,
                            headers={"Range": f"bytes={start}-{end}"},
                            stream=True,
                            timeout=(20, 45),
                        ) as resp:
                            if resp.status_code not in (200, 206):
                                raise RuntimeError(f"HTTP {resp.status_code}")
                            buf = bytearray()
                            for piece in resp.iter_content(chunk_size=131072):
                                if piece:
                                    buf.extend(piece)
                            if len(buf) != expected:
                                raise RuntimeError(f"Short read {len(buf)} != {expected}")
                            os.pwrite(fd, buf, start)
                            with lock:
                                bytes_done[0] += expected
                                now = time.monotonic()
                                if now - last_log[0] >= 20.0:
                                    pct = 100.0 * bytes_done[0] / total_size
                                    mbps = bytes_done[0] / 1e6 / max(now - t0, 0.01)
                                    _log(
                                        f"  [DL] {dest_path.name}: {bytes_done[0] / 1e6:.0f}/{total_size / 1e6:.0f} MB "
                                        f"({pct:.1f}%) @ {mbps:.1f} MB/s"
                                    )
                                    last_log[0] = now
                            ok = True
                            break
                    except Exception as exc:
                        last_exc = exc
                        time.sleep(min(0.5 * (1.6 ** attempt), 8.0))
                if not ok:
                    with lock:
                        errors.append(RuntimeError(f"Chunk {start}-{end} failed: {last_exc}"))
                    return
        finally:
            sess.close()

    threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(actual_workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    os.close(fd)
    if errors:
        part_path.unlink(missing_ok=True)
        raise errors[0]

    os.replace(part_path, dest_path)
    dt = time.monotonic() - t0
    _log(f"  [DL] {dest_path.name}: {total_size / 1e6:.1f} MB in {dt:.1f}s ({total_size / 1e6 / max(dt, 0.01):.1f} MB/s)")
    return dest_path


def discover_afdb_tarballs(sess: requests.Session) -> tuple[dict[str, str], str | None]:
    """Fetch EBI AFDB latest/ directory listing and match our 7 proteome IDs + swissprot_pdb."""
    r = sess.get(AFDB_FTP_LATEST, timeout=30)
    r.raise_for_status()
    html = r.text
    found: dict[str, str] = {}
    for species, up_id in SPECIES_PROTEOMES.items():
        m = re.search(rf'href="({up_id}_[^"]+_v\d+\.tar)"', html)
        if m:
            found[species] = m.group(1)
    m_sp = re.search(r'href="(swissprot_pdb_v\d+\.tar)"', html)
    sp_tar = m_sp.group(1) if m_sp else None
    return found, sp_tar


def _stage_proteome_tarball(species: str, tar_name: str, dl_workers: int = 28) -> int:
    sp_dir = AFDB_DIR / species
    sp_dir.mkdir(parents=True, exist_ok=True)
    done_marker = sp_dir / f".extracted_{tar_name}.done"
    if done_marker.exists():
        n_existing = sum(1 for f in os.scandir(sp_dir) if f.name.endswith(".pdb.gz"))
        if n_existing > 0:
            _log(f"AFDB [{species}]: cached ({n_existing} .pdb.gz files)")
            return n_existing

    tar_path = TMP_TAR_DIR / tar_name
    _log(f"AFDB [{species}]: fetching {tar_name} via {dl_workers} parallel HTTPS Range streams ...")
    download_ebi_tar_parallel(AFDB_FTP_LATEST + tar_name, tar_path, n_workers=dl_workers)

    t1 = time.monotonic()
    subprocess.run(
        ["tar", "-xf", str(tar_path), "-C", str(sp_dir), "--wildcards", "*-model_v*.pdb.gz"],
        check=True,
    )
    n_files = sum(1 for f in os.scandir(sp_dir) if f.name.endswith(".pdb.gz"))
    if n_files == 0:
        raise RuntimeError(f"Zero *.pdb.gz files extracted from {tar_name}")

    done_marker.write_text(f"{tar_name}\t{n_files}\n")
    tar_path.unlink(missing_ok=True)
    _log(f"AFDB [{species}]: extracted {n_files} .pdb.gz files in {time.monotonic() - t1:.1f}s (tarball deleted)")
    return n_files


def _extract_targets_from_swissprot_tar(
    sp_tar_name: str,
    target_by_acc: dict[str, list[str]],  # uniprot -> list of species dirs needing it
    dl_workers: int = 28,
) -> int:
    """Download swissprot_pdb_v6.tar once, extract only targeted UniProt .pdb.gz files, delete tar."""
    if not target_by_acc:
        return 0
    for sp_list in target_by_acc.values():
        for sp in sp_list:
            (AFDB_DIR / sp).mkdir(parents=True, exist_ok=True)

    tar_path = TMP_TAR_DIR / sp_tar_name
    _log(
        f"AFDB [swissprot]: fetching {sp_tar_name} to extract {len(target_by_acc)} targeted proteins "
        f"(bsub + cross-species backfill) ..."
    )
    download_ebi_tar_parallel(AFDB_FTP_LATEST + sp_tar_name, tar_path, n_workers=dl_workers)

    t0 = time.monotonic()
    extracted_accs: set[str] = set()
    n_written = 0
    try:
        with tarfile.open(tar_path, mode="r:") as tf:
            for member in tf:
                base = os.path.basename(member.name)
                m = AFDB_FILENAME_RE.match(base)
                if not m:
                    continue
                acc = m.group(2)
                sp_list = target_by_acc.get(acc)
                if not sp_list:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw_gz = fobj.read()
                for sp in sp_list:
                    out_path = AFDB_DIR / sp / base
                    tmp_path = AFDB_DIR / sp / f".{base}.tmp"
                    tmp_path.write_bytes(raw_gz)
                    os.replace(tmp_path, out_path)
                    n_written += 1
                extracted_accs.add(acc)
    finally:
        tar_path.unlink(missing_ok=True)

    _log(
        f"AFDB [swissprot]: extracted {len(extracted_accs)}/{len(target_by_acc)} target UniProts "
        f"({n_written} files) in {time.monotonic() - t0:.1f}s (tarball deleted)"
    )
    return len(extracted_accs)


def _fetch_afdb_polite_remainder(
    targets: list[tuple[str, str]],  # [(species, uniprot), ...]
    concurrency: int = 2,
    min_interval_sec: float = 0.40,
) -> dict[str, int]:
    """Politely fetch remaining TrEMBL / non-SwissProt accessions with rate limiting and API fallback."""
    if not targets:
        return {}
    for sp, _ in targets:
        (AFDB_DIR / sp).mkdir(parents=True, exist_ok=True)

    work_q: queue.Queue[tuple[str, str] | None] = queue.Queue()
    for item in targets:
        work_q.put(item)
    n_threads = min(concurrency, len(targets))
    for _ in range(n_threads):
        work_q.put(None)

    rate_lock = threading.Lock()
    last_ts = [0.0]
    counts = {"downloaded": 0, "404": 0, "error": 0}
    c_lock = threading.Lock()
    t0 = time.monotonic()

    def pace() -> None:
        with rate_lock:
            now = time.monotonic()
            wait = min_interval_sec - (now - last_ts[0])
            if wait > 0:
                time.sleep(wait)
            last_ts[0] = time.monotonic()

    def save_gz(sp: str, fname: str, pdb_bytes: bytes) -> None:
        out_path = AFDB_DIR / sp / fname
        tmp_path = AFDB_DIR / sp / f".{fname}.tmp"
        with gzip.open(tmp_path, "wb", compresslevel=6) as gz:
            gz.write(pdb_bytes)
        os.replace(tmp_path, out_path)

    def fetch_via_api(sess: requests.Session, sp: str, acc: str) -> str:
        for attempt in range(4):
            try:
                pace()
                r = sess.get(AFDB_API_URL.format(uniprot=acc), timeout=25)
                if r.status_code == 404:
                    return "404"
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2.5 * (2 ** attempt))
                    continue
                r.raise_for_status()
                entries = r.json()
                if not isinstance(entries, list) or not entries:
                    return "404"
                f1 = [e for e in entries if str(e.get("entryId", "")).endswith("-F1")]
                entry = f1[0] if f1 else entries[0]
                pdb_url = entry.get("pdbUrl")
                ver = int(entry.get("latestVersion", 6))
                if not pdb_url:
                    return "404"
                for p_att in range(4):
                    pace()
                    pr = sess.get(pdb_url, timeout=25)
                    if pr.status_code == 200 and b"ATOM  " in pr.content:
                        save_gz(sp, f"AF-{acc}-F1-model_v{ver}.pdb.gz", pr.content)
                        return "downloaded"
                    if pr.status_code in (429, 500, 502, 503, 504):
                        time.sleep(2.5 * (2 ** p_att))
                    else:
                        return "404"
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return "error"

    def worker() -> None:
        sess = _make_session(pool_maxsize=4, retries=0)
        try:
            while True:
                item = work_q.get()
                if item is None:
                    return
                sp, acc = item
                status = "error"
                for attempt in range(4):
                    try:
                        pace()
                        r = sess.get(AFDB_FILE_URL.format(uniprot=acc), timeout=25)
                        if r.status_code == 200 and b"ATOM  " in r.content:
                            save_gz(sp, f"AF-{acc}-F1-model_v6.pdb.gz", r.content)
                            status = "downloaded"
                            break
                        if r.status_code == 404:
                            status = fetch_via_api(sess, sp, acc)
                            break
                        if r.status_code in (403, 429, 500, 502, 503, 504):
                            time.sleep(3.0 * (2 ** attempt))
                        else:
                            status = "404"
                            break
                    except Exception:
                        time.sleep(1.5 * (attempt + 1))
                with c_lock:
                    counts[status] += 1
                    done = sum(counts.values())
                    if done % 50 == 0 or done == len(targets):
                        _log(
                            f"AFDB polite remainder: {done}/{len(targets)} "
                            f"(dl={counts['downloaded']}, 404={counts['404']}, err={counts['error']}) "
                            f"in {time.monotonic() - t0:.1f}s"
                        )
        finally:
            sess.close()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return counts


def _present_f1_accs(species: str) -> set[str]:
    sp_dir = AFDB_DIR / species
    if not sp_dir.exists():
        return set()
    out: set[str] = set()
    for entry in os.scandir(sp_dir):
        m = AFDB_FILENAME_RE.match(entry.name)
        if m and m.group(3) == "1" and entry.stat().st_size > 100:
            out.add(m.group(2))
    return out


def stage_afdb_proteomes(g2u: pl.DataFrame, dl_workers: int = 28) -> None:
    sess = _make_session(8)
    tarballs, sp_tar_name = discover_afdb_tarballs(sess)
    sess.close()
    _log(f"Discovered {len(tarballs)} AFDB v6 proteome tarballs + swissprot={sp_tar_name}")

    # 1. Stage the 6 proteome tarballs (smallest first for rapid feedback; each saturates EBI via Range streams)
    ordered_species = ["spom", "scer", "dmel", "cele", "mmus", "human"]
    for sp in ordered_species:
        if sp in tarballs:
            _stage_proteome_tarball(sp, tarballs[sp], dl_workers=dl_workers)

    # 2. Collect ALL still-missing target accessions across bsub (+ sites/bsub.parquet) and the 6 tarball species
    target_by_acc: dict[str, list[str]] = {}
    for sp in SPECIES_PROTEOMES:
        present = _present_f1_accs(sp)
        wanted = set(g2u.filter(pl.col("species") == sp)["uniprot"].unique().to_list())
        if sp not in tarballs:
            sites_file = SITES_DIR / f"{sp}.parquet"
            if sites_file.exists():
                wanted |= set(
                    pl.scan_parquet(sites_file)
                    .select("uniprot_accession")
                    .unique()
                    .collect()["uniprot_accession"]
                    .to_list()
                )
        missing = wanted - present
        if missing:
            _log(f"AFDB missing after proteome tarballs [{sp}]: {len(missing)} UniProts")
            for acc in missing:
                target_by_acc.setdefault(acc, []).append(sp)

    # 3. Single-pass extraction from swissprot_pdb_v6.tar (zero 429s, captures ~98% of bsub + reviewed backfills!)
    if target_by_acc and sp_tar_name is not None:
        _extract_targets_from_swissprot_tar(sp_tar_name, target_by_acc, dl_workers=dl_workers)

    # 4. Polite rate-limited fetch for remaining TrEMBL / non-SwissProt accessions
    # For species without a tarball (bsub), fetch all remaining; for tarball species,
    # fetch remaining accessions known to exist in EvoAtlas sites or participating in SLB.
    slb_uniprots_by_sp: dict[str, set[str]] = {}
    slb_genes = pl.concat(
        [
            pl.scan_parquet(p).select("species", pl.col("gene_a").alias("gene_id"))
            for p in glob.glob(str(PROJECT_ROOT / "data/slb/pairs_*.parquet"))
        ]
        + [
            pl.scan_parquet(p).select("species", pl.col("gene_b").alias("gene_id"))
            for p in glob.glob(str(PROJECT_ROOT / "data/slb/pairs_*.parquet"))
        ]
        + [pl.scan_parquet(PROJECT_ROOT / "data/slb/families.parquet").select("species", pl.col("gene").alias("gene_id"))]
    ).unique().collect()
    for sp, up in g2u.join(slb_genes, on=["species", "gene_id"], how="inner").select("species", "uniprot").unique().iter_rows():
        slb_uniprots_by_sp.setdefault(sp, set()).add(up)

    rem_targets: list[tuple[str, str]] = []
    for sp in ("bsub", "human", "scer", "spom", "mmus", "dmel", "cele"):
        present = _present_f1_accs(sp)
        wanted = set(g2u.filter(pl.col("species") == sp)["uniprot"].unique().to_list())
        sites_file = SITES_DIR / f"{sp}.parquet"
        site_ups = (
            set(
                pl.scan_parquet(sites_file)
                .select("uniprot_accession")
                .unique()
                .collect()["uniprot_accession"]
                .to_list()
            )
            if sites_file.exists()
            else set()
        )
        if sp not in tarballs:
            wanted |= site_ups
            missing = sorted(wanted - present)
        else:
            missing = sorted((wanted - present) & (site_ups | slb_uniprots_by_sp.get(sp, set())))
        if missing:
            _log(f"AFDB remaining after swissprot_pdb [{sp}]: {len(missing)} UniProts")
            for acc in missing:
                rem_targets.append((sp, acc))

    if rem_targets:
        _log(f"Fetching {len(rem_targets)} remaining TrEMBL/non-SwissProt AFDB monomers politely ...")
        _fetch_afdb_polite_remainder(rem_targets, concurrency=2, min_interval_sec=0.40)

    if TMP_TAR_DIR.exists():
        for entry in os.scandir(TMP_TAR_DIR):
            Path(entry.path).unlink(missing_ok=True)
        try:
            TMP_TAR_DIR.rmdir()
        except OSError:
            pass


def _inspect_pdb_gz_model1(path: Path) -> tuple[bool, int, dict[str, int]]:
    """Parse MODEL 1 protein ATOM records matching Calyx Model.from_pdb_text rules.

    Returns (valid, total_heavy_atoms, {chain_id: n_residues}).
    """
    try:
        with gzip.open(path, "rb") as gz:
            raw = gz.read()
    except Exception:
        return False, 0, {}
    return _inspect_pdb_bytes_model1(raw)


def _inspect_pdb_bytes_model1(raw: bytes) -> tuple[bool, int, dict[str, int]]:
    """Parse MODEL 1 protein ATOM records from decompressed PDB bytes."""
    n_atoms = 0
    chain_res: dict[str, set[tuple[str, str]]] = {}
    for line in raw.splitlines():
        if line.startswith(b"ENDMDL"):
            break
        if not line.startswith(b"ATOM  ") or len(line) < 54:
            continue
        alt = line[16:17]
        if alt not in (b" ", b"A"):
            continue
        resname = line[17:20].strip().decode("ascii", errors="ignore")
        if resname in WATER_RESNAMES:
            continue
        esym = line[76:78].strip() if len(line) >= 78 else b""
        if esym:
            if esym == b"H":
                continue
        else:
            aname = line[12:16].strip()
            if aname.startswith(b"H"):
                continue
        ch = line[21:22].decode("ascii", errors="ignore").strip()
        if not ch:
            continue
        resseq = line[22:26].decode("ascii", errors="ignore").strip()
        icode = line[26:27].decode("ascii", errors="ignore")
        n_atoms += 1
        s = chain_res.get(ch)
        if s is None:
            s = set()
            chain_res[ch] = s
        s.add((resseq, icode))
    if n_atoms == 0:
        return False, 0, {}
    return True, n_atoms, {ch: len(rs) for ch, rs in chain_res.items()}


def scan_afdb_monomers(g2u: pl.DataFrame, workers: int = 24) -> pl.DataFrame:
    """Verify staged F1 AFDB .pdb.gz files and build afdb_monomer manifest rows."""
    f1_index: dict[tuple[str, str], tuple[int, str, Path]] = {}
    for species in SPECIES_PROTEOMES:
        sp_dir = AFDB_DIR / species
        if not sp_dir.exists():
            continue
        for entry in os.scandir(sp_dir):
            m = AFDB_FILENAME_RE.match(entry.name)
            if not m or m.group(3) != "1":
                continue
            struct_id, uniprot, _, ver_s = m.groups()
            ver = int(ver_s)
            key = (species, uniprot)
            prev = f1_index.get(key)
            if prev is None or ver > prev[0]:
                f1_index[key] = (ver, struct_id, Path(entry.path))

    needed_keys = sorted(
        {
            (sp, up)
            for sp, up in g2u.select("species", "uniprot").unique().iter_rows()
            if (sp, up) in f1_index
        }
    )
    _log(f"Verifying & counting residues across {len(needed_keys)} mapped AFDB monomer .pdb.gz files ...")
    t0 = time.monotonic()

    verified: dict[tuple[str, str], tuple[str, str, int]] = {}
    corrupt: list[Path] = []

    def _check(key: tuple[str, str]) -> tuple[tuple[str, str], str, Path, bool, int]:
        _, struct_id, path = f1_index[key]
        ok, n_atoms, ch_res = _inspect_pdb_gz_model1(path)
        seq_len = ch_res.get("A", sum(ch_res.values())) if ok else 0
        return key, struct_id, path, ok and n_atoms > 0 and seq_len > 0, seq_len

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for key, struct_id, path, ok, seq_len in ex.map(_check, needed_keys):
            if ok:
                verified[key] = (struct_id, str(path.resolve()), int(seq_len))
            else:
                corrupt.append(path)

    if corrupt:
        _log(f"WARNING: removing {len(corrupt)} corrupt/empty AFDB files")
        for p in corrupt:
            p.unlink(missing_ok=True)
    _log(f"Verified {len(verified)} mapped AFDB monomers in {time.monotonic() - t0:.1f}s")

    rows: list[dict[str, Any]] = []
    for sp, gene_id, uniprot in g2u.iter_rows():
        info = verified.get((sp, uniprot))
        if info is None:
            continue
        struct_id, path_str, seq_len = info
        rows.append(
            {
                "species": sp,
                "gene_id": gene_id,
                "uniprot": uniprot,
                "kind": "afdb_monomer",
                "structure_id": struct_id,
                "chain_id": "A",
                "path": path_str,
                "file_format": "pdb.gz",
                "n_chains": 1,
                "seq_len": seq_len,
            }
        )

    return pl.DataFrame(
        rows,
        schema={
            "species": pl.String,
            "gene_id": pl.String,
            "uniprot": pl.String,
            "kind": pl.String,
            "structure_id": pl.String,
            "chain_id": pl.String,
            "path": pl.String,
            "file_format": pl.String,
            "n_chains": pl.Int32,
            "seq_len": pl.Int32,
        },
    )


# ---------------------------------------------------------------------------
# 3. Multi-Chain RCSB PDB Biological Assembly Staging
# ---------------------------------------------------------------------------


def _ensure_meta_file(url: str, dest: Path) -> Path:
    META_DIR.mkdir(parents=True, exist_ok=True)
    legacy = STRUCT_DIR / dest.name
    if legacy.exists() and not dest.exists():
        os.replace(legacy, dest)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    _log(f"Downloading metadata {dest.name} from {url} ...")
    subprocess.run(
        ["curl", "-fL", "-sS", "--retry", "5", "--retry-delay", "2", "-o", str(dest), url],
        check=True,
    )
    return dest


def _load_resolutions(resolu_path: Path) -> dict[str, float]:
    res_map: dict[str, float] = {}
    with open(resolu_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if ";" not in line:
                continue
            parts = line.split(";")
            if len(parts) != 2:
                continue
            pid = parts[0].strip().lower()
            if len(pid) != 4:
                continue
            try:
                val = float(parts[1].strip())
                res_map[pid] = val if val > 0.0 else 99.0
            except ValueError:
                pass
    return res_map


def _load_priority_pairs() -> set[tuple[str, str, str]]:
    """Load Tier-1 priority pairs: complexes U physical PPIs U paralogs U SLB pairs."""
    cpx = pl.read_parquet(PROJECT_ROOT / "data/features/complexes.parquet").select("species", "term", "gene_id").unique()
    cpx_pairs = (
        cpx.join(cpx, on=["species", "term"], suffix="_b")
        .filter(pl.col("gene_id") < pl.col("gene_id_b"))
        .select("species", pl.col("gene_id").alias("gene_a"), pl.col("gene_id_b").alias("gene_b"))
        .unique()
    )

    ppi_raw = pl.read_parquet(PROJECT_ROOT / "data/features/ppi_physical_union_v3.parquet").select(
        "species", "gene_a", "gene_b"
    )
    ppi_pairs = (
        ppi_raw.select(
            "species",
            pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
            pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
        )
        .filter(pl.col("gene_a") != pl.col("gene_b"))
        .unique()
    )

    fam = pl.read_parquet(PROJECT_ROOT / "data/slb/families.parquet").select("species", "family", "gene").unique()
    par_pairs = (
        fam.join(fam, on=["species", "family"], suffix="_b")
        .filter(pl.col("gene") < pl.col("gene_b"))
        .select("species", pl.col("gene").alias("gene_a"), pl.col("gene_b").alias("gene_b"))
        .unique()
    )

    slb_pairs = (
        pl.concat(
            [
                pl.scan_parquet(p).select(
                    "species",
                    pl.min_horizontal("gene_a", "gene_b").alias("gene_a"),
                    pl.max_horizontal("gene_a", "gene_b").alias("gene_b"),
                )
                for p in glob.glob(str(PROJECT_ROOT / "data/slb/pairs_*.parquet"))
            ]
        )
        .filter(pl.col("gene_a") != pl.col("gene_b"))
        .unique()
        .collect()
    )

    all_prio = pl.concat([cpx_pairs, ppi_pairs, par_pairs, slb_pairs]).unique()
    return set(all_prio.iter_rows())


def _has_multi_gene_in_model1(
    ch_res: dict[str, int],
    expected_chains: dict[str, tuple[str, str, str]],
) -> bool:
    sp_uniprots: dict[str, set[str]] = {}
    for ch, n_res in ch_res.items():
        if n_res <= 0:
            continue
        info = expected_chains.get(ch)
        if info is None:
            continue
        sp, _, up = info
        s = sp_uniprots.get(sp)
        if s is None:
            s = set()
            sp_uniprots[sp] = s
        s.add(up)
    return any(len(ups) >= 2 for ups in sp_uniprots.values())


def _download_verify_pdb_complex(
    sess: requests.Session,
    pdb_id: str,
    expected_chains: dict[str, tuple[str, str, str]],
) -> tuple[str, str | None, str | None, int, dict[str, int]]:
    """Download .pdb1.gz (biological assembly 1) or fallback to .pdb.gz if chains are missing in MODEL 1."""
    for fmt in ("pdb1.gz", "pdb.gz"):
        existing = PDB_DIR / f"{pdb_id}.{fmt}"
        if existing.exists() and existing.stat().st_size > 100:
            ok, n_atoms, ch_res = _inspect_pdb_gz_model1(existing)
            if ok and n_atoms > 0 and _has_multi_gene_in_model1(ch_res, expected_chains):
                return pdb_id, str(existing.resolve()), fmt, len(ch_res), ch_res
            existing.unlink(missing_ok=True)

    for fmt in ("pdb1.gz", "pdb.gz"):
        url = f"{RCSB_DOWNLOAD}/{pdb_id}.{fmt}"
        try:
            r = sess.get(url, timeout=25)
            if r.status_code == 404 or r.status_code != 200 or len(r.content) < 100:
                continue
            try:
                raw = gzip.decompress(r.content)
            except Exception:
                continue
            ok, n_atoms, ch_res = _inspect_pdb_bytes_model1(raw)
            if not (ok and n_atoms > 0):
                continue
            if not _has_multi_gene_in_model1(ch_res, expected_chains):
                continue
            out_path = PDB_DIR / f"{pdb_id}.{fmt}"
            tmp_path = PDB_DIR / f".{pdb_id}.{fmt}.tmp"
            tmp_path.write_bytes(r.content)
            os.replace(tmp_path, out_path)
            return pdb_id, str(out_path.resolve()), fmt, len(ch_res), ch_res
        except Exception:
            continue

    return pdb_id, None, None, 0, {}


def stage_pdb_complexes(
    u2g: pl.DataFrame,
    max_pdbs: int = 4500,
    workers: int = 32,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Select, download, verify, and index representative multi-chain RCSB PDB complexes."""
    PDB_DIR.mkdir(parents=True, exist_ok=True)
    sifts_path = _ensure_meta_file(SIFTS_URL, META_DIR / "pdb_chain_uniprot.tsv.gz")
    resolu_path = _ensure_meta_file(RESOLU_URL, META_DIR / "resolu.idx")

    res_map = _load_resolutions(resolu_path)
    prio_pairs = _load_priority_pairs()
    _log(f"Loaded {len(res_map)} PDB resolutions and {len(prio_pairs)} Tier-1 priority pairs")

    sifts = pl.read_csv(
        sifts_path,
        separator="\t",
        skip_rows=1,
        infer_schema_length=10000,
        schema_overrides={
            "PDB": pl.String,
            "CHAIN": pl.String,
            "SP_PRIMARY": pl.String,
            "PDB_BEG": pl.String,
            "PDB_END": pl.String,
            "RES_BEG": pl.Int32,
            "RES_END": pl.Int32,
            "SP_BEG": pl.Int32,
            "SP_END": pl.Int32,
        },
    ).with_columns(
        pl.col("PDB").str.to_lowercase().alias("pdb_id"),
        pl.col("CHAIN").str.strip_chars().alias("chain_id"),
        pl.col("SP_PRIMARY").str.strip_chars().alias("uniprot"),
        pl.when(pl.col("PDB_BEG").str.strip_chars() == "").then(None).otherwise(pl.col("PDB_BEG").str.strip_chars()).alias("pdb_beg"),
        pl.when(pl.col("PDB_END").str.strip_chars() == "").then(None).otherwise(pl.col("PDB_END").str.strip_chars()).alias("pdb_end"),
        (pl.col("SP_END") - pl.col("SP_BEG") + 1).clip(lower_bound=0).alias("cov_len"),
    )

    sifts_c = (
        sifts.sort(["pdb_id", "chain_id", "uniprot", "SP_BEG"])
        .group_by("pdb_id", "chain_id", "uniprot")
        .agg(
            pl.col("cov_len").sum().alias("cov_len"),
            pl.col("pdb_beg").drop_nulls().first().alias("pdb_beg"),
            pl.col("pdb_end").drop_nulls().last().alias("pdb_end"),
            pl.col("SP_BEG").min().alias("sp_beg"),
            pl.col("SP_END").max().alias("sp_end"),
        )
    )

    pdb_compat = (
        sifts_c.group_by("pdb_id")
        .agg((pl.col("chain_id").str.len_chars().max() == 1).alias("is_1char"))
        .filter(pl.col("is_1char"))
        .select("pdb_id")
    )

    mapped = sifts_c.join(pdb_compat, on="pdb_id", how="inner").join(u2g, on="uniprot", how="inner")

    mc_keys = (
        mapped.group_by("pdb_id", "species")
        .agg(pl.col("uniprot").n_unique().alias("n_u"))
        .filter(pl.col("n_u") >= 2)
        .select("pdb_id", "species")
    )
    mapped_mc = mapped.join(mc_keys, on=["pdb_id", "species"], how="inner")
    _log(
        f"SIFTS candidate pool: {mapped_mc['pdb_id'].n_unique()} PDBs, "
        f"{len(mapped_mc)} mapped chains across all 7 species"
    )

    pdb_expected_chains: dict[str, dict[str, tuple[str, str, str]]] = {}
    pdb_sp_genes: dict[str, dict[str, set[str]]] = {}
    pdb_cov_sum: dict[str, list[int]] = {}
    pdb_has_slb: dict[str, bool] = {}

    for row in mapped_mc.sort("cov_len").iter_rows(named=True):
        pid = row["pdb_id"]
        sp = row["species"]
        gid = row["gene_id"]
        up = row["uniprot"]
        ch = row["chain_id"]
        pdb_expected_chains.setdefault(pid, {})[ch] = (sp, gid, up)
        pdb_sp_genes.setdefault(pid, {}).setdefault(sp, set()).add(gid)
        pdb_cov_sum.setdefault(pid, []).append(int(row["cov_len"] or 0))
        if row["in_slb"]:
            pdb_has_slb[pid] = True

    pdb_prio_pairs: dict[str, set[tuple[str, str, str]]] = {}
    pdb_all_pairs: dict[str, set[tuple[str, str, str]]] = {}
    pdb_best_sp_prio: dict[str, int] = {}

    for pid, sp_map in pdb_sp_genes.items():
        all_p: set[tuple[str, str, str]] = set()
        pr_p: set[tuple[str, str, str]] = set()
        best_sp = 99
        for sp, gset in sp_map.items():
            if len(gset) < 2:
                continue
            best_sp = min(best_sp, SPECIES_PRIORITY.get(sp, 99))
            gs = sorted(gset)
            for i in range(len(gs)):
                ga = gs[i]
                for j in range(i + 1, len(gs)):
                    pair = (sp, ga, gs[j])
                    all_p.add(pair)
                    if pair in prio_pairs:
                        pr_p.add(pair)
        if all_p:
            pdb_all_pairs[pid] = all_p
            pdb_prio_pairs[pid] = pr_p
            pdb_best_sp_prio[pid] = best_sp

    def _sort_key_tier1(pid: str) -> tuple[Any, ...]:
        res = res_map.get(pid, 99.0)
        mean_cov = sum(pdb_cov_sum[pid]) / max(len(pdb_cov_sum[pid]), 1)
        return (
            res > 4.0,
            res > 3.0,
            round(res, 1),
            -len(pdb_prio_pairs[pid]),
            -mean_cov,
            pdb_best_sp_prio[pid],
            pid,
        )

    def _sort_key_tier2(pid: str) -> tuple[Any, ...]:
        res = res_map.get(pid, 99.0)
        mean_cov = sum(pdb_cov_sum[pid]) / max(len(pdb_cov_sum[pid]), 1)
        return (
            not pdb_has_slb.get(pid, False),
            pdb_best_sp_prio[pid] > 3,
            res > 4.0,
            res > 3.0,
            round(res, 1),
            -len(pdb_all_pairs[pid]),
            -mean_cov,
            pid,
        )

    t1_candidates = sorted([p for p, ps in pdb_prio_pairs.items() if ps], key=_sort_key_tier1)
    t2_candidates = sorted(pdb_all_pairs.keys(), key=_sort_key_tier2)

    staged_results: dict[str, tuple[str, str, int, dict[str, int]]] = {}
    unavailable: set[str] = set()
    covered_pairs: set[tuple[str, str, str]] = set()

    sess = _make_session(pool_maxsize=workers + 8)

    for pass_idx in range(1, 5):
        remaining_slots = max_pdbs - len(staged_results)
        if remaining_slots <= 0:
            break

        batch: list[str] = []
        batch_covered = set(covered_pairs)

        for pid in t1_candidates:
            if len(batch) >= remaining_slots:
                break
            if pid in staged_results or pid in unavailable:
                continue
            new_pr = pdb_prio_pairs[pid] - batch_covered
            if new_pr:
                batch.append(pid)
                batch_covered |= pdb_all_pairs[pid]

        if len(batch) < remaining_slots:
            for pid in t2_candidates:
                if len(batch) >= remaining_slots:
                    break
                if pid in staged_results or pid in unavailable or pid in batch:
                    continue
                new_all = pdb_all_pairs[pid] - batch_covered
                if new_all:
                    batch.append(pid)
                    batch_covered |= pdb_all_pairs[pid]

        if not batch:
            break

        _log(
            f"RCSB PDB pass {pass_idx}: downloading/verifying {len(batch)} complexes "
            f"(already staged={len(staged_results)}/{max_pdbs}, covered_pairs={len(covered_pairs)}) ..."
        )
        t0 = time.monotonic()
        n_ok = 0
        n_fail = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(_download_verify_pdb_complex, sess, pid, pdb_expected_chains[pid]): pid
                for pid in batch
            }
            done = 0
            for fut in as_completed(futs):
                pid, path_str, fmt, n_chains, ch_res = fut.result()
                done += 1
                if path_str is not None and fmt is not None:
                    staged_results[pid] = (path_str, fmt, n_chains, ch_res)
                    n_ok += 1
                    sp_obs: dict[str, set[str]] = {}
                    for ch, n_res in ch_res.items():
                        if n_res <= 0:
                            continue
                        info = pdb_expected_chains[pid].get(ch)
                        if info is not None:
                            sp_obs.setdefault(info[0], set()).add(info[1])
                    for sp, gs in sp_obs.items():
                        glist = sorted(gs)
                        for i in range(len(glist)):
                            for j in range(i + 1, len(glist)):
                                covered_pairs.add((sp, glist[i], glist[j]))
                else:
                    unavailable.add(pid)
                    n_fail += 1
                if done % 500 == 0 or done == len(batch):
                    _log(
                        f"  pass {pass_idx}: {done}/{len(batch)} done "
                        f"(ok={n_ok}, unavailable/mmcif-only={n_fail}, total_staged={len(staged_results)}) "
                        f"in {time.monotonic() - t0:.1f}s"
                    )
        if n_fail == 0:
            break

    sess.close()
    _log(
        f"RCSB PDB staging complete: {len(staged_results)} verified multi-chain complexes covering "
        f"{len(covered_pairs)} unique heteromer gene pairs ({len(covered_pairs & prio_pairs)} Tier-1 priority pairs)"
    )

    staged_paths = {info[0] for info in staged_results.values()}
    for entry in os.scandir(PDB_DIR):
        p = str(Path(entry.path).resolve())
        if p not in staged_paths and (entry.name.endswith(".pdb.gz") or entry.name.endswith(".pdb1.gz")):
            Path(entry.path).unlink(missing_ok=True)

    sifts_lookup: dict[tuple[str, str, str], tuple[str | None, str | None, int | None, int | None]] = {}
    for row in mapped_mc.filter(pl.col("pdb_id").is_in(list(staged_results.keys()))).iter_rows(named=True):
        sifts_lookup[(row["pdb_id"], row["chain_id"], row["uniprot"])] = (
            row["pdb_beg"],
            row["pdb_end"],
            row["sp_beg"],
            row["sp_end"],
        )

    manifest_rows: list[dict[str, Any]] = []
    chain_rows: list[dict[str, Any]] = []

    for pid in sorted(staged_results.keys()):
        path_str, fmt, n_chains, ch_res = staged_results[pid]
        exp_map = pdb_expected_chains[pid]
        for ch in sorted(ch_res.keys()):
            n_res = ch_res[ch]
            if n_res <= 0:
                continue
            info = exp_map.get(ch)
            if info is None:
                continue
            sp, gid, up = info
            pdb_beg, pdb_end, sp_beg, sp_end = sifts_lookup.get((pid, ch, up), (None, None, None, None))
            manifest_rows.append(
                {
                    "species": sp,
                    "gene_id": gid,
                    "uniprot": up,
                    "kind": "pdb_complex",
                    "structure_id": pid,
                    "chain_id": ch,
                    "path": path_str,
                    "file_format": fmt,
                    "n_chains": int(n_chains),
                    "seq_len": int(n_res),
                }
            )
            chain_rows.append(
                {
                    "pdb_id": pid,
                    "species": sp,
                    "gene_id": gid,
                    "uniprot": up,
                    "chain_id": ch,
                    "path": path_str,
                    "pdb_beg": pdb_beg,
                    "pdb_end": pdb_end,
                    "sp_beg": sp_beg,
                    "sp_end": sp_end,
                }
            )

    manifest_pdb = pl.DataFrame(
        manifest_rows,
        schema={
            "species": pl.String,
            "gene_id": pl.String,
            "uniprot": pl.String,
            "kind": pl.String,
            "structure_id": pl.String,
            "chain_id": pl.String,
            "path": pl.String,
            "file_format": pl.String,
            "n_chains": pl.Int32,
            "seq_len": pl.Int32,
        },
    )
    chains_df = pl.DataFrame(
        chain_rows,
        schema={
            "pdb_id": pl.String,
            "species": pl.String,
            "gene_id": pl.String,
            "uniprot": pl.String,
            "chain_id": pl.String,
            "path": pl.String,
            "pdb_beg": pl.String,
            "pdb_end": pl.String,
            "sp_beg": pl.Int32,
            "sp_end": pl.Int32,
        },
    )
    return manifest_pdb, chains_df


# ---------------------------------------------------------------------------
# 4. Calyx Smoke Verification
# ---------------------------------------------------------------------------


def verify_with_calyx(manifest: pl.DataFrame, chains: pl.DataFrame) -> None:
    calyx_py = "/home/abiome/projects/calyx/python"
    if calyx_py not in sys.path:
        sys.path.insert(0, calyx_py)
    import calyx

    _log("Running Calyx end-to-end verification on staged AFDB monomers and RCSB PDB complexes ...")

    af = manifest.filter(pl.col("kind") == "afdb_monomer")
    for sp in SPECIES_PROTEOMES:
        row = af.filter(pl.col("species") == sp).head(1).to_dicts()
        if not row:
            raise RuntimeError(f"No AFDB monomer rows for species={sp}")
        p = Path(row[0]["path"])
        raw = gzip.decompress(p.read_bytes())
        sess = calyx.Session.from_pdb(raw)
        n_atoms, n_res = sess.n_atoms, sess.n_residues
        sess.close()
        if n_atoms <= 0 or n_res <= 0:
            raise RuntimeError(f"Calyx parsed 0 atoms for {p}")
        _log(f"  [Calyx AFDB {sp}] {row[0]['gene_id']} ({row[0]['structure_id']}): n_atoms={n_atoms}, n_res={n_res}")

    pdb_rows = manifest.filter(pl.col("kind") == "pdb_complex")
    checked = 0
    for sp in ("human", "scer", "spom", "bsub", "mmus", "dmel", "cele"):
        sub = (
            pdb_rows.filter(pl.col("species") == sp)
            .select("structure_id", "path", "file_format")
            .unique()
            .head(1)
            .to_dicts()
        )
        if not sub:
            continue
        pid, path_str, fmt = sub[0]["structure_id"], sub[0]["path"], sub[0]["file_format"]
        raw = gzip.decompress(Path(path_str).read_bytes())
        sess = calyx.Session.from_pdb(raw)
        n_atoms, n_res = sess.n_atoms, sess.n_residues
        sess.close()
        if n_atoms <= 0 or n_res <= 0:
            raise RuntimeError(f"Calyx parsed 0 atoms for complex {path_str}")
        c_rows = (
            chains.filter((pl.col("pdb_id") == pid) & (pl.col("species") == sp))
            .unique(subset=["gene_id"])
            .head(2)
            .to_dicts()
        )
        het_msg = ""
        if len(c_rows) >= 2:
            het = calyx.heteromer_features(raw, raw, chain_a=c_rows[0]["chain_id"], chain_b=c_rows[1]["chain_id"])
            het_msg = (
                f" | het({c_rows[0]['gene_id']}:{c_rows[0]['chain_id']}-"
                f"{c_rows[1]['gene_id']}:{c_rows[1]['chain_id']}) bsa={het.interface_bsa:.1f}"
            )
        _log(f"  [Calyx PDB {sp}] {pid}.{fmt}: n_atoms={n_atoms}, n_res={n_res}{het_msg}")
        checked += 1
    if checked == 0:
        raise RuntimeError("No PDB complexes verified by Calyx")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 7-species AFDB v6 monomers & RCSB PDB complexes.")
    parser.add_argument("--max-pdbs", type=int, default=4500, help="Max representative multi-chain PDB complexes")
    parser.add_argument("--workers", type=int, default=32, help="Concurrent HTTP/IO worker threads")
    parser.add_argument("--dl-workers", type=int, default=28, help="Parallel Range streams per EBI tarball")
    parser.add_argument("--skip-afdb", action="store_true", help="Skip AFDB download/extract (still scans & builds manifest)")
    parser.add_argument("--skip-pdb", action="store_true", help="Skip RCSB PDB download")
    args = parser.parse_args()

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    STRUCT_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    g2u, u2g = build_gene_uniprot_map()
    _log(f"Canonical gene->UniProt map: {len(g2u)} rows across {g2u['species'].n_unique()} species")

    if not args.skip_afdb:
        stage_afdb_proteomes(g2u, dl_workers=args.dl_workers)

    manifest_af = scan_afdb_monomers(g2u, workers=min(args.workers, 24))

    if not args.skip_pdb:
        manifest_pdb, chains_df = stage_pdb_complexes(u2g, max_pdbs=args.max_pdbs, workers=args.workers)
    else:
        manifest_pdb = pl.read_parquet(MANIFEST_PATH).filter(pl.col("kind") == "pdb_complex")
        chains_df = pl.read_parquet(PDB_CHAINS_PATH)

    manifest = pl.concat([manifest_af, manifest_pdb]).sort(["kind", "species", "gene_id", "structure_id", "chain_id"])
    chains_df = chains_df.sort(["species", "pdb_id", "chain_id"])

    tmp_m = MANIFEST_PATH.with_suffix(".parquet.tmp")
    manifest.write_parquet(tmp_m, compression="zstd")
    os.replace(tmp_m, MANIFEST_PATH)

    tmp_c = PDB_CHAINS_PATH.with_suffix(".parquet.tmp")
    chains_df.write_parquet(tmp_c, compression="zstd")
    os.replace(tmp_c, PDB_CHAINS_PATH)

    _log(f"Wrote {MANIFEST_PATH} ({len(manifest)} rows) and {PDB_CHAINS_PATH} ({len(chains_df)} rows)")
    verify_with_calyx(manifest, chains_df)
    _log(f"ALL DONE in {time.monotonic() - t_start:.1f}s")


if __name__ == "__main__":
    main()
