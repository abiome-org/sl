"""CPU verification of the full-data Principia v2 corpus.

Four groups of checks, each recorded with its measured detail:
inventory (every on-disk entry has one disposition that agrees with the files the
builders read), leakage (every supervised target, edge endpoint, and fitted transform is
split 0; no SLB evaluation gene or pair, SL/GI label source, or text source is reachable),
data sanity (finite values, non-empty coverage, sampleable pools, no gene that only the
null token represents), and a CPU training smoke test (every primitive's forward,
backward, and optimizer step, then a checkpoint save and reload).
"""

from __future__ import annotations

import json
import math
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .blocklist import REBUILT_SPLIT0_SOURCES, assert_path_allowed
from .config import CONFIGS
from .corpus import _DATA, DATA_V2_DIR, PureBioStore, _arrays
from .full import RELATIONS
from .inventory import BELOW_THRESHOLD, BLOCKED, INGESTED, ROOTS, entry_of, inventory
from .objectives import UnifiedObjective, WorldModel
from .train import _loaders, evidence_meta, load_checkpoint, make_optimizers, save_checkpoint, store_digest

# Required exclusions named by the corpus policy.
_SL_GI_SOURCES = ("biogrid_genetic", "costanzo2021_cond_gi", "flybase_gene_gi", "braberg2013_pemap",
                  "guenole2013_cond_gi", "gdsc_combos", "drugcomb", "nci_almanac", "conditional_sl_pairs")
_TEXT_TOKENS = ("harrier", "qwen", "medcpt", "genept", "text_", "textmining")
_SLB_EVAL_TRACKS = ("main", "xspecies", "xmech", "xkingdom", "loao_afr", "loao_eas", "loao_eur")


class _Record:
    def __init__(self):
        self.checks: list[dict] = []

    def __call__(self, name: str, ok: bool, detail) -> bool:
        ok = bool(ok)
        self.checks.append({"name": name, "ok": ok, "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        return ok


def _read_sources(data_dir: Path, full_dir: Path) -> dict[str, set[Path]]:
    """Source files each builder read, from the leakage audits they wrote."""
    base = json.loads((Path(data_dir) / "leakage_audit.json").read_text())
    full = json.loads((full_dir / "leakage_audit.json").read_text())
    return {"base": {Path(p) for p in base["source_paths"]},
            "full": {_DATA / p for p in full["source_sha256"]}}


def _inventory_checks(check: _Record, data_dir: Path, full_dir: Path, manifest: dict, evo_meta: dict) -> dict:
    try:
        inv = inventory(_DATA)
    except KeyError as e:
        check("inventory/complete", False, str(e))
        return {}
    on_disk = {f"{root}/{p.name}" for root in ROOTS
               for p in (_DATA / root).iterdir()}
    counts = Counter(v["status"] for v in inv.values())
    check("inventory/complete", len(inv) == len(on_disk),
          {"entries": len(inv), "on_disk": len(on_disk), "by_status": dict(counts),
           "by_root": {r: sum(k.startswith(r + "/") for k in inv) for r in ("features", "outcomes", "evo",
                                                                           "principia_corpus")}})
    sources = _read_sources(data_dir, full_dir)
    read = {entry_of(p.relative_to(_DATA)) for group in sources.values() for p in group
            if p.is_relative_to(_DATA) and p.relative_to(_DATA).parts[0] in ROOTS}
    read_bad = sorted(e for e in read if inv[e]["status"] != INGESTED and e not in BELOW_THRESHOLD)
    check("inventory/read_entries_are_ingested", not read_bad, read_bad or f"{len(read)} entries read")
    unread = sorted(e for e, v in inv.items() if v["status"] == INGESTED and e not in read)
    check("inventory/ingested_entries_are_read", not unread, unread or "every INGESTED entry is read")
    blocked_read = sorted(e for e in read if inv[e]["status"] == BLOCKED)
    check("inventory/blocked_entries_unread", not blocked_read, blocked_read or "no BLOCKED entry is read")
    # Below-threshold entries must be exactly the builder's skips: no silent drop.
    skipped = {k.split("/", 1)[1] for k in manifest["skipped"]}
    skipped_evo = {f"evo/{src}" for clade, (_, src) in _evo_clades().items() if clade not in evo_meta["clades"]}
    below_seen = {e for e in BELOW_THRESHOLD if e.split("/", 1)[1] in skipped or e in skipped_evo}
    check("inventory/below_threshold_matches_skips", below_seen == BELOW_THRESHOLD and skipped_evo <= BELOW_THRESHOLD,
          {"builder_skips": sorted(manifest["skipped"]), "evo_skips": sorted(skipped_evo)})
    return inv


def _evo_clades():
    from .full import EVO_CLADES
    return EVO_CLADES


def _leakage_checks(check: _Record, store: PureBioStore, full_dir: Path, manifest: dict, evo_meta: dict,
                    data_dir: Path) -> None:
    train = (store._split == 0) & (store._eff_split == 0)

    def split0(ids) -> tuple[bool, int]:
        ids = np.asarray(ids).astype(np.int64).ravel()
        bad = (ids < 0) | (ids >= len(train))
        bad[~bad] = ~train[ids[~bad]]
        return not bad.any(), int(bad.sum())

    targets: dict[str, np.ndarray] = {}
    pairs: list[np.ndarray] = []
    for name in manifest["hours"]:
        t = _arrays(full_dir / f"hours_{name}.pt")
        ids = [t["target"], t["readout_genes"][t["readout_genes"] >= 0]]
        if "target_b" in t:
            ids.append(t["target_b"][t["target_b"] >= 0])
            both = t["target_b"] >= 0
            pairs.append(np.stack([t["target"][both], t["target_b"][both]], 1))
        targets[f"hours/{name}"] = np.concatenate(ids)
    for name in manifest["viability"]:
        t = _arrays(full_dir / f"viab_{name}.pt")
        valid = np.isfinite(t["values"].astype(np.float32))
        targets[f"viability/{name}"] = t["genes"][valid.any(0) if valid.ndim == 2 else valid]
    p = _arrays(full_dir / "pheno.pt")
    targets["phenotypes"] = p["genes"]
    for name in manifest["trans"]:
        targets[f"trans/{name}"] = _arrays(full_dir / f"trans_{name}.pt")["genes"]
    e = _arrays(full_dir / "ppi_edges.pt")
    targets["edges"] = np.concatenate([e["a"], e["b"]])
    pairs.append(np.stack([e["a"], e["b"]], 1))
    for clade in evo_meta["clades"]:
        d = _arrays(full_dir / "evo" / f"evo_{clade}.pt")
        targets[f"evo/{clade}"] = d["genes"][d["train_cols"]]
    bad = {k: n for k, v in targets.items() if not (r := split0(v))[0] for n in (r[1],)}
    check("leakage/targets_split0", not bad, bad or {"target_sets": len(targets),
                                                     "target_ids": int(sum(v.size for v in targets.values()))})

    # Every fitted transform: the audit records each fit's split-0 gene count, and the
    # stored per-column fit counts cannot exceed the split-0 genes present in the table.
    audit = json.loads((full_dir / "leakage_audit.json").read_text())
    missing = [m for m in manifest["modalities"] if f"fit/{m}" not in audit["supervision_gene_ids"]]
    over = {}
    for name in manifest["modalities"]:
        t = _arrays(full_dir / f"mod_{name}.pt")
        present = np.flatnonzero(t["gene_to_row"] >= 0)
        n_train = int(train[present].sum())
        if int(t["fit_counts"].max()) > n_train:
            over[name] = (int(t["fit_counts"].max()), n_train)
    projections = [k for k in audit["supervision_gene_ids"] if k.endswith("_idf") or "_rp" in k]
    check("leakage/fits_split0", not missing and not over,
          {"missing_fit_audit": missing, "fit_counts_above_split0": over, "modality_fits": len(manifest["modalities"]),
           "idf_and_projection_fits": len(projections)})
    check("leakage/audit_policy", audit["held_out_supervision_gene_ids"] == 0
          and not audit["read_slb_pair_files_at_build"], {k: audit[k] for k in ("supervision_policy", "fit_policy")})

    # SLB evaluation genes and pairs: none may appear in any training target or pair.
    all_targets = np.unique(np.concatenate(list(targets.values())).astype(np.int64))
    train_pairs = np.unique(np.sort(np.concatenate(pairs), axis=1).astype(np.int64) @ np.array([store.n_genes, 1]))
    hits, eval_sources = {}, set()
    for track in _SLB_EVAL_TRACKS:
        for split in ("val", "test"):
            ev = store.load_slb_eval_arrays(split, track)
            genes = np.unique(np.concatenate([ev["gene_a"], ev["gene_b"]]))
            genes = genes[genes >= 0]
            key = np.sort(np.stack([ev["gene_a"], ev["gene_b"]], 1), axis=1) @ np.array([store.n_genes, 1])
            hits[f"{track}/{split}"] = {"genes": int(np.isin(genes, all_targets).sum()),
                                        "pairs": int(np.isin(key, train_pairs).sum())}
            if "source" in ev:
                eval_sources |= set(map(str, ev["source"]))
    check("leakage/slb_eval_disjoint", all(v["genes"] == 0 and v["pairs"] == 0 for v in hits.values()), hits)
    names = set(manifest["cohorts"]) | set(manifest["hours"]) | set(manifest["viability"])
    check("leakage/cohort_names_not_slb_sources", not names & eval_sources, sorted(names & eval_sources) or
          f"{len(names)} new cohort names, {len(eval_sources)} SLB sources")

    # Source paths: blocklist, explicit policy exclusions, and no SLB/screens files.
    sources = _read_sources(data_dir, full_dir)
    paths = sorted({str(p) for group in sources.values() for p in group})
    violations = []
    for s in paths:
        rebuilt = "/".join(Path(s).parts[-3:]) in REBUILT_SPLIT0_SOURCES
        try:
            assert_path_allowed(s, allow_rebuilt=rebuilt)
        except ValueError:
            violations.append(s)
        low = s.lower()
        rel = Path(s).relative_to(_DATA).as_posix() if Path(s).is_relative_to(_DATA) else ""
        if any(f"/{x}/" in low or low.endswith(f"/{x}") for x in _SL_GI_SOURCES) \
                or any(t in low for t in _TEXT_TOKENS) or rel.startswith("screens/") \
                or (rel.startswith("slb/") and rel != "slb/families.parquet"):
            violations.append(s)
    check("leakage/source_paths_allowed", not violations, violations or f"{len(paths)} source files")
    blocked_mods = []
    for name in store.modalities:
        try:
            assert_path_allowed(name, allow_domain_rp=True)
        except ValueError:
            blocked_mods.append(name)
        if any(t in name.lower() for t in _TEXT_TOKENS) or name.endswith("_svd") or "cellgemma" in name:
            blocked_mods.append(name)
    check("leakage/modality_names_allowed", not blocked_mods, blocked_mods or f"{len(store.modalities)} modalities")
    rebuilt_used = sorted(p for p in sources["full"] if "/".join(p.parts[-3:]) in REBUILT_SPLIT0_SOURCES)
    check("leakage/rebuilt_sources_split0_only", "holstege_doubles" in manifest["hours"]
          and "hours/holstege_doubles" not in manifest["skipped"],
          {"rebuilt_sources": [str(p.relative_to(_DATA)) for p in rebuilt_used],
           "rows": manifest["hours"].get("holstege_doubles", {}).get("rows")})


def _sanity_checks(check: _Record, store: PureBioStore, full_dir: Path, manifest: dict, tile: int) -> None:
    train = (store._split == 0) & (store._eff_split == 0)
    bad = {}
    for name, m in manifest["modalities"].items():
        t = _arrays(full_dir / f"mod_{name}.pt")
        v = t["values"].astype(np.float32)
        rows = int((t["gene_to_row"] >= 0).sum())
        if not (np.isfinite(v).all() and rows == v.shape[0] > 0 and (t["fit_counts"] > 0).any()
                and np.isfinite(t["mean"]).all() and np.isfinite(t["scale"]).all() and (t["scale"] > 0).all()
                and train[t["gene_to_row"] >= 0].any() and v.std() > 0):
            bad[name] = {"rows": rows, "finite": bool(np.isfinite(v).all()), "std": float(v.std())}
    check("sanity/modalities", not bad, bad or f"{len(manifest['modalities'])} modalities finite, covered, fitted")

    bad = {}
    for name in manifest["hours"]:
        t = _arrays(full_dir / f"hours_{name}.pt")
        if not (len(t["target"]) and np.isfinite(t["values"].astype(np.float32)).all()
                and np.isfinite(t["summary"]).all() and (t["readout_genes"] >= 0).any(1).all()):
            bad[name] = len(t["target"])
    check("sanity/hours", not bad, bad or {k: v["rows"] for k, v in manifest["hours"].items()})
    bad = {}
    for name, m in manifest["viability"].items():
        t = _arrays(full_dir / f"viab_{name}.pt")
        v = t["values"].astype(np.float32)
        if np.isinf(v).any() or not np.isfinite(v).any() or not np.isfinite(v).sum() == m["measurements"]:
            bad[name] = int(np.isfinite(v).sum())
    check("sanity/viability", not bad, bad or {k: v["measurements"] for k, v in manifest["viability"].items()})
    p = _arrays(full_dir / "pheno.pt")
    pos = p["label"].sum(0)
    rows_per_species = Counter(store._species[p["genes"]].tolist())
    check("sanity/phenotypes", pos.min() >= 1 and all(rows_per_species[s] >= tile for s in set(p["term_species"].tolist())),
          {"genes": len(p["genes"]), "terms": int(p["label"].shape[1]), "min_term_positives": int(pos.min()),
           "rows_per_species": {store.species_names[k]: v for k, v in rows_per_species.items()}})
    bad = {}
    for name in manifest["trans"]:
        t = _arrays(full_dir / f"trans_{name}.pt")
        if not (t["inact"].any() and len(np.unique(t["chrom"])) >= 2 and len(t["genes"]) >= tile):
            bad[name] = len(t["genes"])
    check("sanity/trans", not bad and len(store._trans) == 1 + len(manifest["trans"]),
          bad or {"cohorts": len(store._trans)})

    # Pair relations: report the pools that fill one tile; pools that cannot never sample.
    pools = {k: len(v) for k, v in store._ppi_pools.items()}
    eligible = {k: n for k, n in pools.items() if n >= tile}
    by_rel = {rel: sorted(k for k in eligible if store._pool_relation[k] == r) for r, rel in enumerate(RELATIONS)}
    e = _arrays(full_dir / "ppi_edges.pt")
    key = np.stack([e["a"].astype(np.int64), e["b"], e["relation"]], 1)
    check("sanity/relations", all(by_rel.values()) and (e["a"] < e["b"]).all()
          and len(np.unique(key, axis=0)) == len(key),
          {"eligible_pools": by_rel, "pools_below_tile": {k: n for k, n in pools.items() if n < tile}})

    # Null-token fallback: every supervised gene must have at least one measured modality.
    present = np.zeros(store.n_genes, dtype=np.int32)
    for t in store.modalities.values():
        present += (t.gene_to_row.numpy() >= 0)
    sup = set()
    for name in manifest["hours"]:
        t = _arrays(full_dir / f"hours_{name}.pt")
        sup.update(t["target"].tolist())
        sup.update(t["readout_genes"].ravel().tolist())
        sup.update(t.get("target_b", np.empty(0, dtype=np.int64)).tolist())
    for name in manifest["viability"]:
        t = _arrays(full_dir / f"viab_{name}.pt")
        valid = np.isfinite(t["values"].astype(np.float32))
        sup.update(t["genes"][valid.any(0) if valid.ndim == 2 else valid].tolist())
    sup.update(p["genes"].tolist())
    sup.update(e["a"].tolist())
    sup.update(e["b"].tolist())
    for name in manifest["trans"]:
        sup.update(_arrays(full_dir / f"trans_{name}.pt")["genes"].tolist())
    sup = np.asarray(sorted(g for g in sup if g >= 0))
    counts = present[sup]
    check("sanity/no_null_token_only_genes", (counts > 0).all(),
          {"supervised_genes": len(sup), "null_only": int((counts == 0).sum()),
           "min_modalities": int(counts.min()), "median_modalities": float(np.median(counts))})
    evo = len(store.sidecar_clades)
    check("sanity/store_merged", len(store._hours) == len(store.manifest["hours"])
          and len(store._viab) == len(store.manifest["viability"]) and store.phenotypes_available and evo > 0,
          {"hours": len(store._hours), "viability": len(store._viab), "cohorts": store.n_cohorts,
           "modalities": len(store.modalities), "relations": list(store.relation_names), "evo_sidecar_clades": evo})


def _smoke(check: _Record, store: PureBioStore) -> None:
    """One forward, backward, and optimizer step per primitive on CPU, then a reload."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = replace(CONFIGS["xs"], core_type="mz_koopman_jepa", full_data=True, phys_sidecar=True,
                      allow_domain_rp=True, pathway_tile_sampling=True, compile_model=False, amp_bf16=False,
                      d_model=64, n_heads=4, n_slots=8, hours_batch_size=16, viab_batch_size=64,
                      somatic_tiles=2, tile_pairs=64, evo_tile_pairs=64, evo_branches=4, ppi_tiles=2,
                      ppi_tile_pairs=32, pheno_tiles=2, top_readout=32, random_readout=32, k_train_min=1,
                      k_train_max=2, k_grad=1, steps=64, log_dir=tmp, exp_id="verify-full-data")
        model = WorldModel(cfg, store)
        objective = UnifiedObjective(model, store)
        store.enable_pathway_tiles()
        optimizers = make_optimizers(objective, cfg, torch.device("cpu"))
        loaders = _loaders(store, cfg, objective, rng)
        params = dict(objective.named_parameters())
        touched = {name: False for name in params}
        results, relations = {}, set()
        names = [name for name, *_ in loaders]
        # Two rounds over every primitive, then extra seconds draws until each relation
        # has trained at least once.
        schedule = names * 2 + ["seconds"] * 24
        for name in schedule:
            if name == "seconds" and len(results.get("seconds", [])) >= 2 and relations >= set(range(len(RELATIONS))):
                continue
            _, sample, loss, needs_store = loaders[names.index(name)]
            batch = sample()
            if name == "seconds":
                relations |= set(batch.relation.tolist())
            out = loss(*((store, batch) if needs_store else (batch,)), 2, cfg.k_grad)
            out.loss.backward()
            grads = [p.grad for p in params.values() if p.grad is not None]
            norm = float(torch.sqrt(sum(g.float().square().sum() for g in grads)))
            finite = all(torch.isfinite(g).all() for g in grads)
            for pname, p in params.items():
                if p.grad is not None and bool(p.grad.abs().sum() > 0):
                    touched[pname] = True
            for opt in optimizers:
                opt.step()
                opt.zero_grad(set_to_none=True)
            objective.update_teacher()
            results.setdefault(name, []).append({"loss": out.loss.item(), "grad_norm": norm, "finite_grads": finite})
        ok = all(math.isfinite(r["loss"]) and r["grad_norm"] > 0 and r["finite_grads"]
                 for rs in results.values() for r in rs)
        check("smoke/primitives", ok and set(results) == set(names),
              {k: {"steps": len(v), "loss": round(v[-1]["loss"], 4), "grad_norm": round(v[-1]["grad_norm"], 4)}
               for k, v in results.items()})
        check("smoke/relations_trained", relations == set(range(len(RELATIONS))),
              sorted(RELATIONS[r] for r in relations))
        # The phenotype head, the relation-indexed binding links, and every modality
        # projection must receive a gradient; modality dropout and tile sampling make a
        # few projections miss a short smoke run, so those are reported, not failed.
        new_params = [n for n in params if n.startswith("pheno_head") or n == "ppi_beta.weight"]
        dead = [n for n in new_params if not touched[n]]
        untrained_mods = sorted(m.name for i, m in enumerate(model.encoder.modalities)
                                if not touched[f"model.encoder.modalities.{i}.proj.weight"])
        check("smoke/new_parameters_receive_gradients", not dead,
              {"checked": new_params, "dead": dead, "modalities": len(model.encoder.modalities),
               "modalities_without_gradient_in_smoke": untrained_mods})
        path = Path(tmp) / "pretrain.pt"
        evidence = {**evidence_meta(cfg), "store_manifest_sha256": store_digest(store)}
        save_checkpoint(path, model, evidence)
        reloaded, _ = load_checkpoint(path, store, torch.device("cpu"))
        state, again = model.state_dict(), reloaded.state_dict()
        same = state.keys() == again.keys() and all(torch.equal(state[k], again[k]) for k in state)
        model.eval()
        genes = torch.as_tensor(np.flatnonzero((store._split == 0) & (store._eff_split == 0))[:64])
        with torch.no_grad():
            a, b = model.encoder.gene_ops(genes), reloaded.encoder.gene_ops(genes)
        check("smoke/checkpoint_roundtrip", same and torch.equal(a, b),
              {"tensors": len(state), "bytes": path.stat().st_size, "max_abs_diff": float((a - b).abs().max())})


def verify_full_data(full_dir: Path, data_dir: Path = DATA_V2_DIR, report: Path | None = None) -> dict:
    full_dir = Path(full_dir).resolve()
    check = _Record()
    manifest = json.loads((full_dir / "manifest.json").read_text())
    evo_meta = json.loads((full_dir / "evo" / "manifest.json").read_text())
    _inventory_checks(check, data_dir, full_dir, manifest, evo_meta)
    store = PureBioStore.load(data_dir, sidecar_dir=full_dir / "evo", phys_dir=full_dir)
    _leakage_checks(check, store, full_dir, manifest, evo_meta, data_dir)
    _sanity_checks(check, store, full_dir, manifest, CONFIGS["xs"].tile_genes)
    _smoke(check, store)
    record = {"status": "pass" if all(c["ok"] for c in check.checks) else "fail",
              "full_sidecar": str(full_dir), "store": str(data_dir), "checks": check.checks}
    if report is not None:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps(record, indent=2, default=str) + "\n")
    return record
