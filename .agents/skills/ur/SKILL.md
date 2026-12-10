---
name: ur
description: Use ur to branch research workspaces, queue and run commands across named compute resources (CPU/GPU) without collisions, mount read-only run artifacts zero-copy, merge diffs across branches, record node outcomes, and inspect linked agent transcripts. Use when working in a project with `.ur/config.toml` or when asked to manage research branches, runs, or resource slots with `ur`.
---

# ur

`ur` tracks experiment branches (`n0, n1, ...`), queues runs across named compute resources (`r1, r2, ...`), and links agent transcripts automatically.

## Core Loop

1. **Initialize once** (project root):
   ```sh
   ur init
   ```
   Creates `.ur/config.toml` with detected CPU/GPU slots and snapshots `n0`.

2. **Branch an isolated workspace**:
   ```sh
   WS=$(ur fork)              # forks latest supported node (or n0); or `ur fork n3 --name exp-a`
   cd "$WS"
   ```

3. **Edit and run on a named resource** (no slot collisions across parallel workers):
   ```sh
   ur run -r gpu -- python bench.py --width 512
   ur submit -r gpu -p 10 --coord width=512 -- python bench.py --width 512
   ur wait                    # waits for active runs in this workspace (or `ur wait r1 r2 --any`)
   ur jobs                    # view queued, running, and completed runs
   ur output r1 --tail 40     # inspect combined stdout/stderr log
   ur kill r2                 # stop a queued or running job cleanly
   ```
   `ur submit` auto-snapshots dirty workspace edits into an immutable `open` node (`n<k>`) and returns immediately, so you can keep editing while `r<m>` runs against the exact snapshot.

4. **Report structured metrics and heavy outputs inside any script**:
   - Write a JSON object to `$UR_METRICS` **or** simply print a JSON object at the end of stdout (captured automatically in `run.json` and shown in `ur log` / `ur jobs`).
   - Write generated datasets, binaries, or large outputs to `$UR_ARTIFACTS` (sealed read-only after exit; removed if empty).
   - Mount any previous run's artifacts zero-copy in a workspace or single run (excluded from git snapshots):
     ```sh
     ur mount r1 data/derived
     ur submit -r cpu --mount data/derived=r1 -- python analyze.py
     ```

5. **Record outcomes, merge branches, and audit history**:
   ```sh
   ur save supported "1.8x faster kernel, passes invariants" --tag kind=kernel
   ur save not_supported "diverges at high stiffness"
   ur mark n4 supported "confirmed across seeds"
   ur apply n3                # 3-way merge n3's diff & mounts; next save records multi-parent DAG
   ur reset                   # restore files & mounts to head (or `ur reset n2`)
   ur diff n1 n4 --stat
   ur log --limit 20
   ur status
   ur trace n4 --limit 15 --grep "stiffness"
   ur export n4               # materialize n4 back into project root (or `ur export n4 ./out-dir`)
   ```

## Command Reference

```
ur init                                            detect hardware, write .ur/config.toml, snapshot n0
ur fork [<node>] [--name <wid>]                    materialize a node into an isolated workspace
ur save [<status>] [<note>] [--tag k=v ...]        snapshot workspace or update head (open|supported|not_supported)
ur mark <node> <status> [<note>] [--tag k=v ...]   update any node's status, note, or tags
ur diff [<a>] [<b>] [--stat]                       git diff between nodes or head vs working tree
ur apply <node>                                    3-way merge node changes & mounts into workspace
ur reset [<node>]                                  restore workspace files & mounts (default: head)
ur mount <run_id> <rel_path>                       symlink runs/<rid>/artifacts read-only into workspace
ur export <node> [<dest>]                          materialize node files & mounts (default dest: project root)
ur status [--json]                                 context-aware workspace or project overview
ur log [--status ...] [--limit N] [--json]         1-line-per-node graph history
ur submit [-r RES] [-p PRI] [--timeout S]          queue command on resource pool, return immediately
          [--coord k=v ...] [--mount p=r ...] [--node N] -- <cmd>
ur run [same flags] -- <cmd>                       submit and wait; exit with command exit code
ur jobs [--resource RES] [--status ST] [--limit N] [--json]
ur wait [<rid>...] [--any] [--timeout S] [--json]
ur kill <rid>...
ur output <rid> [--tail N]
ur trace <node_or_run> [--limit N] [--grep RE] [--json]
```

## Python API (REPL Environments)

```python
import ur

p = ur.open(".")                           # works from project root or any workspace
ws = p.fork("n0")                          # materialize isolated workspace
r = ws.submit("python bench.py", resource="gpu", priority=5, coords={"n": 1024})
(done,) = p.wait([r])                      # done.status, done.metrics, done.artifacts_dir
ws.mount(done.id, "derived")               # zero-copy read-only mount
n = ws.save("confirmed speedup", status="supported")
p.trace(n.id, limit=10)                    # normalized turns from linked agent transcript
```
