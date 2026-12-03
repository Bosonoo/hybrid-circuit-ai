"""Run the language experiment, stage by stage (see lang/README.md and lang/RUN_HANDOFF.md).

    python -I lang/run_all.py --download      first time: also fetches the text (19.4 MB)
    python -I lang/run_all.py                 afterwards
    python -I lang/run_all.py --status        show progress and refresh the report; runs nothing

Finished stages are skipped and a stopped circuit run carries on from its checkpoint, so
the same command picks the experiment up after any stop. Only one copy runs at a time.

    <out-dir>/lang_logs/launcher.log     what the launcher did and when
    <out-dir>/lang_logs/<stage>.log      each stage's own output
    <out-dir>/lang_<stage>.json          each stage's results
    <out-dir>/lang_summary.json          the pass marks, as data
    <out-dir>/lang_report.md             the report, rewritten after every stage
"""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parents[2] / "data"          # beside the git repo, not inside it

TEXT_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
TEXT_BYTES = 19_447_282                  # checked on 2 Dec 2026; licence CDLA-Sharing-1.0
TEXT_PATH = DATA / "tinystories" / "TinyStories-valid.txt"

SCALES = {
    # stage sizes; "tiny" exists only to test the plumbing in a few minutes
    "full": dict(pilot=2048, main=4096, passes=3.0, batch=256, eval_chars=300_000, seeds=(42, 43, 44), dry=40),
    "tiny": dict(pilot=256, main=384, passes=1.0, batch=64, eval_chars=20_000, seeds=(42, 43), dry=10),
}
MARK_GAP, MARK_STEP = 0.5, 0.1           # the pass marks (lang/README.md)
CODE = ["lang/chars.py", "lang/circuit_lm.py", "lang/train.py", "lang/baselines.py", "lang/run_all.py",
        "model/gpu_circuit.py", "model/circuit.py"]
LOG = None                               # launcher.log, set in main()


def say(msg=""):
    print(msg, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as f:
            for line in str(msg).splitlines() or [""]:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {line}\n")


def code_hashes():
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16] for f in CODE}


# ---------------------------------------------------------------- one copy at a time, and no sleeping

def pid_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    k = ctypes.windll.kernel32
    handle = k.OpenProcess(0x1000, False, int(pid))            # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    k.GetExitCodeProcess(handle, ctypes.byref(code))
    k.CloseHandle(handle)
    return code.value == 259                                   # STILL_ACTIVE


def running_copy(lock):
    """The process number of a launcher that is already running here, or None."""
    try:
        held = json.loads(lock.read_text())
    except (OSError, ValueError):
        return None
    return held if held.get("pid") != os.getpid() and pid_alive(held.get("pid", -1)) else None


def stay_awake():
    """Ask Windows not to go to sleep while this process runs. It ends when the process ends."""
    if os.name != "nt":
        return False
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001))   # continuous | system required


# ---------------------------------------------------------------- the text

def fetch_text(path, url=TEXT_URL, expected=TEXT_BYTES):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if tmp.stat().st_size != expected:
        size = tmp.stat().st_size
        tmp.unlink()
        raise SystemExit(f"the download was {size:,} bytes, not the expected {expected:,}: stopped, nothing kept")
    tmp.replace(path)


# ---------------------------------------------------------------- stages and results

def stages(scale, passes=None):
    s = SCALES[scale]
    common = ["--passes", str(passes or s["passes"]), "--batch", str(s["batch"]), "--eval-chars", str(s["eval_chars"])]
    out = [("dryrun", "train.py", ["--nodes", str(s["pilot"]), "--max-updates", str(s["dry"]), "--seed", "42"] + common),
           ("pilot_circuit", "train.py", ["--nodes", str(s["pilot"]), "--seed", "42"] + common),
           # the ceiling gets two learning rates in the pilot; the better one is its ceiling and is used for the main runs
           ("pilot_ceiling", "baselines.py", ["--match-nodes", str(s["pilot"]), "--seed", "42", "--lr", "0.002"] + common),
           ("pilot_ceiling_b", "baselines.py", ["--match-nodes", str(s["pilot"]), "--seed", "42", "--lr", "0.005"] + common),
           ("dryrun_main", "train.py", ["--nodes", str(s["main"]), "--max-updates", str(max(4, s["dry"] // 2)), "--seed", "42"] + common)]
    for seed in s["seeds"]:
        out.append((f"main_circuit_s{seed}", "train.py", ["--nodes", str(s["main"]), "--seed", str(seed)] + common))
        out.append((f"main_ceiling_s{seed}", "baselines.py", ["--match-nodes", str(s["main"]), "--seed", str(seed)] + common))
    return out


def load(out_dir, name):
    path = out_dir / f"lang_{name}.json"
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except ValueError:
        return None                                            # being written right now


def is_done(result, name):
    return bool(result) and (result.get("finished") or name.startswith("dryrun")) and not result.get("failed")


def marks(circuit, ceiling):
    """The pass marks for one circuit run against its ceiling (lang/README.md)."""
    floor, c, top = circuit["floor"]["letter_pairs"], circuit["held_out_bits"], ceiling["held_out_bits"]
    gap, gained = floor - top, floor - c
    half = circuit.get("held_out_bits_half_step")
    return dict(floor=floor, circuit=c, ceiling=top, ceiling_learning_rate=ceiling["config"]["lr"],
                gap_closed=gained / gap if gap > 0 else None,                   # None: the ceiling is not below the floor
                beats_floor=c < floor,
                closes_half_the_gap=gained / gap >= MARK_GAP if gap > 0 else None,
                step_halving_change=None if half is None else abs(half - c),
                step_halving_allowed=MARK_STEP * max(gained, 0.0),
                step_halving_ok=None if half is None else abs(half - c) <= MARK_STEP * max(gained, 0.0))


def pilot_ceiling(out_dir):
    """The better of the pilot's two ceiling runs."""
    runs = [r for r in (load(out_dir, "pilot_ceiling"), load(out_dir, "pilot_ceiling_b")) if r and r.get("finished")]
    return min(runs, key=lambda r: r["held_out_bits"]) if runs else None


def pairs(out_dir, scale):
    """(label, circuit result, ceiling result) for the pilot and each main seed."""
    out = [("pilot", load(out_dir, "pilot_circuit"), pilot_ceiling(out_dir))]
    return out + [(f"main seed {s}", load(out_dir, f"main_circuit_s{s}"), load(out_dir, f"main_ceiling_s{s}"))
                  for s in SCALES[scale]["seeds"]]


def yn(b):
    return "n/a" if b is None else ("yes" if b else "NO")


def summary(out_dir, scale, show=True):
    rows, seeds = {}, SCALES[scale]["seeds"]
    for label, circuit, ceiling in pairs(out_dir, scale):
        if circuit and ceiling and circuit.get("finished") and circuit.get("held_out_bits") is not None:
            rows[label] = dict(marks(circuit, ceiling), nodes=circuit["nodes"], links=circuit["links"],
                               minutes=circuit["seconds"] / 60, sample=circuit.get("sample"))
    mains = [r for k, r in rows.items() if k.startswith("main")]
    done = dict(runs=rows, all_main_seeds_done=len(mains) == len(seeds),
                all_marks_on_all_seeds=len(mains) == len(seeds) and all(
                    r["beats_floor"] and r["closes_half_the_gap"] and r["step_halving_ok"] for r in mains))
    (out_dir / "lang_summary.json").write_text(json.dumps(done, indent=2))
    if show and rows:
        say("\n  run            nodes   floor  circuit  ceiling  gap closed  beats floor  half the gap  step check")
        for label, r in rows.items():
            closed = "n/a" if r["gap_closed"] is None else f"{r['gap_closed'] * 100:.1f}%"
            say(f"  {label:13s} {r['nodes']:6d}  {r['floor']:6.3f}  {r['circuit']:7.3f}  {r['ceiling']:7.3f}  "
                f"{closed:>10s}  {yn(r['beats_floor']):>11s}  {yn(r['closes_half_the_gap']):>12s}  "
                f"{yn(r['step_halving_ok']):>10s}")
        say("  (bits per character on held-out text: lower is better; n/a = the ceiling did not get below the floor)")
    return done


def stage_states(out_dir, scale, passes, lock):
    """[(stage, state)] where state is done / part done / running / not started / FAILED."""
    running = None
    if running_copy(lock) and LOG is not None and LOG.exists():
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        started = [ln for ln in lines if "] started " in ln]
        if started:
            name = started[-1].split("[", 1)[1].split("]", 1)[0]
            if not any(f"[{name}] finished" in ln for ln in lines[lines.index(started[-1]):]):
                running = name
    out = []
    for name, _, _ in stages(scale, passes):
        r = load(out_dir, name)
        if r and r.get("failed"):
            state = "FAILED: " + r["failed"]
        elif is_done(r, name):
            state = "done"
        elif name == running:
            state = "running" + (f" ({r['updates']} of {r['planned_updates']} updates saved)" if r else "")
        elif r:
            state = f"part done ({r.get('updates', 0)} of {r.get('planned_updates', '?')} updates), not running"
        else:
            state = "not started"
        out.append((name, state))
    return out


def write_report(out_dir, scale, passes, text, lock):
    """lang_report.md: everything in the result files, laid out for reading. Written by this code only."""
    done = summary(out_dir, scale, show=False)
    s = SCALES[scale]
    L = ["# Language experiment: report", "",
         f"Written by `lang/run_all.py` on {time.strftime('%Y-%m-%d at %H:%M')} from the result files. "
         "Do not edit it by hand: `run_all.py --status` rewrites it.", "",
         "Scores are bits per character on held-out text. Lower is better.", "", "## Where it stands", ""]
    states = stage_states(out_dir, scale, passes, lock)
    L += [f"- `{name}`: {state}" for name, state in states]
    n_done = sum(state == "done" for _, state in states)
    L += ["", f"{n_done} of {len(states)} stages are done." + ("" if scale == "full" else f" **Scale: {scale} (a plumbing test, not the experiment).**"), ""]

    L += ["## Results against the pass marks", "",
          "| Run | Nodes | Links | Floor | Circuit | Ceiling | Gap closed | 1. Beats the floor | 2. Closes half the gap | 3. Step check |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for label, r in done["runs"].items():
        closed = "n/a" if r["gap_closed"] is None else f"{r['gap_closed'] * 100:.1f}%"
        L.append(f"| {label} | {r['nodes']:,} | {r['links']:,} | {r['floor']:.3f} | {r['circuit']:.3f} | {r['ceiling']:.3f} | "
                 f"{closed} | {yn(r['beats_floor'])} | {yn(r['closes_half_the_gap'])} | {yn(r['step_halving_ok'])} |")
    if not done["runs"]:
        L.append("| (no circuit run has finished with its ceiling yet) | | | | | | | | | |")
    mains = [k for k in done["runs"] if k.startswith("main")]
    mark4 = (yn(done["all_marks_on_all_seeds"]) if done["all_main_seeds_done"]
             else f"not yet ({len(mains)} of {len(s['seeds'])} main seeds done)")
    L += ["", f"**4. Marks 1 to 3 hold on all {len(s['seeds'])} main seeds:** {mark4}", "",
          "\"Gap closed\" is (floor - circuit) / (floor - ceiling). The step check compares the score at the finest "
          "step the circuit trained on with the score at half that step, which it never trained on; the change may "
          "be at most 10% of what the circuit gained over the floor.", ""]

    L += ["## Step check in detail", "", "| Run | Steps per character: score | Change at the untrained step | Allowed |", "|---|---|---|---|"]
    for label, circuit, _ in pairs(out_dir, scale):
        if circuit and circuit.get("held_out_by_steps_per_char") and label in done["runs"]:
            by = ", ".join(f"{k}: {v:.3f}" for k, v in circuit["held_out_by_steps_per_char"].items())
            r = done["runs"][label]
            L.append(f"| {label} | {by} | {r['step_halving_change']:.3f} | {r['step_halving_allowed']:.3f} |")

    L += ["", "## After each pass over the text", "", "| Run | Model | Held-out score after each pass | Training minutes |", "|---|---|---|---|"]
    for label, circuit, ceiling in pairs(out_dir, scale):
        for kind, r in (("circuit", circuit), ("ceiling", ceiling)):
            if r and r.get("history"):
                hist = ", ".join(f"{h['held_out_bits']:.3f}" for h in r["history"])
                extra = f" (GRU, {r['hidden']:,} hidden, learning rate {r['config']['lr']})" if kind == "ceiling" else ""
                L.append(f"| {label} | {kind}{extra} | {hist} | {r['seconds'] / 60:.1f} |")

    L += ["", "## Speed and memory of the circuit runs", "", "| Stage | Characters per second | GPU memory used | GPU memory free at start |", "|---|---|---|---|"]
    for name, _, _ in stages(scale, passes):
        r = load(out_dir, name)
        if r and r.get("kind") == "circuit" and r.get("chars_per_second"):
            free = r.get("gpu_free_GB_at_start")
            L.append(f"| `{name}` | {r['chars_per_second']:,.0f} | {(r.get('peak_GB') or 0):.1f} GB | "
                     f"{'n/a' if free is None else f'{free:.1f} GB'} |")

    L += ["", "## What the models wrote", "", "Each was given \"Once upon a time\" and wrote 300 characters. Unedited.", ""]
    for label, circuit, ceiling in pairs(out_dir, scale):
        for kind, r in (("circuit", circuit), ("ceiling", ceiling)):
            if r and r.get("sample") and r.get("finished"):
                L += [f"**{label}, {kind}:**", "", "~~~", r["sample"], "~~~", ""]

    first = next((r for _, r, _ in pairs(out_dir, scale) if r), None) or load(out_dir, "dryrun") or {}
    L += ["## Settings and files", "",
          f"- Text: `{Path(text).name}`, {Path(text).stat().st_size:,} bytes" if Path(text).exists() else f"- Text: `{Path(text).name}` (not on disk)",
          f"- Scale `{scale}`: pilot {s['pilot']:,} nodes, main {s['main']:,} nodes, passes over the text: {passes or s['passes']:g}, seeds {list(s['seeds'])}",
          f"- PyTorch {first.get('torch', 'n/a')} on {first.get('gpu', 'n/a')}",
          "- Code fingerprints (first 16 characters of each file's SHA-256):"]
    L += [f"  - `{f}`: `{h}`" for f, h in code_hashes().items()]
    (out_dir / "lang_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return states


# ---------------------------------------------------------------- the launcher

def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch the text first if it is not there (19.4 MB)")
    ap.add_argument("--status", action="store_true", help="show progress and rewrite the report; run nothing")
    ap.add_argument("--text", default=str(TEXT_PATH))
    ap.add_argument("--scale", choices=list(SCALES), default="full")
    ap.add_argument("--out-dir", default=str(ROOT / "runs"))
    ap.add_argument("--ckpt-dir", default=str(DATA / "lang_runs"))
    ap.add_argument("--keep-going", action="store_true", help="run the main stages even if the pilot does not beat the floor")
    ap.add_argument("--passes", type=float, default=None, help="passes over the text for every stage (default 3)")
    a = ap.parse_args()
    text, out_dir = Path(a.text), Path(a.out_dir)
    logs = out_dir / "lang_logs"
    logs.mkdir(parents=True, exist_ok=True)
    lock = logs / "launcher.lock"

    if a.status:
        LOG = logs / "launcher.log"
        held = running_copy(lock)
        states = write_report(out_dir, a.scale, a.passes, text, lock)
        LOG = None                                              # a status check is not part of the run's log
        print(f"launcher: running (process {held['pid']}, started {held['started']})" if held else "launcher: not running")
        for name, state in states:
            print(f"  {name:18s} {state}")
        summary(out_dir, a.scale)
        print(f"\nreport: {out_dir / 'lang_report.md'}")
        return

    held = running_copy(lock)
    if held:
        raise SystemExit(f"The launcher is already running (process {held['pid']}, started {held['started']}). "
                         f"Nothing was started. Use --status to see how far it is.")
    lock.write_text(json.dumps(dict(pid=os.getpid(), started=time.strftime("%Y-%m-%d %H:%M"))))
    LOG = logs / "launcher.log"
    try:
        say(f"=== launcher started (process {os.getpid()}); scale {a.scale}; "
            f"passes {a.passes or SCALES[a.scale]['passes']:g}; sleep held off: {yn(stay_awake())} ===")
        if not text.exists():
            if not (a.download and text == TEXT_PATH):
                raise SystemExit(f"the text is not at {text}. Run again with --download to fetch it "
                                 f"({TEXT_BYTES / 1e6:.1f} MB from Hugging Face), or pass --text.")
            say(f"fetching {TEXT_URL}")
            fetch_text(text)
        say(f"text: {text} ({text.stat().st_size:,} bytes)")
        if a.scale == "full" and text == TEXT_PATH and text.stat().st_size != TEXT_BYTES:
            raise SystemExit(f"the text is {text.stat().st_size:,} bytes, not the expected {TEXT_BYTES:,}. Stopped.")

        for name, script, args in stages(a.scale, a.passes):
            done = load(out_dir, name)
            if is_done(done, name):
                say(f"[{name}] already done")
            else:
                cmd = [sys.executable, "-I", str(ROOT / "lang" / script), "--text", str(text), "--name", name,
                       "--out-dir", str(out_dir)] + args
                if script == "train.py":
                    cmd += ["--ckpt-dir", a.ckpt_dir]
                if name.startswith("main_ceiling") and pilot_ceiling(out_dir):
                    cmd += ["--lr", str(pilot_ceiling(out_dir)["config"]["lr"])]
                say(f"[{name}] started {time.strftime('%H:%M')}; log: {logs / (name + '.log')}")
                t0 = time.perf_counter()
                with open(logs / f"{name}.log", "a", encoding="utf-8") as log:
                    code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
                if code != 0:
                    write_report(out_dir, a.scale, a.passes, text, lock)
                    raise SystemExit(f"[{name}] stopped with an error (exit code {code}); see its log. Nothing after it was run.")
                done = load(out_dir, name)
                say(f"[{name}] finished in {(time.perf_counter() - t0) / 60:.1f} min: "
                    f"held-out {done['held_out_bits']:.3f} bits/char")
            write_report(out_dir, a.scale, a.passes, text, lock)

            if name.startswith("dryrun"):
                # a short timed run before each long stage, so a busy GPU is caught in a minute, not in hours
                chars = done["config"]["text_chars"] * 0.95
                s = SCALES[a.scale]
                est = (a.passes or s["passes"]) * chars / done["chars_per_second"] / 60
                what = "the pilot" if name == "dryrun" else "each main run"
                free = done.get("gpu_free_GB_at_start")
                say(f"[{name}] {done['chars_per_second']:,.0f} characters a second, {done['peak_GB']:.1f} GB used on the GPU"
                    + ("" if free is None else f" ({free:.1f} GB was free)") + f"; {what} should take about {est:.0f} min")
                slowest, need = (15_000, 4.5) if name == "dryrun" else (6_000, 8.0)
                if a.scale == "full" and (done["chars_per_second"] < slowest or done["peak_GB"] > 10.0
                                          or (free is not None and free < need)):
                    raise SystemExit(f"[{name}] slower, heavier or with less free GPU memory than planned "
                                     f"(needs {slowest:,} characters a second and {need} GB free). Something else is "
                                     f"probably using the GPU. Stopped before the long stage. Free the GPU, delete "
                                     f"lang_{name}.json in the results folder, and start again.")
            if name == "pilot_ceiling_b":
                pilot = summary(out_dir, a.scale)["runs"].get("pilot")
                if pilot and not pilot["beats_floor"] and not a.keep_going:
                    raise SystemExit("\nThe pilot circuit did not beat the letter-pair floor. Stopped before the main runs "
                                     "(--keep-going runs them anyway).")
        summary(out_dir, a.scale)
        write_report(out_dir, a.scale, a.passes, text, lock)
        say(f"\nall stages done; report: {out_dir / 'lang_report.md'}")
    except SystemExit as stop:
        if stop.code not in (None, 0):
            say(f"STOPPED: {stop.code}")
        raise
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
