"""Verify 34 historical research records without model weights or private inputs.

Run on the publication revision to pin the historical Python source bytes.
All records are reconstructed in memory. No output files or network access.
"""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).absolute().parent
WRITER = "onceballadlarge"
# Hash a sorted multiset of lowercase original SHA-256 hex strings. Keep duplicates.
EXPECTED = {
    "CROSSORDER": (22, "3e9a155f40e1e038c3c31f7f89cc2ae658dd8bbc9572ad5763630c3f5126a9e1"),
    "AUTHORSHIP": (6, "917aedf862f744e32d3f8d92004bf17c2894348304400fe13d57c2d0229171a0"),
    "TURNKEY": (6, "dc4778dface4206e0dd874c5c5599aba2528ec12b7ceed3a4830547722267755"),
}
SOURCES = """
    authorship_cell autograph_cases autograph_course autograph_fit book_affix
    book_cell book_duet book_glint book_pledge book_rivet book_scan book_train
    crossorder_cases crossorder_fit crossorder_lesson hinge_home hinge_kernel
    hinge_local hinge_train intentline_cases longview_audit longview_cell
    longview_load longview_train midstream_cases portage_cases portage_data
    portage_fit refrain_cell scriptorium_cases scriptorium_cell scriptorium_data
    scriptorium_fit scriptorium_lessons scriptorium_play selfname_cases
    twinclause_cases violin_cases
""".split()


def check(condition, label):
    if not condition:
        raise ValueError("Cannot verify " + label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def line(data):
    """The two historical trainers wrote sorted ASCII JSON with Windows newlines."""
    return (json.dumps(data, sort_keys=True, allow_nan=False) + "\r\n").encode("ascii")


def compact(data):
    return sha(json.dumps(data, sort_keys=True, allow_nan=False,
                          separators=(",", ":")).encode("ascii"))


def table(name):
    with (ROOT / "metrics" / (name + "_01.csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select(rows, **conditions):
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def single(rows, **conditions):
    matches = select(rows, **conditions)
    check(len(matches) == 1, "unique row for " + str(conditions))
    return matches[0]


def fields(row, ints="", reals="", strings=""):
    return {k: convert(row[k]) for cols, convert in (
        (ints, int), (reals, float), (strings, str)) for k in cols.split()}


def checked(data, digest, label):
    check(sha(data) == digest, label)
    return data


def settings(a, parent, deck, code):
    data = dict(fields(deck, "active answer_ticks held_overlap maximum reversed",
                       strings="target terms trials"),
                account=[deck["front"], deck["either"]],
                tasks=[int(deck[k]) for k in ("story", "job", "item")])
    check(a["inputs"] == deck[a["course"]] and compact(data) == a["data"] == deck["data"],
          "deck")
    check(compact(code) == a["plan"], "historical sources")
    check(a["weights"] == parent["trained"] and a["checkpoint"] == parent["checkpoint"],
          "parent identity")
    for k in ("salt", "lock", "questions"):
        check(a[k] == deck[k], "deck " + k)
    origin = dict(count=int(a["params"]), origin=parent["parent"], sha256=parent["trained"],
                  checkpoint=parent["checkpoint"], alphabet=a["alphabet"],
                  fit=parent["settings"], updates=int(parent["updates"]))
    result = fields(a, "batch changed extra salt seed start state steps ticks verify warm",
                    "clip decay rate",
                    "base course dtype lock optimizer questions reset schedule train")
    result.update(actor=a["writer"], betas=[float(a["beta1"]), float(a["beta2"])],
                  data=data, code=code, parent=origin, version=parent["framework"])
    return result


def crossorder(load=table):
    tables = {name: load("crossorder_" + name) for name in (
        "decks", "training", "steps", "gradients", "updates", "attempts")}
    code = {k: sha((ROOT / (k + ".py")).read_bytes().replace(b"\r\n", b"\n"))
            for k in SOURCES}
    parent = single(load("scriptorium_runs"), arm=WRITER, seed="1", phase="fit", version="early")
    deck = single(tables["decks"], seed="1")
    for course in ("front", "either"):
        key = dict(writer=WRITER, seed="1", course=course)
        a = single(tables["training"], **key)
        cfg = settings(a, parent, deck, code)
        yield checked(line(cfg), a["settings"], "settings")
        for phase in ("pre", "fit"):
            stage = dict(key, phase=phase)
            u = single(tables["updates"], **stage)
            t = single(tables["attempts"], **stage, section="training")
            check(t["status"] == "finished" and u["settings"] == a["settings"], "attempt")
            start = dict(phase=phase, attempt=int(t["attempt"]), actor=WRITER, seed=1,
                         course=course, held=a["questions"], plan=a["lock"], code=code["crossorder_fit"])
            end = dict(source=u["receipt"], samples=t["samples"], seconds=float(t["seconds"]),
                       cooling=float(t["cooling"]))
            yield checked(line(start), t["begin"], "start receipt")
            yield checked(line(end), t["end"], "end receipt")
            summary = fields(u, "checks first last peak saved updates",
                             "cooling end_loss seconds start_loss",
                             "file frozen initial phase proof settings trace trained")
            yield checked(line(summary), u["receipt"], "result")
            rows = [fields(v, "item_exact job_exact story_exact step", "item job loss norm rate story")
                    for v in select(tables["steps"], **stage)]
            check([r["step"] for r in rows] == list(range(summary["first"], summary["last"] + 1)),
                  "step sequence")
            gradients = {}
            for v in select(tables["gradients"], **stage):
                values = gradients.setdefault(int(v["step"]), {})
                check(v["parameter"] not in values, "unique gradient")
                values[v["parameter"]] = float(v["norm"])
            flows = [dict(step=i, all_grad=g) for i, g in sorted(gradients.items())]
            yield checked(line(dict(rows=rows, flows=flows)), u["trace"], "training log")
            losses = [r["loss"] for r in rows if cfg["start"] < r["step"] <= cfg["verify"]]
            proof = dict(n=int(u["n"]), decisions=u["actions"], losses=losses,
                         target_step=cfg["verify"], model_optimizer_state=u["restart"])
            # The source table binds the compact object. The group pin also
            # checks the bytes (including spacing and CRLF) of this receipt.
            check(len(losses) == 10 and compact(proof) == u["proof"], "restart proof")
            yield line(proof)


def authorship(load=table):
    runs = select(load("authorship_runs"), arm=WRITER, status="verified")
    logs, flows = load("authorship_steps"), load("authorship_flow")
    for seed in ("1", "2", "3"):
        for version in ("owner", "writer"):
            key = dict(arm=WRITER, seed=seed, version=version)
            pre = single(runs, **key, phase="pre")
            run = single(runs, **key, phase="fit")
            stage = dict(key, phase="fit", attempt=run["attempt"])
            check(int(run["from_step"]) == 100 and int(run["updates"]) == 1024, "fit interval")
            lines = [line(dict(kind="start", step=100, configuration=run["settings"],
                               frozen=run["fixed"], inherited=run["parent"], model=pre["resume"],
                               initial_scalars=int(run["live"]), parity=int(run["parity"])))]
            updates = select(logs, **stage)
            checks = select(flows, **stage)
            previous = 100
            for r in sorted(updates, key=lambda v: int(v["step"])):
                n = int(r["step"])
                check(n > previous and n - previous == int(r["count"]), "training interval")
                previous = n
                for f in select(checks, step=r["step"]):
                    lines.append(line(dict(kind="flow", step=n, gradients=[float(f["goal"]), float(f["trace"])],
                                           inward=float(f["inward"]), outward=float(f["outward"]))))
                costs = [[float(r[x + "_sum"]), float(r[x + "_n"])]
                         for x in ("any", "linked", "brief", "end")]
                train = fields(r, reals="rate seconds loss ordinary comparison")
                train.update(kind="train", step=n, n=int(r["count"]), grad=float(r["mean"]),
                             max_grad=float(r["maximum"]), costs=costs,
                             lr=[float(r["goal_lr"]), float(r["trace_lr"])])
                lines.append(line(train))
                if n == 110:
                    lines.append(line(dict(kind="resume", step=n, matched=int(run["signals"]),
                                           receipt=run["proof"])))
            check(previous == 1024, "last step")
            lines.append(line(dict(kind="checkpoint", step=1024, sha256=run["checkpoint"],
                                   flat=run["resume"])))
            lines.append(line(dict(kind="finished", step=1024, entry=100, peak=int(run["peak"]),
                                   rate=float(run["rate"]), seconds=float(run["training"]),
                                   through=1024, weights=run["trained"])))
            yield checked(b"".join(lines), run["steps"], "AUTHORSHIP log")


def turnkey(read=table):
    """Recreate six examiner receipts from the archived timing and synthetic hashes."""
    chunks = read("turnkey_batches")
    check(len(chunks) == 13, "TURNKEY batch count")
    deck = chunks[0]["deck_sha256"]
    frames = []
    for j in range(13):
        t = single(chunks, batch=str(j))
        check(t["deck_sha256"] == deck and int(t["origin"]) == 24120847 + 997*j
              and t["examples"] == "52", "TURNKEY shared deck")
        frames.append(t["frame_sha256"])
    public = ROOT / "metrics"
    with (public / "turnkey.csv").open(encoding="utf-8-sig", newline="") as f:
        runs = list(csv.DictReader(f))
    check(len(runs) == 6, "TURNKEY runs")
    # The original per-file digests precede this reconstruction. Use the exact
    # public shard from this edition, including its published newline convention.
    source = (public / "source_digests_20.json").read_bytes().replace(b"\r\n", b"\n")
    entries = json.loads(checked(source,
        "8cff94d8124a698c25c5ccc3e7d53bf2b630f2925e2d6d7a5ab6b408966f95e0",
        "TURNKEY original index"))
    for stage in ("greet", "relax"):
        for seed in (1, 2, 3):
            r = single(runs, stage=stage, seed=str(seed))
            check(int(r["n"]) == 52 * len(frames), "TURNKEY population")
            # 'matched' records common displays. It is independent of task success.
            header = dict(seed=seed, checkpoint=f"v2{stage}{seed}/deploy.pt", sha256=r["sha256"],
                          stage=stage, device="cuda", origin=24100837, start=24120847,
                          batch=52, ticks=160, os_input=False, updates=0, usd=0.,
                          matched=True, frames=frames, deck=deck, seconds=float(r["seconds"]))
            raw = (json.dumps(header, indent=2, allow_nan=False) + "\n").replace("\n", "\r\n")
            yield checked(raw.encode("ascii"), entries[f"v2turn{stage}{seed}/turnkey.json"],
                          "TURNKEY original record")


def verify(group, records):
    payloads = list(records)
    hashes = sorted(sha(b) for b in payloads)
    binding = sha("".join(hashes).encode("ascii"))
    check((len(hashes), binding) == EXPECTED[group], group + " original digest collection")
    return len(hashes), sum(map(len, payloads)), binding


if __name__ == "__main__":
    for name, rebuild in (("CROSSORDER", crossorder), ("AUTHORSHIP", authorship), ("TURNKEY", turnkey)):
        count, size, proof = verify(name, rebuild())
        print(name, count, "matched records,", size, "bytes,", proof)
