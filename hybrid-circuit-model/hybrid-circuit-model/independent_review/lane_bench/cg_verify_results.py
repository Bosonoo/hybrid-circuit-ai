"""Offline consistency checks. No PyTorch, private data, network or model files needed."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
SEEDS = (1, 2, 3)
ARMS = ("M", "H")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def read(name, arm, seed):
    path = ROOT / name / f"{arm}_s{seed}.json"
    row = json.loads(path.read_text(encoding="utf-8"))
    require(row["arm"] == arm and row["seed"] == seed, str(path))
    return row


def rate(value, n):
    hits = n * value / 100.
    require(0 <= value <= 100 and abs(hits - round(hits)) < 1e-6, (value, n))


def training(log, arm, seed, n):
    require((log["arm"], log["seed"], log["updates"], log["batch"]) == (arm, seed, n, 128), "training identity")
    require(log["lr"] == (.005 if arm == "M" else .0005), "wrong initial learning rate")
    require(log["seconds"] > 0 and math.isfinite(log["seconds"]), "elapsed time")
    require([u for u, _ in log["log"]] == list(range(50, n + 1, 50)), "training log gap")
    require(all(0 < x < 100 for _, x in log["log"]), "invalid training loss")
    return n


def skills(s):
    require(s["n"] == 234 and 0 < s["held_out_bits"] < 100, "old skills")
    for key in ("names_subject_from_rest", "follow_up_names_subject"):
        rate(s[key], s["n"])


def facts(row):
    skills(row["old"])
    for v in row["facts"].values():
        rate(v, 512)
    for name in ("FT1_held_d0", "FT1_held_d1", "FT1_held_d2", "FT1_held_d6", "FT1_held_d12",
                 "FT1_made_d0", "FT1_made_d1", "FT1_made_d2", "FT2_newest", "FT2_old",
                 "FT3_kept", "FT4_dont_know", "FT4_invented", "FT6_after_restart", "full_wipe"):
        require(name in row["facts"], name)


def routing(probe, revision):
    require(probe["reference"] == revision["wording"], "CF4 reference")
    require(probe["graph"] == revision["graph"], "CF4 inference mode")
    splits = []
    for tag in ("ordinary", "sixth"):
        record = probe["forms"][tag]
        t, fields = record["total"], record["fields"]
        require(t["n"] == 512 and len(fields) == 8, "CF4 dimensions")
        splits.append([f["n"] for f in fields])
        for key, total in t.items():
            require(total == sum(f[key] for f in fields), ("CF4 field total", key))
        for f in fields + [t]:
            n = f["n"]
            require(n > 0 and set(f) == set(t), "CF4 field coverage")
            require(all(type(v) is int and 0 <= v <= n for v in f.values()), "CF4 counts")
            for keys in (("right", "none", "wrong"), ("no_shared", "no_shared_none", "no_shared_wrong"),
                         ("no_trace", "no_trace_none", "no_trace_wrong"),
                         ("exact", "miss_storage", "miss_route", "miss_after")):
                require(sum(f[k] for k in keys) == n, ("CF4 partition", keys))
            require(f["ready_exact"] + f["miss_after"] == f["ready"] <= min(f["stored"], f["right"]),
                    "CF4 storage and read")
            require(f["miss_storage"] <= n - f["stored"] and f["miss_route"] <= f["stored"] - f["ready"],
                    "CF4 error classes")
            require(f["ready_exact"] <= f["exact"] <= f["value"], "CF4 exact and value")
        for key in ("value", "exact"):
            require(100 * t[key] / t["n"] == revision["wording"][tag + "_" + key],
                    ("CF4 reproduction", tag, key))
        require(t["different"] == 0, ("CF4 live readout mismatch", tag))
    require(splits[0] == splits[1], "CF4 paired fields")


def long_trace(traced, recorded):
    require(traced["original"] == traced["score"] == recorded, "CF5 reproduction")
    t, fields = traced["total"], traced["fields"]
    require(len(fields) == 8 and t["known"] == 6 * 128 and t["unknown"] == 2 * 128, "CF5 coverage")
    for k in t:
        require(t[k] == sum(field[k] for field in fields), ("CF5 total", k))
    for f in fields + [t]:
        expected = 1024 if f is t else 128
        require(f["known"] + f["unknown"] == expected, "CF5 field sizes")
        require(all(type(v) is int and 0 <= v <= expected for v in f.values()), "CF5 range")
        require(f["known"] == sum(f[k] for k in ("success", "miss_write", "miss_later",
                                                     "miss_select", "miss_reply")), "CF5 miss accounting")
        require(f["lost"] <= f["write"] <= f["known"] and f["miss_later"] <= f["lost"], "CF5 retention")
        require(f["miss_write"] <= f["known"] - f["write"], "CF5 write failure")
        require(f["miss_select"] <= f["query"] - f["ready"], "CF5 selection failure")
        require(f["no_spell"] <= f["miss_reply"] <= f["ready"] <= min(f["selected"], f["query"]),
                "CF5 response failure")
        require(f["unknown_ready"] <= min(f["empty"], f["unknown_selected"]) <= f["unknown"],
                "CF5 unknowns")
    require(100 * t["declined"] / 256 == recorded["unknown"], "CF5 abstention counts")
    named = round(recorded["known"] * 768 / 100)
    stale = round(recorded["stale"] * 256 / 100)
    require(named - stale <= t["success"] <= named, "CF5 known counts")
    require(100 * traced["all_right"] / 128 == recorded["all_eight"], "CF5 all-eight")
    require(0 <= traced["both"] <= min(traced["all_right"], traced["all_ready"]) <= 128,
            "CF5 session counts")
    require(traced["all_right"] + traced["all_ready"] - traced["both"] <= 128, "CF5 joint counts")


def four_owner_mean(owners, value):
    # Explicit order, including on versions with compensated floating-point sum.
    a, b, c, d = [value(owners[str(i)]) for i in range(4)]
    return (a + b + c + d) / 4


def check_seed(arm, seed, revised):
    cf1 = read("cg_native_facts", arm, seed)
    for recipe in ("base", "fixed", "fresh"):
        facts(cf1[recipe])
    updates = sum(training(cf1[tag]["train"], arm, seed, 1000) for tag in ("fixed", "fresh"))
    cf2 = read("cg_native_sleep", arm, seed)
    before = cf2["before"]
    require(cf1["fresh"]["facts"]["FT1_held_d0"] == before["immediate"], "CF1/CF2 immediate mismatch")
    for k, v in before["old"].items():
        require(math.isclose(v, cf1["fresh"]["old"][k], abs_tol=.00001), ("CF1/CF2 mismatch", k))
    owners = cf2["owners"]
    require(set(owners) == {"0", "1", "2", "3"}, "missing owner")
    for o, item in owners.items():
        nights = dict(one=300)
        if int(o) < 2:
            nights.update(changes=300, replay=300)
        if int(o) == 0:
            nights.update(extra100=100, extra600=600)
        require(set(item) == set(nights) | {"prior"}, "missing night or extra arm")
        for name, n in nights.items():
            night = item[name]
            updates += training(night["train"], arm, seed, n)
            m = night["morning"]
            rate(m["SL1"], 16)
            rate(m["SL1b"], 8)
            if name in ("replay", "changes"):
                rate(m["SL4_changed"], 8)
                rate(m["SL4_kept"], 8)
            else:
                rate(m["SL3_newest"], 6)
                rate(m["SL3_first"], 6)
            if n == 300:
                skills(night["after"]["old"])
                rate(night["after"]["immediate"], 512)
    require(updates == 5100, "expected 2000 fact and 3100 sleep updates per model seed")
    s = cf2["summary"]
    require(s["prior"] == four_owner_mean(owners, lambda r: r["prior"]["SL1"]), "CF2 prior")
    require(s["immediate"] == four_owner_mean(owners, lambda r: r["one"]["after"]["immediate"]),
            "CF2 immediate")
    for key, value in s["old"].items():
        require(value == four_owner_mean(owners, lambda r: r["one"]["after"]["old"][key]), key)
    for key in ("SL1", "SL1b", "SL3_newest", "SL3_first"):
        require(s[key] == four_owner_mean(owners, lambda r: r["one"]["morning"][key]), key)
    for arm2 in ("replay", "changes"):
        for key in ("SL4_changed", "SL4_kept"):
            require(s[arm2 + "_" + key] ==
                    sum(owners[o][arm2]["morning"][key] for o in ("0", "1")) / 2, key)
    if revised:
        row = read("cg_hold_revision", arm, seed)
        facts(row)
        require(row["train"]["records"] == 8192 and row["train"]["updates"] == 1000, "gate training")
        require(row["wording"]["ordinary_value"] == row["facts"]["FT1_held_d0"], "wording mismatch")
        for v in row["wording"].values():
            rate(v, 512)
        routing(read("cg_route_probe", arm, seed), row)
    for variant in (("fresh", "r1") if revised else ("fresh",)):
        data = read(f"cg_stream_check/{variant}", arm, seed)
        require(data["variant"] == variant and len(data["conversation"]["rounds"]) == 5, "stream variant")
        b = data["session"]
        require(b["n"] == 128, "session count")
        for k, n in dict(known=6, newest=2, stale=2, kept=4, unknown=2, all_eight=1,
                         exact_answers=8, exact_sessions=1).items():
            rate(b[k], 128 * n)
        require(math.isclose(6 * b["known"], 2 * b["newest"] + 4 * b["kept"]), "mixed score mismatch")
        require(b["exact_sessions"] <= b["all_eight"] <= min(b["known"], b["unknown"]), "session totals")
        if variant == "r1":
            long_trace(read("cg_session_probe", arm, seed), b)
    return updates


def main():
    revised = any((ROOT / "cg_hold_revision").glob("?_s*.json"))
    require(revised, "missing the registered revision")
    total = sum(check_seed(arm, seed, revised) for arm in ARMS for seed in SEEDS)
    for variant in (("fresh", "r1") if revised else ("fresh",)):
        chat = json.loads((ROOT / "cg_chat" / f"{variant}.json").read_text(encoding="utf-8"))
        require(chat["variant"] == variant and tuple(r["seed"] for r in chat["seeds"]) == SEEDS, "chat seeds")
        require(all(r["replies"] == 4 and r["restart"] and r["full_clear"] for r in chat["seeds"]), "chat smoke")
    print(f"Verified {total:,} CF1+CF2 updates, matched starts, counts, owner means, sessions and local smoke tests.")
    if revised:
        for label in ("viewer", "viewer_signal"):
            gui = json.loads((ROOT / "cg_chat" / f"{label}.json").read_text(encoding="utf-8"))
            require(gui["variant"] == "r1" and tuple(r["seed"] for r in gui["seeds"]) == SEEDS, "viewer seeds")
            for row in gui["seeds"]:
                require(row["replies"] == 4 and row["dog_reads"] == 2, "viewer turns")
                for k in ("same_replies", "displayed_words", "observer_unchanged", "restart", "clear", "controls"):
                    require(row[k] is True, k)
                if label == "viewer_signal":
                    require(row["spelling_labels"] and row["question_signals"] == 2, "spelling signal")
        print("Also verified 6,000 gate updates, wording tests, selections, 768 traced sessions and viewer checks.")


if __name__ == "__main__":
    main()
