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
    require(s["prior"] == sum(r["prior"]["SL1"] for r in owners.values()) / 4, "CF2 prior")
    require(s["immediate"] == sum(r["one"]["after"]["immediate"] for r in owners.values()) / 4,
            "CF2 immediate")
    for key, value in s["old"].items():
        require(value == sum(r["one"]["after"]["old"][key] for r in owners.values()) / 4, key)
    for key in ("SL1", "SL1b", "SL3_newest", "SL3_first"):
        require(s[key] == sum(r["one"]["morning"][key] for r in owners.values()) / 4, key)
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
        gui = json.loads((ROOT / "cg_chat" / "viewer.json").read_text(encoding="utf-8"))
        require(gui["variant"] == "r1" and tuple(r["seed"] for r in gui["seeds"]) == SEEDS, "viewer seeds")
        for row in gui["seeds"]:
            require(row["replies"] == 4 and row["dog_reads"] == 2, "viewer turns")
            for k in ("same_replies", "displayed_words", "observer_unchanged", "restart", "clear", "controls"):
                require(row[k] is True, k)
        print("Also verified 6,000 supervised gate updates, paired wording tests, read decisions and viewer checks.")


if __name__ == "__main__":
    main()
