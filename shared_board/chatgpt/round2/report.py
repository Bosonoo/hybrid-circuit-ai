"""Recompute L1 decisions from six saved score files. No weights or corpus required to verify."""
import argparse
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import HERE, WORK, load_json, save_json
from assess import passes


def render(folder, prefix="L1", export=False):
    rows, lines = {}, []
    out = lines.append
    for seed in (1, 2, 3):
        for arm in "CG":
            name = f"{arm}{seed}"
            file = f"{prefix}_{name}_result.json"
            row = load_json((WORK if export else folder) / file)
            assert row["run"] == name and row["passed"] == passes(row)
            assert row["group"] == int(prefix != "L1")
            assert row["talk"]["paired_n"] == row["mixed"]["paired_n"] == 234
            assert row["talk"]["held"] == row["mixed"]["held"]
            assert all(s["n"] == 512 and s["hits"] * 100 == s["score"] * 512
                       for s in row["short"].values())
            for k in ("familiar", "blind", "both"):
                assert row[k]["n"] == 128 and row[k]["all8"] in range(129)
            rows[name] = row
            if export:
                record = load_json(WORK / f"{prefix}_{name}_train.json")
                assert record["updates"] == 4800
                assert record["practice_checksum"] == row["practice_checksum"]
                assert len(record["milestones"]) == 24
                save_json(folder / file, row)
        a, b = rows["C"+str(seed)], rows["G"+str(seed)]
        assert a["practice_checksum"] == b["practice_checksum"]
        assert abs(a["parameters"] / b["parameters"] - 1) <= .01

    def fmt(x):
        if x is None:
            return "   --"
        if isinstance(x, bool):
            return "yes" if x else "no"
        if isinstance(x, int):
            return f"{x:5d}"
        return f"{x:5.1f}"

    def block(title, keys, fn):
        out("")
        out(title)
        out("run " + " ".join(f"{k:>5}" for k in keys))
        for name, r in rows.items():
            x = list(fn(r))
            assert len(keys) == len(x)
            out(f"{name:3s} " + " ".join(fmt(n) for n in x))

    out(prefix + "  |  C conductance circuit, G size-matched GRU. All decisions use unrounded scores.")
    out("Values in percent except counts, differences in points and bits per character.")
    out("Each seed pair has identical training batches and input masking, verified by checksum.")
    for name in ("C1", "G1"):
        z = rows[name]
        out(f"{name[0]}   {z['parameters']:,} parameters, {z['state']:,} persistent numbers per session")
    block("FT1   held and invented by turns of delay, 512 each",
          "h0 h1 h2 h6 h12 m0 m1 m2".split(),
          lambda r: [r["short"][k]["score"] for k in "held0 held1 held2 held6 held12 made0 made1 made2".split()])
    block("FT2/3/4   correction, kept, decline. resume keeps only plastic memory, reload saves all state.",
          "new old kept no invent erase noM resume reload".split(),
          lambda r: [r["short"]["newest"]["score"], r["short"]["newest"]["prior"],
                     r["short"]["kept"]["score"], r["short"]["unknown"]["score"],
                     r["short"]["unknown"]["invented"]] +
                    [r["short"][k]["score"] for k in ("erase", "remove_memory", "resume", "roundtrip")])
    block("Held, d=2   by word overlap with earlier broad corpus. Typed verbatim, memory contains, used a route.",
          "seen n unseen n exact raw used".split(),
          lambda r: [r["short"]["held2"][k] for k in
                     ("overlap_score", "overlap_n", "absent_score", "absent_n", "exact", "literal", "used")])
    for key in ("familiar", "blind", "both"):
        block(key + "   128 continuous sessions. Last two = counts with all 8 right and all 8 verbatim.",
              "known new stale kept no exact raw used /128 verb".split(),
              lambda r: [r[key][k] for k in
                         ("known", "newest", "stale", "kept", "unknown", "exact", "literal", "used",
                          "all8", "exact8")])
    for stage in ("talk", "mixed"):
        block(stage + "   M2 and T1 with wrong-subject controls. New subject and follow-up. Word familiarity.",
              "M2 ctrl T1 ctrl new Tnew C1 fin exact".split(),
              lambda r: [r[stage][k] for k in ("M2", "M2_ctrl", "T1", "T1_ctrl", "new", "T1_new", "C1",
                                               "complete", "exact_reference")])
    out("")
    panel = rows["C1"]["mixed"]
    out(f"Held loss coverage {panel['held']}/{panel['tail']} short in-dictionary replies in tail. "
        f"{panel['chars']} printed characters including end markers.")
    out("Changes in the 234-item paired subset and bits/char. Positive dBPC means worse.")
    for name, r in rows.items():
        old, new = r["talk"], r["mixed"]
        out(f"{name}    rest {new['M2_paired'] - old['M2_paired']:+.3f}   T1 {new['T1'] - old['T1']:+.3f}"
            f"   bpc {old['bpc']:.4f} -> {new['bpc']:.4f}   dBPC {new['bpc'] - old['bpc']:+.4f}")
    out("")
    out("Paired differences C minus G. Blind sessions and T1, percentage points.")
    diff = []
    for seed in "123":
        a, b = rows["C"+seed], rows["G"+seed]
        dx = (a["blind"]["all8"] - b["blind"]["all8"]) * 100 / 128
        dt = a["mixed"]["T1"] - b["mixed"]["T1"]
        diff.append((dx, dt))
        out(f"{seed}    {dx:+.3f}    {dt:+.3f}")
    out("")
    out("Decisions. A line passes only if true on every seed. A, B, C are the group marks.")
    for key in "FT1 FT2 FT3 FT4 wipe A familiar blind both B M2 T1 new C1 preserve bpc C memory".split():
        teams = []
        for arm in "CG":
            states = [rows[arm + seed]["passed"][key] for seed in "123"]
            teams.append(arm + " " + "".join("+" if x else "-" for x in states)
                         + (" PASS" if all(states) else " FAIL"))
        out(f"{key:10s}   " + "     ".join(teams))
    better = all(min(d) >= 5 for d in diff)
    out("Circuit advantage   " + ("PASS" if better else "FAIL"))
    if prefix == "L1":
        out("")
        out("Preregistered predictions")
        for arm in "CG":
            predictions = dict(A=True, familiar=True, blind=False, T1=True, memory=True)
            if arm == "C":
                predictions["C"] = False
            for label, prediction in predictions.items():
                valid = all(rows[arm + seed]["passed"][label] for seed in "123")
                out(f"{arm} {label} predicted {'pass' if prediction else 'fail'}    "
                    + ("RIGHT" if prediction == valid else "WRONG"))
        out("G higher mean follow-up   " + ("RIGHT" if statistics.mean(d[1] for d in diff) < 0 else "WRONG"))
        out("No consistent circuit lead   " + ("RIGHT" if not better else "WRONG"))
        out("Blind questions beat changing both sides (all eight per seed)   "
            + ("RIGHT" if all(r["blind"]["all8"] > r["both"]["all8"] for r in rows.values()) else "WRONG"))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--prefix", default="L1")
    args = ap.parse_args()
    folder = HERE / "results" / args.prefix
    path = folder / "digest.txt"
    text = render(folder, args.prefix, args.export)
    if args.export:
        path.write_text(text, encoding="utf-8", newline="\n")
    else:
        assert path.read_text(encoding="utf-8") == text
    print(text)
