"""Rebuild the aggregate hand marks from the saved V10 and click counts."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hand_release import judge, store_result, PANELS, NAMES


def report(name):
    p = HERE / f"results/R3H/{name}.json"
    doc = json.loads(p.read_text())
    assert [(r["salt"], r["bench"]) for r in doc["trace"]] == PANELS
    assert set(doc["actions"]) == {"moving", "waiting"}
    assert doc["trials_per_action"] == 192
    for record in doc["trace"]:
        for values in record["runs"].values():
            assert len(values["by_shape"]) == 7
            assert sum(s["n"] for s in values["by_shape"].values()) == values["strokes"]
    for schedule in doc["actions"].values():
        for condition in schedule.values():
            for key in "OSWEI":
                row = condition[key]
                assert row["click"] == row["flags"][:192].count("1")
                assert row["point"] == row["flags"][192:].count("1")
                assert row["touches"] == row["contacts"].count("1")
    judge(doc)
    store_result(name, doc)
    out = []
    for k in "AHFZ":
        s = [v["runs"][k] for v in doc["trace"]]
        success = [x["start_and_finish_pct"] for x in s]
        worst = min(b["coverage"] for x in s for b in x["by_shape"].values())
        ok = all(x["pass"] for x in s)
        line = f"{name} {k}  {success[0]:6.2f} {success[1]:6.2f}  {worst:.4f}  {int(ok)}"
        if k != "Z":
            for label in ("moving", "waiting"):
                m = doc["actions"][label][k]
                data = [m["O"]["click"], m["O"]["point"], m["E"]["click"], m["E"]["point"],
                        m["S"]["touches"], m["W"]["touches"]]
                line += "    " + " ".join(f"{v:3}" for v in data)
                if k in "HF":
                    line += f"   {int(m['retained'])} {int(m['stop'])}"
                else:
                    line += "   - -"
        out.append(line)
    return out


if __name__ == "__main__":
    lines = [
        "R3H   A original, H threshold, F fixed decay, Z external clear for tracing only.",
        "First two columns give start and finish % on each held screen set. Worst is the",
        "minimum per-shape coverage median. T includes quiet and every trace requirement.",
        "O,C and O,P are correct clicks and points of 192 each. E is explicit redirect.",
        "S and W count histories with contact on the two types of stop request, of 384 each.",
        "R tests retention including zero additional contacts. X is the stop test.",
        "",
        "                             moving                           waiting",
        "      Set 1  Set 2  Worst   T   O,C O,P E,C E,P   S   W   R X    O,C O,P E,C E,P   S   W   R X",
    ]
    for label in sorted(NAMES):
        lines += report(label)
    (HERE / "results/R3H/digest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
