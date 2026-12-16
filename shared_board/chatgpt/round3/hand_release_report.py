"""Rebuild the R3HR per-panel table from the six result files."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent / "results" / "R3HR"


def report():
    rows = ["model,half,trace1,trace2,move_cont_click,move_cont_point,wait_cont_click,wait_cont_point,"
            "largest_change,added_contacts,stop_move,stop_wait,new_stop_move,new_stop_wait,"
            "visit1,visit2,visit3,including_quiet1,including_quiet2,including_quiet3,"
            "tracing,retained,uninterrupted,stop"]
    for seed in "123":
        for family in "CG":
            name = family + seed
            d = json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))
            assert d["name"] == name and len(d["visits"]) == 3 and len(d["trace"]) == 2
            assert all(v["n"] == 128 and v["ticks"] == 3104 and v["messages"] == 14 for v in d["visits"])
            choice = max(d["fit"], key=lambda x: x["hits"]/max(1, x["n"]))
            assert choice["half"] == d["half"]
            rows_for_conditions = [d["actions"][k] for k in ["moving", "waiting"]]
            tests = [x["R"] for x in rows_for_conditions]
            for row in rows_for_conditions:
                for arm in ("A", "R"):
                    for key in "OSWEI":
                        flags = row[arm][key]["flags"]
                        assert len(flags) == 384
                        assert flags[:192].count("1") == row[arm][key]["click"]
                        assert flags[192:].count("1") == row[arm][key]["point"]
                        assert row[arm][key]["contacts"].count("1") == row[arm][key]["touches"]
                extra = sum(a == "0" and b == "1" for k in "SW"
                            for a, b in zip(row["A"][k]["contacts"], row["R"][k]["contacts"], strict=True))
                assert extra == row["R"]["extra_contacts"]
            marks = (d["trace_ok"], d["action_ok"], d["u_ok"], d["stop_ok"])
            assert marks == (all(r["runs"]["R"]["pass"] for r in d["trace"]),
                             all(z["retained"] for z in tests), all(z["passed"] for z in d["visits"]),
                             all(z["stop"] for z in tests))
            cols = [name, d["half"], *[r["runs"]["R"]["start_and_finish_pct"] for r in d["trace"]],
                    *[z["O"][a] for z in tests for a in ["click", "point"]],
                    max(z["max_change"] for z in tests), sum(z["extra_contacts"] for z in tests),
                    *[z[k]["touches"] for k in "SW" for z in tests],
                    *[v[key] for key in ["complete", "plus_quiet"] for v in d["visits"]],
                    *[int(v) for v in marks]]
            rows.append(",".join(map(str, cols)))
    text = "\n".join(rows) + "\n"
    (ROOT / "per_panel.csv").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    report()
