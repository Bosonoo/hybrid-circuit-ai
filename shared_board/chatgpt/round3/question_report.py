"""Rebuild the question experiments' tables without loading any checkpoints."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def collect(code):
    rows = []
    seen = {}
    for i in (1, 2, 3):
        path = ROOT / code / f"test_{i}.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert i == doc["seed"]
        for arm in "CG":
            fit = json.loads((ROOT/code/f"{arm}{i}_fit.json").read_text(encoding="utf-8"))
            assert seen.setdefault(i, fit["training"]) == fit["training"]
        for arm in ("A", "CX", "CL", "CP", "GX", "GL", "GP"):
            d = doc[arm]
            a, b, p, w = [d[k]["percent"] for k in ("five", "mixed", "two", "extra")]
            common = dict(model=arm, seed=i, names=a["name"], late=a["late"], unknown=a["unknown"],
                          draw=a["draw"], cups=a["cup"], lamp=a["lamp"], count=a["count"],
                          mixed=b["known"], mixed_unknown=b["unknown"], mixed_memory=b["memory"],
                          ordinary=p["ordinary"], reworded=p["new_words"], blank=p["blank"],
                          stale=d["two"]["stale"], independent=w["novel"], refusal=w["refuse"],
                          correction=w["recheck"])
            for k, size in [("five", 64), ("mixed", 64), ("two", 64), ("extra", 64)]:
                assert len(d[k]["outcomes"]) == size
                all_bits = "".join(d[k]["outcomes"])
                assert [all_bits.count("1"), len(all_bits)] == d[k]["counts"]["all"]
            if arm == "A":
                common["pass"] = ""
            else:
                g = d["grade"]
                ok = all(g["five"].values()) and all(g["transfer"].values()) and g["reworded"]
                assert ok == (g["passed"] and g["reworded"])
                assert (ok and all(g["additional"].values()) and all(g["retain"].values())) == g["ok"]
                common["pass"] = int(g["ok"])
            rows.append(common)
    with (ROOT / code / "per_panel.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "models", code)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("code", choices=["R3L", "R3LR"])
    collect(cli.parse_args().code)
