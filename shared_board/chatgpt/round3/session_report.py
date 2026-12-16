"""Verify R3S evidence and make the compact score table. Python only."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results" / "R3S"


def collect():
    records = []
    for letter in "CG":
        for i in range(1, 4):
            label = f"{letter}{i}"
            doc = json.loads((ROOT/f"{label}.json").read_text(encoding="utf-8"))
            uninterrupted, d1, d2, d3, empty = doc["details"]
            assert len({r["model"] for r in doc["details"]}) == 1
            assert [r["phase"] for r in doc["details"]] == list(range(5))
            assert {r["tag"] for r in doc["details"]} == {label}
            assert doc["tag"] == label and doc["salt"] == 603077
            assert all(r["rows"] == 32 and r["state_bytes"]==57561 for r in doc["details"])
            copies = [a==b for a,b in zip(uninterrupted["steps"], d1["steps"]+d2["steps"]+d3["steps"], strict=True)]
            assert len(copies)==17 and copies==doc["matches"]
            assert [t["reference"] for t in d2["steps"][:3]] == [t["reference"] for t in empty["steps"]]
            p = doc["percent"]
            for r in (d1, d2, d3, empty):
                for name, bits in r["cases"].items():
                    key = "empty" if r is empty else name
                    assert p[key]==round(100*bits.count("1")/len(bits), 4)
                    if r is not empty and all(copies):
                        assert bits == uninterrupted["cases"][name]
            grades = {k: p[k]>=v for k,v in dict(recalled=80, old=70, changed=80, refuse=90, light=80, draw=80).items()}
            grades.update(advantage=p["recalled"]>=p["empty"]+50,
                          complete=all(r["cap"]==0 for r in doc["details"]), identical=all(copies))
            assert doc["checks"]==grades and doc["passed"]==all(grades.values())
            row = dict(model=letter, seed=i, right_96=d2["cases"]["recalled"].count("1"),
                       old_64=d3["cases"]["old"].count("1"), changes_32=d3["cases"]["changed"].count("1"),
                       **p, exact_steps=sum(copies), passed=int(doc["passed"]))
            records.append(row)
    interface = json.loads((ROOT/"interface.json").read_text(encoding="utf-8"))
    assert len(interface["buttons"])==10 and interface["tag"]=="C1"
    assert interface["saved_state_parity"] and interface["reply_state_parity"]
    assert interface["file_bytes"] == 57604
    with (ROOT/"per_panel.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("checked", len(records))


if __name__ == "__main__":
    collect()
