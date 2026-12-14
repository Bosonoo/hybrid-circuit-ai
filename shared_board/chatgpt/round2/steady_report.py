"""J1R primary and paired checks from saved endpoints."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import HERE, WORK, load_json, save_json
from joint_report import render, decisions, pct, fraction


def report(export=False):
    folder = HERE/"results"/"J1R"
    common = dict(single=True, named=True, shuffle=True, favourite=True, language=True, long=True, visual=True, quiet=True)
    # Render the same base summary and verify the same checks for the fresh panel.
    render("J1R", export, common)
    lines = ["J1R additional decisions. Wording counts out of 384. Corrections out of 288.",
             "Terms new/paired refer to the fresh six and the original six held requests.",
             "Run   fresh  fresh shuffled   paired  paired shuffled   quiet corrections   late hand / joint"]
    for arm in "CG":
        rows = []
        for seed in "123":
            name = arm+seed
            f = f"J1Rp_{name}_world_result.json"
            if export:
                save_json(folder/f, load_json(WORK/f))
            paired = load_json(folder/f)
            x, y = [load_json(folder/f"J1R_{name}_{k}_result.json") for k in ("world","language")]
            initial = load_json(folder.parent/"J1"/f"J1_{name}_world_result.json")
            for key in ("single_checksum","discrete_checksum","stream_checksum"):
                assert initial[key]==paired[key]
            for key in ("hand","joint","single_checksum","named","named_shuffle","colour","chat","memory","erase","unchanged"):
                assert x[key]==paired[key]
            grades = decisions(x, y)
            grades.update(paired=pct(paired["new"])>=85 and pct(paired["new"])-pct(paired["new_shuffle"])>=25,
                          correction=fraction(x["stream"]["correct"])>=98, unchanged=pct(x["unchanged"])>=85)
            grades["complete"] = all(v for k,v in grades.items() if k!="unchanged")
            rows.append(grades)
            lines.append(name+"  "+f"{x['new']['held']:6d} {x['new_shuffle']['held']:12d}  "
                         f"{paired['new']['held']:8d}  {paired['new_shuffle']['held']:12d}   "
                         f"{x['stream']['correct'][0]:14d}              "
                         f"{x['hand']['single']['final_travel']:3d} / {x['joint']['single']['final_travel']:3d}")
        for k in ("new", "paired", "unchanged", "correction", "continuous", "complete"):
            outcome = [grades[k] for grades in rows]
            pred = arm=="C" or k in ("unchanged", "correction")
            lines.append(f"{arm} {k:14s} {''.join('P' if v else 'F' for v in outcome)} "
                         f"{'PASS' if all(outcome) else 'FAIL'}  {'RIGHT' if pred==all(outcome) else 'WRONG'}")
    text = "\n".join(lines)+"\n"
    if export:
        (folder/"paired.txt").write_text(text, encoding="utf-8", newline="\n")
    else:
        assert text==(folder/"paired.txt").read_text(encoding="utf-8")
    print(text)


if __name__=="__main__":
    report("--export" in sys.argv)
