"""Single predeclared L1R assessment. Primary group 1. Paired group 0 is diagnostic only."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assess
import report
from lessons import HERE, WORK, Codec, save_json, load_json
from speak import Stream, restore
from reserve import reword
from train import setup


def reused(run, phase, c, device, prefix):
    return restore(run, phase, c, device, prefix="L1" if phase == "talk" else prefix)


@torch.inference_mode()
def score(run):
    d, p = load_json(WORK / "practice.json"), load_json(WORK / "panels.json")
    assess.evaluate(run, "cpu", d, p, prefix="L1R", group=1, restore_fn=reused)
    row = load_json(WORK / f"L1R_{run}_result.json")
    assert row["talk"] == load_json(WORK / f"L1_{run}_result.json")["talk"]
    c = Codec(d)
    model = Stream(reused(run, "mixed", c, "cpu", "L1R")[0], c)
    seed = int(run[1])
    people = reword(p[str(seed)]["long"], seed, False, 0)
    row["paired"] = assess.long_session(model, d, people, {}, "paired")
    save_json(WORK / f"L1R_{run}_result.json", row)


def verdict(export):
    folder = HERE / "results" / "L1R"
    text = report.render(folder, "L1R", export)
    lines = ["", "L1R only. Paired wording group 0. Primary blind results above use group 1.",
             "Run   familiar change/128   old verbatim%   new verbatim%  paired all8"]
    for arm in "CG":
        preds = dict(A=True, T1=True, improvement=True, familiar=True, preserve=arm=="C", bpc=True,
                     blind=False, both=False, memory=True, paired=True)
        decisions = []
        for s in "123":
            file = f"{arm}{s}_result.json"
            a = load_json(folder / f"L1R_{file}")
            b = load_json(folder.parent / "L1" / f"L1_{file}")
            assert a["talk"] == b["talk"]
            gain = a["familiar"]["all8"] - b["familiar"]["all8"]
            old, new = b["blind"]["exact"], a["paired"]["exact"]
            decisions.append(dict(a["passed"], improvement=gain >= 25 and a["passed"]["A"]
                                  and a["passed"]["T1"], paired=new > old))
            lines.append(f"{arm}{s} {gain:14d} {old:19.2f} {new:15.2f} {a['paired']['all8']:13d}")
        for k, pred in preds.items():
            passed = all(r[k] for r in decisions)
            lines.append(f"{arm} {k} {'PASS' if passed else 'FAIL'}    "
                         + ("RIGHT" if pred == passed else "WRONG"))
    lines.append("No consistent advantage prediction   " +
                 ("RIGHT" if "Circuit advantage   FAIL" in text else "WRONG"))
    text += "\n".join(lines) + "\n"
    if export:
        (folder / "digest.txt").write_text(text, encoding="utf-8", newline="\n")
    else:
        assert (folder / "digest.txt").read_text(encoding="utf-8") == text
    print(text)


if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] == "--export":
        verdict(len(sys.argv) > 1)
    else:
        setup("cpu")
        for name in sys.argv[1:]:
            score(name)
