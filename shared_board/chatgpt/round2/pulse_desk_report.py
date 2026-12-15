"""PWa. Validate public viewer check records against frozen PW1 outputs."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from world_text import SAMPLE,Codec,restart_cases,restore
from pulse_world import TAG,NAMES


def report(export=False):
    folder = HERE/"results"/"PWa"
    base = HERE/"results"/TAG
    a,b,_ = restart_cases(Codec())[1]
    n_extra = len(a)+len(b)
    lines = ["PWa | One read-only display over PW1.",
             "Counts are matching steps, including wrong answers. No new ability mark.",
             "Max is the largest absolute difference rebuilding voltages from the displayed currents.",
             "Run   sample   fresh   resumed   voltages   max   state and reply checks"]
    for n in NAMES:
        path = folder/f"PWa_{n}_result.json"
        if export:
            save_json(path,load_json(WORK/path.name))
        x = load_json(path)
        eve = load_json(base/f"{TAG}_{n}_evening.json")
        assert x["model"]==eve["model"] and x["name"]==n and x["tag"]==TAG
        assert x["matched"] is x["ui"] is x["reopened"] is True
        assert x["panel"]["replies"]==restore(eve["first"])[:7]+restore(eve["second"])[:6]
        maximum = 0.
        checks = 0
        for k,total in (("panel",len(SAMPLE)),("extra",n_extra)):
            u = x[k]
            assert len(u["replies"])==len(u["history"])==total
            assert all(re.fullmatch("[0-9a-f]{32}",d) for d in u["history"])
            assert all(isinstance(line,str) for line in u["replies"])
            assert u["checked"]==(total*320 if n[0] in "CF" else 0)
            assert 0.<=u["max_error"]<=1.e-5
            maximum = max(maximum,u["max_error"])
            checks += u["checked"]
        peak = f"{maximum:.4g}" if checks else "n/a"
        lines.append(f"{n}      13/13    {n_extra}/{n_extra}     6/6      {checks:5}     {peak:>9}   PASS RIGHT")
    lines.extend(["", "Recompute the replies and traces with private weights via pulse_desk_test.py --real.",
                  "Public audit checks the record, widths, limits and previous answers. It does not run a model."])
    out = "\n".join(lines)+"\n"
    file = folder/"digest.txt"
    if export:
        file.write_text(out,encoding="utf-8",newline="\n")
    assert file.read_text(encoding="utf-8")==out
    print(out)


if __name__=="__main__":
    report("--export" in sys.argv)
