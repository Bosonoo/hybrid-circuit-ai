"""PWb. Recompute software checks without weights."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from world_text import SAMPLE,Codec,restart_cases,restore
from pulse_world import NAMES


def report(export=False,first=False):
    folder = HERE/("checks" if first else "results")/"PWb"
    a,b,_ = restart_cases(Codec())[1]
    extra = len(a)+len(b)
    lines = ["PWb | Following a chosen input across steps. Display only.",
             "Includes wrong replies. Pair count includes self, maximum over reconstructions.",
             "GRU panels show hidden state changes only. No circuit measurements for them.",
             "Suite  Run   sample    fresh    resume    pairs          max    state and reply"]
    for tag in (("PW1",) if first else ("PW1","PW1R")):
        for n in NAMES:
            path = folder/f"PWb_{tag}_{n}_result.json"
            if export:
                save_json(path,load_json(WORK/path.name))
            x = load_json(path)
            if tag=="PW1":
                older = load_json(HERE/"results"/"PWa"/f"PWa_{n}_result.json")
                if not first:
                    assert x==load_json(HERE/"checks"/"PWb"/path.name)
            eve = load_json(HERE/"results"/tag/f"{tag}_{n}_evening.json")
            assert x["model"]==eve["model"] and x["name"]==n and x["tag"]==tag
            assert x["matched"] is x["ui"] is x["reopened"] is True
            assert x["panel"]["replies"]==restore(eve["first"])[:7]+restore(eve["second"])[:6]
            peak,checks = 0.,0
            for k,total in (("panel",len(SAMPLE)),("extra",extra)):
                d = x[k]
                assert len(d["history"])==len(d["replies"])==total
                assert all(re.fullmatch("[0-9a-f]{32}",p) for p in d["history"])
                assert all(isinstance(line,str) for line in d["replies"])
                if tag=="PW1":
                    assert all(d[j]==older[k][j] for j in ("history","replies"))
                assert d["links"]==(total*4*80*80 if n[0] in "CF" else 0)
                assert 0.<=d["max_error"]<=1.e-5
                checks += d["links"]
                peak = max(peak,d["max_error"])
            norm = f"{peak:.4g}" if checks else "n/a"
            lines.append(f"{tag:<6}  {n}    13/13     {extra}/{extra}      6/6  {checks:7}   {norm:>10}    PASS")
    lines += ["","Rebuild traces privately with wire_desk_test.py --real.",
              "The public check validates counts, answer consistency and reported tolerances."]
    out = "\n".join(lines)+"\n"
    file = folder/"digest.txt"
    if export:
        file.write_text(out,encoding="utf-8",newline="\n")
    assert file.read_text(encoding="utf-8")==out
    print(out)


if __name__=="__main__":
    report("--export" in sys.argv,"--first" in sys.argv)
