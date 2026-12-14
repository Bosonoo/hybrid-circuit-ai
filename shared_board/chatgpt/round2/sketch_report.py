"""D1R final verdicts on the new requests, previous panel and separate oracle control."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK, HERE, load_json,save_json
from pen_report import render, base, share
from pen_paths import samples


def verify(export=False):
    expect = dict(I=True,E=True,A=True,W=True,Qpen=True,Qstill=True,R=True,S=False,L=True)
    render("D1R",export,expect)
    folder = HERE/"results"/"D1R"
    lines = ["D1R paired tests. Original held sentences, world seed 7, same six new models.",
             "Run   start      made      cov3     stray   quiet pen   words made    changed   correct-plan control"]
    def rows(f):
        if export:
            save_json(folder/f,load_json(WORK/f))
        return load_json(folder/f)
    for arm in "CG":
        observed = []
        for j in "123":
            name = arm+j
            primary = load_json(folder/f"D1R_{name}_bench_result.json")
            z = rows(f"D1Ro_{name}_bench_result.json")
            h = rows(f"D1R_{name}_control_result.json")["control"]
            assert h["n"]==448 and z["meta"]==primary["meta"] and z["meta"]["updates"]==3200
            d,w,x = z["bench"],z["words"],z["changed"]
            i = base(d) and share(d["quiet"],"up")>=95
            e = all(t["n"] and t["coverage3"]>=.90 for t in d["shapes"].values())
            ok = base(w) and share(w,"made")-share(x,"made")>=40
            control = share(h,"made")>=90
            observed.append(dict(paired_I=i,paired_E=e,paired_W=ok,control=control))
            stray = d["stray"]
            lines.append(f"{name}  {d['started']:4d}/{d['n']}  {d['made']:4d}/{d['n']}   {d['coverage3']:.4f}  "
                         f"{stray if stray is None else round(stray,4)!s:7s}  {d['quiet']['up']:4d}/{d['quiet']['n']}"
                         f"      {w['made']:4d}/448     {x['made']:4d}/448          {h['made']:4d}/448")
        for k in observed[0]:
            v = [r[k] for r in observed]
            lines.append(f"{arm} {k:12s} {''.join('P' if b else 'F' for b in v)}  "
                         f"{'PASS  RIGHT' if all(v) else 'FAIL  WRONG'}")
    text = "\n".join(lines)+"\n"
    if export:
        (folder/"paired.txt").write_text(text,encoding="utf-8",newline="\n")
        save_json(folder/"paths.json",samples("D1R"),compact=True)
        save_json(folder/"old_paths.json",samples("D1Ro"),compact=True)
    else:
        assert (folder/"paired.txt").read_text(encoding="utf-8")==text
    print(text)


if __name__=="__main__":
    verify("--export" in sys.argv)
