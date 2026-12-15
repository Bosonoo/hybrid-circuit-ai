"""AX. Within-story effects of unfamiliar statements, corrections and questions."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guest_cross import cross,stamp,TICKS,ORDER,CELLS,N
from guest_bound import recount,marks
from lessons import HERE,WORK,load_json,save_json


def drops(x):
    out = []
    for j in range(3):
        pairs = [(k,k[:j]+"1"+k[j+1:]) for k in CELLS if k[j]=="0"]
        assert len(pairs)==4
        out.append(sum(x[a]["correct"]-x[b]["correct"] for a,b in pairs))
    return out


def decide(x):
    d = drops(x)
    good = [marks(x[k]) for k in ("000","111")]
    labels = ["I","C","Q"]
    r = {name:v for name,v in zip(("D0","N0","D1","N1"),good[0]+good[1])}
    for i,key in enumerate(labels):
        r[key] = 100*d[i] >= 10*16*N
        r["top"+key] = r[key] and min(100*(d[i]-d[j]) for j in range(3) if i!=j)>=5*16*N
    hard = x["111"]
    missed = 4*N-hard["correct"]
    r["available"] = missed>0 and 2*(hard["possible"]-hard["correct"])>=missed
    return r


def report(export=False):
    folder = HERE/"results"/"AX"
    lines = ["AX | Matched rewording. 1 unfamiliar, 0 familiar. I C Q in that order.",
             "Known exact and available /768, groups /192, corrected /192, stale /192,",
             "unknown /192, invented /192, no end, movement and ink /960. D N criteria."]
    by = {}
    old = {s:cross(int(s)) for s in "123"}
    seen = {}
    fields = ("correct","possible","all","corrected","stale","unknown","invented",
              "missed_end","move","ink")
    for n in ORDER:
        fn = f"AX_A1_{n}_result.json"
        if export:
            save_json(folder/fn,load_json(WORK/fn),compact=True)
        info = load_json(folder/fn)
        base = load_json(HERE/"results"/"A1"/f"A1_{n}_guest_result.json")["meta"]
        assert info["meta"]==base and info["ticks"]==TICKS and not base["blocked"]
        assert base["practice"]==seen.setdefault(n[1],base["practice"])
        cells = info["cells"]
        assert set(cells)==set(CELLS)
        rows = by[n] = {}
        for k in CELLS:
            b = cells[k]
            tests = old[n[1]][k]
            assert b["inputs"]==stamp(tests)
            r = rows[k] = recount(b["result"],b["example"],tests)
            assert r["possible"]>=r["correct"]
            lines.append(n+" "+k+"  "+" ".join(f"{r[q]:3d}" for q in fields)
                         +"    "+" ".join("P" if f else "F" for f in marks(r)))
    lines.append("Mean cost in individual accuracy points over 4 paired backgrounds for I C Q.")
    lines.append("Final fraction is correct spelling among errors on 111.")
    for n,x in by.items():
        a = x["111"]
        lines.append(n+" "+" ".join(f"{100*v/(16*N):6.2f}" for v in drops(x))+
                     "    %d/%d"%(a["possible"]-a["correct"],4*N-a["correct"]))
    for arm in "CG":
        flags = [decide(by[arm+s]) for s in "123"]
        preds = dict(D0=True,D1=False,N0=arm=="C",N1=False,topQ=True,available=True)
        for key in flags[0]:
            cases = [q[key] for q in flags]
            mark = "PASS" if all(cases) else "FAIL"
            guess = "" if key not in preds else (" RIGHT" if preds[key]==all(cases) else " WRONG")
            lines.append(arm+" "+key+" "+"".join("P" if q else "F" for q in cases)+" "+mark+guess)
    content = "\n".join(lines)+"\n"
    fn = folder/"digest.txt"
    if export:
        fn.write_text(content,encoding="utf-8",newline="\n")
    assert fn.read_text(encoding="utf-8")==content
    print(content)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
