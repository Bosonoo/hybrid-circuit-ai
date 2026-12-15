"""VX. New wording on either side of a statement, and earlier acknowledgements."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from several_cross import CELLS,ORDER,change,WORK,load_json,save_json,words
from several_limit import HERE,N,counts,roll,finish,decision,ACK,build


def history(x,seed):
    rows,h = build(seed,"P")
    assert x["P"]["inputs"]==h
    values = [0]*5
    for r,said in zip(rows,x["P"]["history"],strict=True):
        for v,t,z in zip(r["current"],r["targets"],said,strict=True):
            if z["ended"] and z["said"]==ACK:
                values[0] += 1
            elif z["ended"] and z["said"]==t:
                values[1] += 1
            elif v in words(z["said"]):
                values[2] += 1
                values[4] += int(z["ended"] and z["said"]=="Okay, y"+t[1:])
            else:
                values[3] += 1
    assert sum(values[:4])==3*N and 0<=values[4]<=values[2]
    return values


def grade(t,a):
    y = {k:t[k]["whole"] for k in CELLS}
    b = decision("W",t["00"])
    errors = 3*N-t["11"]["exact"]
    return dict(B=b,I=b and 5*min(y["00"]-y["10"],y["01"]-y["11"])>=N,
                Q=b and 5*min(y["00"]-y["01"],y["10"]-y["11"])>=N,
                T=b and 20*abs(y["11"]-y["rot"])<=N,
                O=b and errors>=30 and 5*(3*N-t["11"]["available"])>=4*errors,
                A=20*(a[0]+a[1])>=19*3*N)


def report(export=False):
    folder = HERE/"results"/"VX"
    lines = ["VX | V2 and V2u. 00 familiar, 10 statement held, 01 question held, 11 both, rot shifted.",
             "Individual answers, offered names /576. Whole histories /192. Correct groups by",
             "introductory wording index in the W set /32. P reuses the 576 earlier acknowledgements.",
             "Run cell  exact  offers  whole  groups per introduction | P Okay, restated, other mention, neither,",
             "last column of other mentions matching the exact earlier confirmation with Okay and correct role."]
    grades = {}
    for tag in ("V2","V2u"):
        for n in ORDER:
            path = f"VX_{tag}_{n}_result.json"
            x = load_json((WORK if export else folder)/path)
            y = load_json(HERE/"results"/"V2"/f"{tag}_{n}_several_result.json")
            assert x["meta"]==y["meta"] and x["tag"]==tag and x["name"]==n
            assert x["11"]==y["W"] and y["ended"]<=x["started"]<=x["ended"]
            seed = int(n[1])
            ack = history(y,seed)
            stats = {}
            for k in CELLS:
                rows,h = change(seed,k)
                r = x[k]
                assert r["inputs"]==h
                s = stats[k] = counts(rows,r)
                cells = [0]*6
                for i,(t,rec) in enumerate(zip(rows,r["records"],strict=True)):
                    cells[i%6] += int(all(item["ended"] and item["said"]==z
                                         for item,z in zip(rec,t["targets"],strict=True)))
                assert sum(cells)==s["whole"] and s["exact"]<=s["available"]<=3*N
                lines.append(tag+" "+n+" "+k.ljust(4)+" "+
                             " ".join("%4d"%s[z] for z in ("exact","available","whole"))+
                             "     "+" ".join("%2d"%v for v in cells)+
                             (" | "+" ".join("%3d"%v for v in ack) if k=="11" else ""))
            assert x["00"]["history"]==x["01"]["history"]
            assert x["10"]["history"]==x["11"]["history"]==x["rot"]["history"]
            grades[tag,n] = grade(stats,ack)
            if export:
                save_json(folder/path,x,compact=True)
        for a in "CG":
            expected = {m:(m in "BIOT" if tag=="V2" else m=="A") for m in "BIQTOA"}
            roll(tag,a,grades,expected,lines)
    finish(folder,lines,export)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
