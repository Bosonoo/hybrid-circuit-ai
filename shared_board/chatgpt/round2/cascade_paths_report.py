"""CAH. Recalculate all cut and exchange comparisons against the published trials."""
import argparse
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from cascade_paths import ORDER,PANELS,CUTS,DECODE
from cascade_data import PAIRS
from cascade_report import decision,check,challenge

def parse(d,ref,panel,arm):
    assert d["inputs"]==ref["inputs"] and d["gold"]==ref["gold"]
    assert d["answer"]["full"]==ref["answer"]["full"]
    size = 2 if panel in ("S","L") else 3
    def rows(s):
        assert len(s)==size*PAIRS and set(s)<=set("012")
        return np.array(list(s),dtype=np.int32).reshape(-1,size)
    gold = rows(d["gold"])
    a = {k:rows(y) for k,y in d["answer"].items()}
    r = {k:int((a[k]==gold).all(1).sum()) for k in ("full",)+CUTS}
    if panel=="S":
        assert np.all(gold[:,0]!=gold[:,1])
        assert np.array_equal(a["whole"],a["full"][:,::-1])
        assert d["answer"]["nodes"]==ref["answer"]["swap_node"]
        if arm=="C":
            assert d["answer"]["links"]==ref["answer"]["swap_link"]
        else:
            assert np.array_equal(a["nodes"],a["whole"])
        correct = (a["full"]==gold).all(1)
        for k in ("whole","nodes")+(("links","diagonal","between") if arm=="C" else ()):
            r[k] = int((a[k][correct]==gold[correct,::-1]).all(1).sum())
        assert r["whole"]==r["full"]
    dims = 58 if arm=="G" else 80
    data = np.array(d["terms"],np.float64)
    assert data.shape==(DECODE+1,6) and np.isfinite(data).all()
    assert np.all(data>=0) and np.all(data[:,3]>0)
    assert np.all(data[:,4]==size*PAIRS*dims*round(.1*dims))
    assert np.all(data[:,5]==size*PAIRS*32)
    assert np.all(data[:,0]<=size*PAIRS*dims)
    assert np.all(data[:,1]<=data[:,5]) and np.all(data[:,2]<=data[:,3])
    return r,100*data[:,:3]/data[:,[4,5,3]]


def grade(r,arm,link_credit=False):
    s,l = r["S"],r["L"]
    d = {}
    if arm=="C":
        d["B"] = (link_credit and s["full"]>0 and
                  100*s["between"]>=70*s["full"] and 100*s["diagonal"]<=10*s["full"])
    ok = 100*l["full"]>=70*PAIRS
    d.update(H=ok and 100*(l["loud"]-l["self"])>=10*PAIRS,
             P=ok and 100*(l["uniform"]-l["loud"])>=10*PAIRS)
    return d


def report(export=False,tag="CA1",get=challenge):
    folder = HERE/"results"/"CAH"
    lines = ["CAH | "+tag+" | S, L pairs and CAB 0, 1 triples. Out of 768.",
             "Intact, self cut, largest other cut, random other cut at every tick.",
             "Run   S                 L                 0                 1"]
    along = ["", "S donor changes both initially correct answers. First column = denominator.",
             "Run  full whole nodes links diagonal between"]
    logs = ["", "Share of the top tenth per receiver, top 32 overall and total magnitude",
            "that is self feedback. Percent at the final pulse then three silent ticks."]
    all_runs,parents = {},{}
    for n in ORDER:
        fn = f"CAH_{tag}_{n}_result.json"
        if export:
            save_json(folder/fn,load_json(WORK/fn))
        src = load_json(HERE/"results"/tag/f"{tag}_{n}_result.json")
        more = load_json(HERE/"results"/"CAB"/f"CAB_{tag}_{n}_result.json")
        x = load_json(folder/fn)
        assert src["meta"]==more["meta"]==x["meta"]
        seed = int(n[1])
        parents[n] = {p:check(v,get(seed,p))[0] for p,v in src["measurements"].items()}
        parts = {}
        for p in PANELS:
            ref = src["measurements"][p] if p in ("S","L") else more["panels"][p]
            parts[p],per = parse(x["panels"][p],ref,p,n[0])
            logs.append(n+" "+p+"  "+"  ".join("%5.2f %6.2f %5.2f"%tuple(v) for v in per))
        lines.append(n+"   "+" | ".join(" ".join("%3d"%parts[p][k] for k in ("full",)+CUTS)
                                         for p in PANELS))
        along.append(n+"   "+" ".join("%5s"%parts["S"].get(k,"-") for k in
                                     ("full","whole","nodes","links","diagonal","between")))
        all_runs[n] = parts
    lines.extend(along)
    lines.extend(["","B between-node storage, H self reliance, P strongest other. All seeds."])
    for arm in "CFG":
        ds = []
        for s in "123":
            n = arm+s
            parent = decision(arm,parents[n],parents["F"+s],parents["G"+s])
            d = grade(all_runs[n],arm,parent.get("M",False))
            lines.append(n+"  "+" ".join(k+("+" if v else "-") for k,v in d.items()))
            ds.append(d)
        lines.append(arm+" pass "+(" ".join(k for k in ds[0] if all(d[k] for d in ds)) or "none"))
    content = "\n".join(lines+logs)+"\n"
    path = folder/("digest.txt" if tag=="CA1" else "second.txt")
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)
    return all_runs


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    p.add_argument("--source",choices=("CA1","CA1R"),default="CA1")
    a = p.parse_args()
    report(a.export,a.source)
    if not a.export and a.source=="CA1" and (HERE/"results"/"CAH"/"second.txt").exists():
        report(False,"CA1R")
