"""CAS. Re-score all paired trials without private models."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_sign import MODES,PANELS,ORDER,WORK,save_json,build
from pulse_time_report import PAIRS,HERE,load_json


def assess(x):
    def loss(k,p):
        return 100*(x["full"]-x[k])>=p*PAIRS
    def stays(k):
        return 100*(x["full"]-x[k])<=5*PAIRS
    b = 100*x["full"]>=60*PAIRS
    s = b and loss("one_sign",15)
    return dict(B=b,S=s,M=b and loss("one_size",15),
                D=s and 100*(x["one_size"]-x["one_sign"])>=10*PAIRS,
                U=b and loss("one_mute",10),R=b and stays("one_rest") and loss("one_raw",15),
                T=b and stays("top_size") and stays("top_sign"))


def score(row,ref,p,n):
    _,data = build(int(n[1]),p)
    for k in ("inputs","gold"):
        assert data[k]==row[k]==ref[k]
    a = row["answer"]
    assert set(a)==set(MODES)
    assert a["full"]==ref["answer"]["hit_all"] and a["top_raw"]==ref["answer"]["hit_in"]
    def array(s):
        assert len(s)==PAIRS*(2 if p=="S" else 3) and set(s)<=set("012")
        return np.array(list(s)).reshape(PAIRS,-1)
    y = array(data["gold"])
    whole,one = {},{}
    for k in MODES:
        good = array(a[k])==y
        whole[k],one[k] = int(good.all(1).sum()),int(good.sum())
    return whole,one


def report(export=False,tag="CA1"):
    folder = HERE/"results"/"CAS"
    header = "Run  Gap   all |  raw sign size mute rest |  raw sign size mute rest"
    lines = [tag+" | CAS. All paths, then strongest one, then strongest tenth.",
             "Sign uses the sign of the retained sum with the full external size.",
             "Size uses the size of the retained sum with the full external sign.",
             "Mute zeros opposed sums. Rest removes the retained contributions.",
             "Only the last four ticks. No change to sensor, self or GRU gates.",
             "Every group correct /768",header]
    individual = ["","Individual answers /1536 S and /2304 each split",header]
    flags = {}
    for n in ORDER:
        filename = f"CAS_{tag}_{n}_result.json"
        obj = load_json((WORK if export else folder)/filename)
        old = load_json(HERE/"results"/"CAV"/f"CAV_{tag}_{n}_result.json")
        assert obj["meta"]==old["meta"] and set(obj["panels"])==set(PANELS)
        for p in PANELS:
            whole,single = score(obj["panels"][p],old["panels"][p],p,n)
            flags[n,p] = assess(whole)
            for keep,v in ((lines,whole),(individual,single)):
                cols = [f"{v[k]:4d}" for k in MODES]
                keep.append(f'{n}   {p:<3}  {cols[0]} | '+" ".join(cols[1:6])+" | "+" ".join(cols[6:]))
        if export:
            save_json(folder/filename,obj)
    lines.extend(individual)
    lines.append("")
    for p in PANELS:
        for a in "CFG":
            ds = [flags[a+str(s),p] for s in range(1,4)]
            for i,d in enumerate(ds,1):
                lines.append(p+" "+a+str(i)+" "+" ".join(k+("+" if v else "-") for k,v in d.items()))
            passed = [k for k in ds[0] if all(d[k] for d in ds)]
            expected = set()
            if a=="C":
                if p=="S":
                    expected = set("BSDRT")
                elif tag=="CA1R":
                    expected = set("BSMUR")
            wrong = [j for j in ds[0] if (j in passed)!=(j in expected)]
            lines.append(p+" "+a+" pass "+(" ".join(passed) or "none")+" wrong "+(" ".join(wrong) or "none"))
    text = "\n".join(lines)+"\n"
    path = folder/("digest.txt" if tag=="CA1" else "second.txt")
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text,end="")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    p.add_argument("--export",action="store_true")
    a = p.parse_args()
    report(a.export,a.source)
    if a.source=="CA1" and not a.export:
        report(False,"CA1R")
