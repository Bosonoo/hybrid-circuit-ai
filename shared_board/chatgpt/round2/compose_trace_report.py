"""ZX. Spellings, mixing and the two analog reads. Decisions for each observation."""
from pathlib import Path
import sys
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compose_trace import N,PANELS,TURNS,encode,words,save_json,load_json,HERE,WORK

NAMES = tuple(a+i for i in "123" for a in "CG")


def assess(row,prev):
    assert prev["inputs"]==row["inputs"]
    replies = row["reply"]["text"]
    def mask(v):
        assert len(v)==N and set(v)<=set("01")
        return np.fromiter(map(int,v),dtype=int)
    stop = mask(row["reply"]["end"])
    key,y = zip(*row["label"],strict=True)
    assert len(key)==len(y)==len(replies)==N and all(k in words(s) for k,s in zip(key,y))
    exact = stop*(np.array(replies)==np.array(y))
    assert encode(exact)==prev["events"]["names"] and exact.sum()==prev["names"]
    hit = sum(k in words(q) for k,q in zip(key,replies,strict=True))
    confirm = sum(f and q=="Okay, "+s[0].lower()+s[1:] for q,s,f in zip(replies,y,stop,strict=True))
    assert hit>=confirm and hit>=exact.sum()
    out = {}
    assert set(row["stages"])==set(TURNS)
    for t in TURNS:
        a = row["stages"][t]
        amount = np.array(a["amount"])
        assert amount.shape==(N,) and amount.min()>=0 and amount.max()<=1.000001
        assert np.array_equal(amount>=.5,mask(a["W"]))
        obs = {k:int(mask(a[k]).sum()) for k in "SWKY"}
        if t=="direct":
            obs.update(P=int(exact.sum()))
        out[t] = (obs,100*amount.mean())
    return out,hit,confirm


def report(export=False,tag="Z1"):
    folder = HERE/"results"/"ZX"
    lines = [f"ZX | {tag}. Original direct name, colour and action observations. Counts out of 384.",
             "S spelling available. W at least half the weight on spellings. K input closer to correct name.",
             "Y output closer to correct colour. Weight mean percent. P precise direct sentence.",
             "Has is the name in the direct reply. Ack is the normal answer to an introduction instead.",
             "Run Panel Turn      S     W     K     Y   Weight%     P   Has   Ack"]
    flags = {}
    for n in NAMES:
        name = f"ZX_{tag}_{n}_result.json"
        v = load_json((WORK if export else folder)/name)
        b = load_json(HERE/"results"/tag/f"{tag}_{n}_both_result.json")
        assert v["meta"]==b["meta"] and set(v["panels"])==set(PANELS)
        for p in PANELS:
            values,hit,ack = assess(v["panels"][p],b[p])
            for t,(obs,weight) in values.items():
                marks = {j:100*z>=90*N for j,z in obs.items() if t!="direct" or j in "SP"}
                flags[n,p,t] = marks
                row = n+"   "+p+"   "+t.ljust(6)+" "+ " ".join(f"{obs[j]:5d}" for j in "SWKY")+f" {weight:9.3f}"
                if t=="direct":
                    row += f" {obs['P']:5d} {hit:5d} {ack:5d}"
                lines.append(row)
        if export:
            save_json(folder/name,v,compact=True)
    lines.append("")
    for a in "CG":
        for p in PANELS:
            for t in TURNS:
                ds = [flags[a+s,p,t] for s in "123"]
                lines.append(a+" "+p+" "+t+" pass "+(" ".join(j for j in ds[0] if all(z[j] for z in ds)) or "none"))
    text = "\n".join(lines)+"\n"
    path = folder/("digest.txt" if tag=="Z1" else "second.txt")
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert text==path.read_text(encoding="utf-8")
    print(text,end="")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    p.add_argument("--tag",default="Z1")
    a = p.parse_args()
    report(a.export,a.tag)
    if not a.export and a.tag=="Z1" and (HERE/"results"/"ZX"/"second.txt").exists():
        report(False,"Z1R")
