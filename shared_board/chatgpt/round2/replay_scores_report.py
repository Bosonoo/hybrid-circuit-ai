"""PVS. Recount replay failures, disagreements before and after the end marker."""
import argparse
import math
from pathlib import Path
import re
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from replay_scores import TAG,DPA,PWE,PWN,TASKS,NAMES,Codec,answer,WORK,load_json,save_json
from world_text import restore

OUT = HERE/"results"/"PVS"
LABELS = {DPA:("H0","H12","P0","P12"),PWE:tuple("ABU"),
          PWN:("single_dog","single_cat","double_dog","double_cat")}


def review(c,r,size,precise,stored=None):
    assert r["width"]==25*227 and r["precise"]==precise
    assert re.fullmatch("[0-9a-f]{32}",r["digest"])
    assert len(r["off"])==len(r["peak"])==size
    minimum = 1.e-8 if precise else .0005
    for n,p in zip(r["off"],r["peak"],strict=True):
        assert isinstance(n,int) and 0<=n<=r["width"] and math.isfinite(p) and p>=0
        assert not n or p>minimum
    rows = [x["row"] for x in r["changes"]]
    assert rows==sorted(set(rows)) and all(0<=i<size for i in rows)
    changed = words = 0
    for x in r["changes"]:
        a,b = x["observed"],x["reference"]
        assert len(a)==len(b)==25 and a!=b and all(0<=v<227 for v in a+b)
        assert x["words"]==[answer(c,z) for z in (a,b)]
        changed += sum(j!=k for j,k in zip(a,b,strict=True))
        words += int(x["words"][0]!=x["words"][1])
        if stored is not None:
            assert stored[x["row"]]==x["words"][int(size==96)]
    return [int(any(r["off"])),sum(r["off"]),changed,words,max(r["peak"])]


def published(task,n):
    source = HERE/"results"/task
    suffix = "precise" if task==PWN else "result"
    return load_json(source/f"{task}_{TAG}_{n}_{suffix}.json")


def match(raw,task,k,i,obs):
    if task==DPA:
        answers = raw["panels"][k]["answers"]
        rows = [restore(answers[j]) for j in ("actual","B","C","D")]
        return [x[3*y+t] for y in range(8*i,8*i+8) for x in rows for t in range(3)]
    if task==PWE:
        return restore(raw["panels"][k]["answers"]["full"])[:192:4]
    label,pet = k.split("_")
    result = raw["single" if label=="single" else "cases"][pet]
    base = result["shift"][i]
    assert base["peak"]==max(obs["peak"])
    assert base["elements"]==48*25*227
    if label=="single":
        assert base["above"]==sum(obs["off"])
    assert base["tokens"]==sum(j!=h for x in obs["changes"]
                                for j,h in zip(x["observed"],x["reference"],strict=True))
    return restore(result["replies"]["PCR"[i]])[:192:4]


def report(export,join):
    c = Codec()
    lines = ["PVS | Difference between direct and split presentations of identical questions",
             "DPA A 64 batches of 96. PWE E three of 48. PWN N six of 48. First questions only in E and N.",
             "N32 is a separate single precision reference. A and N use double, E uses single.",
             "Columns per test: batches over score tolerance, scores over, changed tokens, changed replies, peak.",
             "Model A E N N32 followed by A E N passes. A reply only counts through its end marker."]
    grades = {}
    for n in NAMES:
        meta = load_json(HERE/"checks"/"receipts"/"fit"/f"{TAG}_{n}_train.json")
        sums = {}
        for task in TASKS:
            path = OUT/f"PVS_{task}_{n}.json"
            rec = load_json((WORK/path.name) if export else path)
            assert (rec["task"],rec["name"],rec["model"])==(task,n,meta["model_hash"])
            assert set(rec["groups"])==set(LABELS[task])
            raw = published(task,n) if join else None
            if join:
                assert raw["meta"]==meta
            for k in LABELS[task]:
                blocks = rec["groups"][k]
                assert len(blocks)=={DPA:16,PWE:1,PWN:3}[task]
                code = "A" if task==DPA else "E" if task==PWE else "N32" if k.startswith("single") else "N"
                total = sums.setdefault(code,[0,0,0,0,0.])
                for i,obs in enumerate(blocks):
                    saved = match(raw,task,k,i,obs) if join else None
                    stats = review(c,obs,96 if task==DPA else 48,code in ("A","N"),saved)
                    if n=="P2" and code=="A" and not total[0] and stats[0]:
                        assert stats[1]==3664 and stats[4]==5.12475373248833e-6
                    total[:4] = [a+b for a,b in zip(total[:4],stats[:4],strict=True)]
                    total[4] = max(total[4],stats[4])
                if join and task==DPA:
                    assert raw["panels"][k]["difference"]==max(max(x["peak"]) for x in blocks)
            if export:
                save_json(path,rec,compact=True)
        grades[n] = {k:not any(sums[k][:4]) for k in "AEN"}
        if n=="P2":
            assert not grades[n]["A"]
        out = " ".join(" ".join(map(str,sums[k][:4]))+f" {sums[k][4]:.7g}" for k in ("A","E","N","N32"))
        lines.append(f"{n} {out} "+" ".join(str(int(v)) for v in grades[n].values()))
    for arm in "CFGP":
        passes = [k for k in "AEN" if all(grades[arm+s][k] for s in "123")]
        predicted = "N" if arm=="P" else "AEN"
        wrong = [k for k in "AEN" if (k in passes)!=(k in predicted)]
        lines.append(f"{arm} pass "+(" ".join(passes) or "none")+" wrong "+(" ".join(wrong) or "none"))
    path = OUT/"digest.txt"
    text = "\n".join(lines)+"\n"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text,end="")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    p.add_argument("--join",action="store_true")
    a = p.parse_args()
    report(a.export,a.join)
