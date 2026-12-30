"""SAMEFLOOR. Exact price comparisons after removing all partial matches.

No weights needed for the default grade. --work replays the six CPU
models and validates the original evidence before producing any tables.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
import csv
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from allrival import high,score
from allrival_study import cases
from sourcehull_study import setup,csv_file,read
import coattain as co
import coattain_grade as old
import spellrange_grade as prior

FIELDS = ("mode","seed","pair","side","role")


def pack_id(k):
    _,_,pair,side,role = k
    return 3*pair+(role^side if role<2 else 2)


def representable(bank,d,width=26):
    """Minimum row mass per slot at fixed differences, in units 1/d.

    With target score held at zero the remaining scores are -D.
    Adding max(0,D) to all letters makes the smallest score zero.
    """
    assert len(bank)%width==0 and d>0
    num = d
    for i in range(0,len(bank),width):
        for v in zip(*bank[i:i+width]):
            num = max(num,(width+1)*max(0,max(v))-sum(v))
    return num


def all_change(atoms,expected):
    """Recover the dictionary's canonical per-position rival labeling."""
    length,rest = divmod(len(atoms[0]),26)
    assert length>=4 and rest==0
    names = [{} for _ in range(length)]
    kept = set()
    codes = set()
    for word in atoms:
        labels = []
        for j,used in enumerate(names):
            a = word[j*26:(j+1)*26]
            if a==[-1]*26:
                labels.append(0)
            else:
                assert set(a)=={0,1} and sum(a)==1
                labels.append(used.setdefault(a.index(1),len(used)+1))
        if all(labels):
            codes.add(tuple(labels))
            kept.add(tuple(word))
    assert sorted(codes)==sorted(expected)
    assert len(codes)==len(kept)
    return sorted(kept)


def scale(value,c):
    """Only the old bank is divided by c. Thus its price multiplies by c."""
    return 1/(1+c*(1/value-1))


def trial(bank,d,atoms,vocabulary,ref):
    original = co.proof(bank,d,atoms)
    assert original.pop("values")==tuple(F(ref[f]) for f in old.FIELDS)
    assert all(ref[f]==v for f,v in original.items())
    num = representable(bank,d)
    fresh = all_change(atoms,vocabulary)
    none = {s:"na" for s in ("fixed","adapt","proof","adjusted")}
    z = {f:ref[f] for f in FIELDS}
    z.update(words=len(fresh),factor=str(F(num,d)))
    if not fresh:
        return dict(**z,**none)
    raw = co.proof(bank,d,fresh)
    norm = co.proof(bank,num,fresh)
    assert norm["values"]==tuple(scale(r,F(num,d)) for r in raw["values"])
    assert raw["values"][0]==F(ref["base"])
    _,f,a = raw["values"]
    return dict(**z,fixed=str(f),adapt=str(a),proof=raw["witness"],adjusted=norm["witness"])


def packet(j):
    return HERE/"metrics"/f"samefloor_trials_{j:03d}.csv"


def readback(i):
    with packet(i).open("r",encoding="utf8",newline="") as f:
        return [{k:int(v) if k in ("seed","pair","side","role","words") else v
                 for k,v in r.items()} for r in csv.DictReader(f)]

def evaluate(items,refs,subset,choices,known):
    out = []
    for row in items:
        k = old.key(row)
        prev = refs[k]
        j = pack_id(k)
        L,words = choices[j]
        p = known[j]
        assert int(p["pair"])==j//3 and int(p["role"])==j%3
        assert int(p["words"])==row["words"]==len(words)
        c = F(row["factor"])
        assert c>=1
        new = dict(key=k,index=j,c=c,words=len(words))
        out.append(new)
        if not words:
            assert all(row[v]=="na" for v in ("fixed","adapt","proof","adjusted"))
            continue
        assert p["closed"]=="1" and int(p["packing"])==min(32,L,len(words))
        for cert in ("proof","adjusted"):
            assert len(row[cert])==64 and len(bytes.fromhex(row[cert]))==32
        if c==1:
            assert row["proof"]==row["adjusted"]
        f,a = map(F,(row["fixed"],row["adapt"]))
        assert 0<f<=a<1
        f0,a0 = map(F,(prev["fixed"],prev["adapt"]))
        assert f>=f0 and a>=a0
        absolute,ratio = prior.values(subset[k],"observed")
        assert a-f<=absolute and a/f<=ratio
        b,v,w = [scale(u,c) for u in (F(prev["base"]),f,a)]
        mu = b/(1-b)
        assert 0<mu<=1 and b<=v<=w<=F(1,2)
        # The exact ceiling at this bank's margin, not the 1/16 example.
        ceiling = score(*high(int(p["packing"]),mu))
        assert 0<=w-v<=ceiling
        assert (ceiling==0)==(len(words)==1 or mu==1)
        new.update(mu=mu,raw=a-f,original=a0-f0,gain=w-v,ceiling=ceiling,
                   fraction=(w-v)/ceiling if ceiling else None)
    return out


def stats(mode,seed,items):
    valid = [z for z in items if z["words"]]
    possible = [z for z in valid if z["ceiling"]]
    assert possible
    def unique(group):
        return len({z["index"] for z in group})
    positive = [z for z in possible if z["gain"]>0]
    material = [z for z in valid if z["gain"]>=F(1,100)]
    tenth = [z for z in possible if z["fraction"]>=F(1,10)]
    def best(field):
        return max(z[field] for z in possible)
    return dict(mode=mode,seed=seed,total=len(items),nonempty=len(valid),
                scaled=sum(z["c"]>1 for z in items),max_scale=max(z["c"] for z in items),
                single=sum(z["words"]==1 for z in valid),eligible=len(possible),names=unique(possible),
                strict=len(positive),strict_names=unique(positive),
                tenth=len(tenth),tenth_names=unique(tenth),material=len(material),material_names=unique(material),
                raw_material=sum(z["raw"]>=F(1,100) for z in valid),
                above=sum(z["raw"]>z["original"] for z in valid),
                below=sum(z["raw"]<z["original"] for z in valid),
                max_raw=best("raw"),max_gain=best("gain"),max_ratio=best("fraction"),
                small=int(len(tenth)*20<len(possible)))

def replay(work,back,choices,refs,guard):
    import numpy as np
    from coattain_exam import torch,pw,ex,root,fit
    base = fit.ordinary(work)
    fit.setup()
    data = ex.deck("delay")
    glyphs = fit.glyphs(data)
    labels = ex.targets(data)[1]
    results = {}
    for mode,seed in (old.RUNS[::-1] if back else old.RUNS):
        guard()
        net,_ = root.prepare(base,mode,seed)
        with torch.no_grad():
            first = net.activity(glyphs[:,0]).update
        assert str(first.dtype)=="torch.float32"
        part = []
        for j in (reversed(range(len(data))) if back else range(len(data))):
            if not j%16:
                guard()
            k = (mode,seed,*(data[j][s] for s in ("pair","side","role")))
            if k not in refs:
                continue
            y = labels[j].numpy()
            bank,d = co.gaps(first[j].numpy(),y.tolist())
            chars = glyphs[j,1,:,-192:].numpy()
            atoms = pw.harms(chars[chars[:,:27].sum(1)>0],y)
            assert np.all(atoms % pw.G == 0)
            part.append(trial(bank,d,(atoms//pw.G).tolist(),choices[pack_id(k)][1],refs[k]))
        results[mode,seed] = sorted(part,key=old.key)
        print("checked",mode,seed,len(part),flush=True)
    return [results[uid] for uid in old.RUNS]


def load():
    return ({old.key(z):z for z in old.verified()},
            {old.key(z):z for z in prior.reader()},
            {i:(L,w) for i,L,w in cases()},read("allrival_packing"))


def grade(batches,refs,sub,choices,known):
    assert len(batches)==len(old.RUNS)==6
    all_items = []
    summary = []
    for batch,(m,s) in zip(batches,old.RUNS,strict=True):
        assert batch and all(old.key(z)[:2]==(m,s) for z in batch)
        section = evaluate(batch,refs,sub,choices,known)
        summary.append(stats(m,s,section))
        all_items.extend(section)
    assert len(all_items)==len(refs)==1691 and {r["key"] for r in all_items}==refs.keys()
    summary.append(stats("all",0,all_items))
    return summary,all_items


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--work",type=Path)
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument("--reverse",action="store_true")
    flags.add_argument("--write",action="store_true")
    a = cli.parse_args()
    assert a.work or not (a.write or a.reverse)
    start = time.monotonic()
    setup()
    def guard():
        if time.monotonic()-start>3500 or (a.write and
                shutil.disk_usage(HERE).free<=(17*1024+100)*2**20):
            raise RuntimeError("resource limit")
    refs,sub,choices,known = load()
    if a.work:
        data = replay(a.work,a.reverse,choices,refs,guard)
    else:
        data = [readback(i+1) for i in range(6)]
    summary,_ = grade(data,refs,sub,choices,known)
    guard()
    for i,part in enumerate(data,1):
        csv_file(part,packet(i),a.write)
    csv_file(summary,HERE/"metrics/samefloor_summary_001.csv",a.write)
    for q in summary:
        print(q["mode"],q["seed"],*(q[f] for f in ("eligible","strict","tenth","above","below","small")))
    result = all(q["small"] for q in summary) and summary[-1]["strict"]>0
    print("gate",int(result),"elapsed",round(time.monotonic()-start,3))


if __name__=="__main__":
    main()
