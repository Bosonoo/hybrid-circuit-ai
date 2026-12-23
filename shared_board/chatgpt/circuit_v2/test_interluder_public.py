"""Audit switches and opposite evidence from public tables, no dependencies."""
from collections import defaultdict
from pathlib import Path
import csv
import sys
import math


def rows(k,root_name="interluder_"):
    root=Path(__file__).resolve().parent/"metrics"
    return [x for f in sorted(root.glob(root_name+k+"_*.csv"))for x in csv.DictReader(f.open(encoding="utf8"))]


def key(x):return x["seed"],x["arm"]


def check():
    m=rows("messages")
    t=rows("histories")
    sw=rows("votes")
    fits=rows("fits")
    stats=rows("panels")
    ends=rows("decision")
    steps=rows("steps")
    assert len(m)==len({x["order"]for x in m})==3270 and len(t)==9414
    assert all(int(r["msg"])==n for n,r in enumerate(m))
    keys=set(map(key,fits))
    assert keys==set(map(key,ends)) and len(fits)==len(ends)==len(keys)>0
    assert len(sw)==3270*len(keys) and len(stats)==6*len(keys)
    assert len(steps)==len(keys)*1088 and len({x["cases"]for x in fits})==1
    for s in {x["seed"]for x in fits}:
        group=[v for v in fits if v["seed"]==s]
        assert set(v["arm"]for v in group)=={"rc","gru","sham","bag"}
        for tag in ("inputs","practice","cases","files","ordinary","again"):
            assert len({a[tag]for a in group})==1
        assert len({a["labels"]for a in group if a["arm"]!="sham"})==1
        assert len({a["labels"]for a in group})==2
        for epoch in range(1,17):
            assert len({x["order"]for x in steps if x["seed"]==s and int(x["epoch"])==epoch})==1
    for fit in fits:
        mine=lambda a:[v for v in a if key(v)==key(fit)]
        assert int(fit["parameters"])==137507 and fit["start"]!=fit["final"]
        seq=mine(steps)
        assert [int(x["k"])for x in seq]==list(range(1,1089))
        assert all(int(x["n"])==64 and all(math.isfinite(float(x[c]))for c in ("flow","loss","norm"))for x in seq)
        assert float(seq[0]["flow"])==0 and float(seq[1]["flow"])>0
        z=mine(sw)
        assert [int(r["msg"])for r in z]==list(range(len(m)))
        ok=[]
        for a,b in zip(z,m):
            p=[float(a[s])for s in ("keep","replace","clear")]
            assert min(p)>=0 and abs(sum(p)-1.)<1.e-6 and int(a["decision"])==p.index(max(p))
            ok.append(a["decision"]==b["gold"])
        [final]=mine(ends)
        assert sum(ok)==int(final["correct_unique"])
        first={}
        apart=[]
        blocks=defaultdict(dict)
        for r in t:
            n=int(r["msg"])
            a=(r["form"],r["j"],r["d"])
            if a[0]=="pause":
                assert m[n]["gold"]=="0"
                apart.append(ok[n])
            elif r["kind"]=="-1":
                assert m[n]["gold"]=="1"
                first[a]=ok[n]
            else:
                k=int(r["kind"])
                assert int(m[n]["gold"])==(1,0,0,2)[k]
                blocks[a+(r["edit"],r["pattern"])][k]=n
        assert len(first)==192 and len(apart)==6 and len(blocks)==2304
        assert int(final["initial"])==sum(first.values())and int(final["pause"])==sum(apart)
        decision=all(first.values())and all(apart)and not int(final["changes"])and float(final["logits"])<=2.e-5
        n=sep=0
        assert len({(x["form"],x["edit"])for x in mine(stats)})==6
        for sub in mine(stats):
            subset=[(k,a)for k,a in blocks.items()if k[0]==sub["form"]and k[3]==sub["edit"]]
            assert len(subset)==384
            total=sum(first[key0[:3]]and all(ok[g[i]]for i in range(4))for key0,g in subset)
            correct=[sum(ok[g[j]]for _,g in subset)for j in range(4)]
            assert int(sub["groups"])==total
            assert correct==[int(sub[j])for j in ("revision","possible","elsewhere","withdraw")]
            same=[(g[0],g[j])for _,g in subset for j in (1,2)if m[g[0]]["bag"]==m[g[j]]["bag"]]
            got=sum(ok[a]and ok[b]for a,b in same)
            if key(fit)[1]=="bag":assert not got
            n+=len(same)
            sep+=got
            assert int(sub["identical"])==len(same)and int(sub["pairs"])==got
            passing=min(correct[:3])>=365 and correct[3]==384 and (sub["edit"]=="0"or total>=346)
            assert int(sub["passes_subtest"])==passing
            decision&=passing
        assert int(final["contrasts"])==n==1152 and int(final["both"])==sep
        assert int(final["passed"])==decision
    print("INTERLUDER initial panel",len(fits),"fits",len(sw),"unique decisions",sum(int(x["passed"])for x in ends),"passes")


def check_extra():
    docs=rows("extra")
    messages=rows("messages")
    assert len(docs)==6144 and len({r["order"]for r in docs+messages})==9414
    assert rows("messages","interlude_")==messages
    course=rows("course")
    initial={key(z):z for z in rows("fits","interlude_")}
    fits={key(z):z for z in rows("fits")}
    assert fits.keys()<=initial.keys()
    first_rows=[v for v in rows("histories")if v["kind"]=="-1"and v["form"]!="pause"]
    assert len(first_rows)==192
    swings={key(z):z for z in rows("swings")}
    transfer=rows("transfer")
    assert len(transfer)==2*len(fits)
    additional=defaultdict(list)
    for z in rows("additional"):
        additional[key(z),z["course"]].append(z)
    prior=defaultdict(list)
    old_done={}
    for name,kind in (("original","interlude_"),("varied","interluder_")):
        for z in rows("votes",kind):prior[key(z),name].append(int(z["decision"]))
        for z in rows("decision",kind):old_done[key(z),name]=z
    def validate(r,**kw):
        assert all(int(r[k])==v for k,v in kw.items()),(r,kw)
    def delta(data,a,b):
        oks=[int(z["gold"])for z in data]
        return (sum(x!=g and y==g for x,y,g in zip(a,b,oks,strict=True)),
                sum(x==g and y!=g for x,y,g in zip(a,b,oks,strict=True)))
    for k,row in fits.items():
        assert row["reference"]==initial[k]["final"]and row["final"]!=row["reference"]
        assert all(row[t]==initial[k][t]for t in ("start","labels","cases","parameters","method"))
        path=[q for q in course if q["seed"]==k[0]]
        assert len(path)==16 and all(v["kept"]=="1280"for v in path)
        validate(row,new_count=sum(int(z["pieces"])for z in path))
        alternatives=[]
        for name in ("original","varied"):
            stamp=k,name
            old=old_done[stamp]
            older=prior[stamp]
            first={(v["form"],v["j"],v["d"]):older[int(v["msg"])]==1 for v in first_rows}
            assert len(first)==192
            sets=defaultdict(dict)
            out=[]
            for j,(doc,a) in enumerate(zip(docs,additional[stamp],strict=True)):
                assert int(a["msg"])==int(doc["msg"])==j
                q=[float(a[x])for x in ("keep","replace","clear")]
                assert min(q)>=0 and abs(sum(q)-1.)<1e-6
                y=q.index(max(q))
                assert y==int(a["decision"])
                out.append(y)
                group=doc["form"],doc["j"],doc["d"],doc["pattern"]
                t=int(doc["kind"])
                assert int(doc["gold"])==(1,0,0,2)[t]
                sets[group][t]=(int(y==int(doc["gold"])),doc["bag"])
            alternatives.append(out)
            assert len(sets)==1536
            n=[sum(r[j][0]for r in sets.values())for j in range(4)]
            groups=sum(first[u[:3]]and all(v[j][0]for j in range(4))for u,v in sets.items())
            same=[v[0][0]and v[j][0]for v in sets.values()for j in (1,2)if v[0][1]==v[j][1]]
            assert same and (k[1]!="bag"or not any(same))
            [z]=[v for v in transfer if key(v)==k and v["course"]==name]
            passes=old["passed"]=="1"and int(old["both"])>=922 and min(n[:3])>=1460 and n[3]==1536
            yes=passes and groups>=1383 and 5*sum(same)>=4*len(same)and float(z["error"])<=2.e-5 and z["changes"]=="0"
            validate(z,first=sum(first.values()),old=int(old["correct_unique"]),initial=int(old["passed"]),
                     old_pairs=int(old["both"]),changed=n[0],considered=n[1],different=n[2],withdraw=n[3],
                     complete=groups,pairs=len(same),joint=sum(same),passed=int(yes))
        a,b=delta(messages,prior[k,"original"],prior[k,"varied"])
        x,y=delta(docs,*alternatives)
        validate(swings[k],repairs=a,spoils=b,fixed=x,hurt=y)
    print("INTERLUDER additional",len(fits),"paired fits",sum(map(len,additional.values())),
          "decisions",sum(int(v["passed"])for v in transfer),"passes")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    check()
    check_extra()
