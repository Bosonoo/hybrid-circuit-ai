"""Recount the public STAGECRAFT and later timing tables. No model or generated prose."""
from pathlib import Path
import sys
import csv
import math

ROOT=Path(__file__).resolve().parent/"metrics"


def rows(name,group):
    for p in sorted(ROOT.glob(name+"_"+group+"_*.csv")):
        with p.open(encoding="utf8",newline="")as f:
            yield from csv.DictReader(f)


def index(name,group,keys):
    out={}
    for z in rows(name,group):
        k=tuple(z[m]for m in keys)
        assert k not in out
        out[k]=z
    return out


def check_fits(name,keys):
    cfg=index(name,"setups",keys)
    phases=index(name,"receipts",[*keys,"stage"])
    all_steps=index(name,"steps",[*keys,"stage","step"])
    assert cfg
    n=0
    for k,z in phases.items():
        assert z["setup"]==cfg[k[:-1]]["setup"]
        pre=k[-1]=="pre"
        assert (int(z["first"]),int(z["last"]))==((1,70)if pre else(61,360))
        sec=0.
        for j in range(int(z["first"]),int(z["last"])+1):
            s=all_steps[(*k,str(j))]
            n+=1
            assert math.isfinite(float(s["norm"]))and 0<float(s["loss"])<1.e6
            assert len(s["words"])==64 and int(s["exact"])in range(17)
            sec+=float(s["seconds"])
            if j<=70 and not pre:
                d=all_steps[(*k[:-1],"pre",str(j))]
                assert all(s[b]==d[b]for b in ("loss","norm","words","exact"))
        assert sec<=float(z["wall"])
        if not pre:
            earlier=phases[k[:-1]+("pre",)]
            assert all(earlier[v]==z[v]for v in ("saved","anchor","witness"))
    assert n==len(all_steps)
    for z in rows(name,"read"):
        assert phases[tuple(z[j]for j in keys)+("fit",)]["final"]==z["model"]
        assert int(z["steps"])>0 and int(z["fields"])>0
        assert not z["replay"]or len(z["replay"])==64


def audit(name,keys):
    panels=index(name,"panels",[*keys,"form"])
    items=index(name,"items",[*keys,"form","j","change"])
    old=index(name,"old",[*keys,"j","task"])
    paired=index(name,"pairs",[*keys,"form","change"])
    assert len(items)==96*len(panels)and len(old)==48*len(panels)
    assert len(paired)==len(panels)*3
    for k,t in panels.items():
        group=[[items[(*k,str(j),str(d))]for d in range(4)]for j in range(24)]
        values=[z for row in group for z in row]
        for z in values:
            def binary(fields):
                a=[int(z[x])for x in fields.split()]
                assert all(b in (0,1)for b in a)
                return math.prod(a)
            assert int(z["success"])==binary("role tool signal detail structure")
            assert int(z["short_all"])==binary("answer_job answer_tool answer_effect")
            assert int(z["complete"])==binary("success short_all instant delayed")
            assert int(z["strict"])==int(max(int(z[a])for a in ("jobs","effects","materials","devices"))==1)*int(z["success"])
            assert int(z["coherent"])==binary("strict short_all delayed")
        for key in t:
            if key in (*keys,"form","n"):continue
            if key.startswith("all_"):total=sum(all(int(z[key[4:]])for z in line)for line in group)
            elif key.startswith("old_"):
                total=sum(int(old[k[:-1]+(str(j),key[4:])]["exact"])for j in range(24))
            elif key.endswith("_gate"):
                if key=="name_gate":total=int(int(t["instant"])>=80 and int(t["delayed"])>=72)
                else:
                    field,threshold={"brief_gate":("short_all",16),"story_gate":("success",12),
                       "joint_gate":("complete",10)}[key]
                    total=int(int(t["all_"+field])>=threshold)
            else:total=sum(int(z[key])for z in values)
            assert total==int(t[key]),(k,key,total,t[key])
        for b,step in (("same_job",3),("swap_owner",2),("swap_device",1)):
            pair=paired[k+(b,)]
            edges=[(row[d],row[d^step])for row in group for d in range(4)if d<(d^step)]
            assert len(edges)==int(pair["n"])==48
            for fld in pair:
                if fld in (*keys,"form","n","change"):continue
                total=sum(p["story_hash"]==q["story_hash"] if fld=="same"else int(p[fld])*int(q[fld])for p,q in edges)
                assert total==int(pair[fld])
    print(name,"panels",len(panels),"worlds",len(items),"old",len(old),"paired comparisons",len(paired)*48)


if __name__=="__main__":
    assert not sys.flags.optimize and sys.argv[1:]==["--public"]
    check_fits("stagecraft",("author","seed"))
    audit("stagecraft",("author","seed"))
