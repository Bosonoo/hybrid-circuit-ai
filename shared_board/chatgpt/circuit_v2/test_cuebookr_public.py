"""Recount CUEBOOKR paired results and replay checks from numerical tables."""
import math
from collections import defaultdict
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_stagecraft_public import rows,index,audit


def main():
    s="cuebookr"
    read=lambda n:list(rows(s,n))
    k=("author","seed")
    fits=index(s,"fit",k)
    assert fits
    steps=defaultdict(list)
    plans=index(s,"plans",(*k,"arm","epoch"))
    for z in read("steps"):steps[z["author"],z["seed"],z["arm"]].append(z)
    assert len(steps)==2*len(fits) and len(plans)==12*len(steps)
    for f,fit in fits.items():
        lineage=[z for z in read("lineage")if (z["author"],z["seed"])==f]
        assert {z["tensor"]for z in lineage}==({"reader","mixture","learned","scrambled"}|
                               ({"author"}if f[0]=="onceballadlarge"else set()))
        for v in lineage:
            assert 0<=int(v["changed"])<=int(v["count"])
            assert (v["earlier"]==v["returned"])==(int(v["changed"])==0)
            assert (int(v["changed"])==0)==(float(v["maximum"])==float(v["norm"])==0.)
            if v["tensor"]=="author":assert int(v["changed"])==0
        same=all(z["earlier"]==z["returned"]for z in lineage if z["tensor"]!="scrambled")
        assert int(fit["matched_reader"])==int(same)
        paired=[z for z in read("paired")if (z["author"],z["seed"])==f]
        if fit["exam"]:
            assert len(paired)==136 and sum(int(z["total"])for z in paired)==1632
            for q in paired:
                assert 0<=int(q["unchanged"])<=12
                if q["old_ids"]==q["new_ids"]:assert int(q["unchanged"])==12
        else:assert not paired
        assert int(fit["parameters"])==192*(395+2*int(fit["support"]))
        assert int(fit["episodes"])==1152 and int(fit["paired"])>=1152
        assert float(fit["loss_gap"])<=.00002
        for a in ("linked","permuted"):
            start=(*f,a)
            for i in range(1,13):
                x=plans[(*start,str(i))]
                y=plans[(*f,"linked",str(i))]
                assert x["order"]==y["order"]and x["start"]==y["start"]
                assert (a=="linked")==bool(x["final"]==y["final"])==(int(x["unchanged"])==1152)
            records=steps[start]
            n=int(fit["positions"])
            assert len(records)==12*math.ceil(n/256)
            assert sum(int(z["n"])for z in records)==12*n
            for i,z in enumerate(records):
                assert int(z["step"])==i+1
                assert all(0<=float(z[key])<1.e9 for key in ("grad","loss","activity","evidence","output"))
                assert i!=0 or float(z["activity"])==float(z["evidence"])==0.
                if i<=1:assert float(z["output"])>0
                if i==1:assert float(z["activity"])*float(z["evidence"])>0
    audit(s,(*k,"arm"))
    old=index(s,"old",(*k,"arm","task","j"))
    panels=index(s,"panels",(*k,"form","arm"))
    dec=index(s,"decision",(*k,"form"))
    items=index(s,"items",(*k,"form","arm","j","change"))
    actions=index(s,"acts",(*k,"form","arm","j","change"))
    assert set(items)==set(actions) and len(panels)==len(dec)*4
    for a,x in items.items():
        e=actions[a]
        assert int(x["triple"])==math.prod(int(x[c])for c in ("role","tool","signal","structure"))
        assert int(x["answers"])==sum(int(x["answer_"+c])for c in ("job","tool","effect"))
        for name in ("good","rigorous","applied","checked","any_stem","mentioned","known","right","other","unknown","late"):
            assert x[name]==e[name]
        assert int(x["good"])==int(x["triple"])*int(e["any_stem"])
        assert int(x["rigorous"])==int(x["strict"])*int(e["any_stem"])
        assert int(e["right"])+int(e["other"])==int(e["known"])
        assert int(e["known"])+int(e["unknown"])==int(e["mentioned"])
        assert int(e["late"])+int(e["earlier"])<=int(e["observed"])
    sums=defaultdict(list)
    for row in read("baseline"):
        assert int(row["same"])==int(row["output"])*int(row["trace"])
        sums[row["author"],row["seed"]].append(int(row["same"]))
    passed=0
    for a,d in dec.items():
        fit=fits[a[:2]]
        matches=sums[a[:2]]
        assert len(matches)==18 and sum(matches)==int(fit["matches"])
        verified=bool(fit["replay"])and all(matches)and fit["matched_reader"]=="1"
        trial=lambda arm,metric:int(panels[(*a,arm)][metric])
        learn=lambda metric:trial("linked",metric)
        base=lambda metric:trial("base",metric)
        loss=lambda metric:base(metric)-learn(metric)
        drop=max(loss("old_"+c)for c in ("stop","change","remember","talk"))
        noise=sum(int(old[(*a[:2],"base","stop",str(j))]["exact"])>int(old[(*a[:2],"linked","stop",str(j))]["exact"])
                  for j in range(24))
        copy=learn("same_sentences")/max(1,learn("lines"))-base("same_sentences")/max(1,base("lines"))
        gain=learn("good")-max(base("good"),trial("permuted","good"))
        delta=learn("good")-trial("exchange","good")
        assert abs(float(d["copy_gain"])-copy)<1.e-6
        assert [int(d[t])for t in ("good","sound","gain","effect","loss","answers_lost","names_lost","old_loss",
                  "new_speech","verified")]==[learn("good"),learn("rigorous"),gain,delta,loss("structure"),
                  loss("answers"),loss("delayed"),drop,noise,int(verified)]
        ok=(verified and gain>=15 and delta>=10 and learn("rigorous")>=10 and loss("structure")<=5
              and loss("answers")<=3 and drop<=1 and noise==0 and loss("delayed")<=3 and copy<=.1+1.e-12)
        assert ok==bool(int(d["passes"]))
        passed+=int(ok)
    changes=read("changes")
    assert len(changes)==len(dec)*3*23
    for z in changes:
        f=z["author"],z["seed"],z["form"]
        pairs=[(items[(*f,z["against"],str(j),str(t))],items[(*f,"linked",str(j),str(t))])for j in range(24)for t in range(4)]
        c=z["measure"]
        assert int(z["fixed"])==sum(int(x[c])<int(y[c])for x,y in pairs)
        assert int(z["spoiled"])==sum(int(x[c])>int(y[c])for x,y in pairs)
        assert int(z["fixed"])-int(z["spoiled"])==int(z["revised"])-int(z["old"])
        assert int(z["identical_stories"])==sum(x["story_hash"]==y["story_hash"] for x,y in pairs)
    print("CUEBOOKR",len(fits),"fits",len(dec),"panels",passed,"passes",len(actions),"stories")


if __name__=="__main__":
    assert not sys.flags.optimize and sys.argv[1:]==["--public"]
    main()
