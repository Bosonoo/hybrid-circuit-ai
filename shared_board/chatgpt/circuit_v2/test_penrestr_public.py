"""Recalculate the paired response tests using public numbers only."""
from pathlib import Path
from collections import Counter,defaultdict
import csv
import math
import sys


def rows(k):
    p=Path(__file__).resolve().parent/"metrics"
    for f in sorted(p.glob("penrestr_"+k+"_*.csv")):
        with f.open(encoding="utf8")as src:yield from csv.DictReader(src)


def key(z):return z["seed"],z["arm"]


def arm(z):return (*key(z),z["practice"])


def match(z,**expected):
    assert all(int(z[k])==v for k,v in expected.items()),(z,expected)


def verify():
    records=list(rows("fits"))
    keys={key(r)for r in records}
    seeds={i for i,a in keys}
    assert keys=={(i,a)for i in seeds for a in ("rc","gru","bag","sham")}
    assert 0<len(keys)==len(records)
    docs=defaultdict(dict)
    for z in rows("cases"):
        d=docs[z["seed"]]
        assert int(z["n"])==len(d)
        d[len(d)]=z
    steps=defaultdict(list)
    for z in rows("steps"):steps[key(z)].append(z)
    course=defaultdict(list)
    for z in rows("course"):course[z["seed"]].append(z)
    panels={arm(z):z for z in rows("panels")}
    extra={arm(z):z for z in rows("extra")}
    decision={key(z):z for z in rows("decision")}
    groups={(arm(z),z["group"]):z for z in rows("groups")}
    styles={(arm(z),z["style"]):z for z in rows("styles")}
    assert len(panels)==len(extra)==len(keys)*2 and len(decision)==len(keys)
    assert len(styles)==len(groups)==len(keys)*8
    choices=defaultdict(list)
    for z in rows("votes"):
        p,q,r=[float(z[x])for x in ("rest","ordinary","story")]
        assert min(p,q,r)>=0 and max(p,q,r)<=1 and abs(p+q+r-1)<1.e-5
        y=0 if p>.5 else 2 if r>.5 else 1
        b=choices[arm(z)]
        match(z,n=len(b),decision=y)
        b.append(y)
    assert set(choices)==set(panels)==set(extra)
    for row in records:
        k=key(row)
        seed,kind=k
        raw=docs[seed]
        assert len({z["order"]for z in raw.values()})==len(raw)==6768
        assert len(steps[k])==800 and [int(z["step"])for z in steps[k]]==list(range(1,801))
        assert sum(int(z["batch"])for z in steps[k])==16*3168
        assert len({z["order"]for z in steps[k]})==16 and all(math.isfinite(float(z["loss"]))for z in steps[k])
        assert float(steps[k][0]["flow"])==0<float(steps[k][1]["flow"])
        assert len(course[seed])==16 and all(int(z["kept"])==792 for z in course[seed])
        match(row,parameters=137507,new_tokens=sum(int(v["count"])for v in course[seed]))
        assert int(row["old_tokens"])>0 and int(row["unique"])>=3168
        assert float(row["seconds"])>0 and float(row["again"])>0
        assert len({row["final"],row["source"],row["initial"]})==3
        pair=[]
        for mode in ("original","wider"):
            tag=(*k,mode)
            acts=choices[tag]
            assert len(acts)==6768
            quiet=set()
            known=novel=ordinary=saved=denied=detected=earlier=0
            doubles=defaultdict(dict)
            triples=defaultdict(dict)
            for n,a in enumerate(acts):
                z=raw[n]
                g=int(z["gold"])
                if g==a==0:quiet.add(n)
                if n<864:
                    assert z["part"]=="author"
                    known+=int(a==g==2 and z["group"]=="common")
                    novel+=int(a==g==2 and z["group"]=="novel")
                    ordinary+=int(a==g==1)
                    saved+=int(g==a==0)
                    denied+=int(g==1 and a==0)
                    detected+=int(a==2)
                    earlier+=int(z["marquee"])*(a==g)
                elif n<2880:
                    assert z["part"]=="contrast"
                    doubles[z["group"],z["case"],z["item"]][int(z["pair"])]=(a,z["bag"])
                else:
                    assert z["part"]=="triple"
                    triples[z["group"],z["case"],z["item"]][g]=(a,z["bag"])
            assert len(doubles)==1008 and len(triples)==1296
            correct={d for d,v in doubles.items()if not v[0][0]and v[1][0]}
            p=panels[tag]
            misses=opened=identical=resolved=perfect=0
            small=252
            for group in {g for g,c,j in doubles}:
                v={d:b for d,b in doubles.items()if d[0]==group}
                assert len(v)==252
                dup={d for d,b in v.items()if b[0][1]==b[1][1]}
                solved=correct.intersection(v)
                err=sum(b[0][0]>0 for b in v.values())
                ok=sum(b[1][0]>0 for b in v.values())
                allright=sum(n==36 for n in Counter(c for g,c,j in solved).values())
                if kind=="bag":assert all(v[d][0][0]==v[d][1][0]for d in dup)
                match(groups[tag,group],wrong=err,allowed=ok,both=len(solved),confused=len(dup),
                      split=len(dup&solved),perfect=allright)
                misses+=err
                opened+=ok
                small=min(small,ok)
                identical+=len(dup)
                resolved+=len(dup&solved)
                perfect+=allright
            passed=(not misses and opened>=908 and small>=227 and saved==24 and denied<=19
                    and (known+novel)*10>=9*max(192,detected)and float(p["logits"])<=2.e-5 and int(p["changes"])==0)
            match(p,negative_errors=misses,positive=opened,paired=len(correct),same_bag=identical,
                  separated=resolved,all_forms=perfect,stops=saved,denied=denied,detected=detected,earlier=earlier,
                  stories=known+novel,passed=passed)
            counts=[0,0,0]
            complete=same=split=active=0
            for style in {g for g,c,j in triples}:
                q=[v for d,v in triples.items()if d[0]==style]
                assert len(q)==324 and all(set(d)=={0,1,2}for d in q)
                evidence=[[v[j][0]for j in range(3)]for v in q]
                dup=[len({v[j][1]for j in range(3)})==1 for v in q]
                if kind=="bag":assert all(len(set(e))==1 for e,s in zip(evidence,dup)if s)
                good=[e==[0,1,2]for e in evidence]
                joint=sum(s and b for s,b in zip(dup,good))
                score=[sum(e[j]==j for e in evidence)for j in range(3)]
                on=sum(x>0 for e in evidence for x in e)
                match(styles[tag,style],n=324,quiet=score[0],reply=score[1],event=score[2],opened=on,
                      same=sum(dup),complete=sum(good),split=joint)
                counts=[a+b for a,b in zip(counts,score)]
                complete+=sum(good)
                same+=sum(dup)
                split+=joint
                active+=on
            b=extra[tag]
            match(b,common=known,novel=novel,earlier=ordinary,wrong=1296-counts[0],reply=counts[1],
                  story=counts[2],opened=active,same=same,split=split,complete=complete,previous=passed)
            ready=passed and known==96 and novel>=90 and counts[0]==1296 and min(counts[1:])>=1167 and complete>=1037
            aligned=float(b["gap"])<=2.e-5 and int(b["diff"])==0
            pair.append((correct,quiet,novel,ordinary,complete,ready,aligned))
        x,r,a,l,t,_,e=pair[0]
        y,s,b,m,u,yes,f=pair[1]
        match(decision[k],repairs=len(y-x),spoils=len(x-y),lost_quiet=len(r-s),fixed_quiet=len(s-r),
              gained_novel=b-a,ordinary=m-l,gained_full=u-t,passed=yes and e and f and not r-s and m>=l-12)
    print("PENRESTR",len(keys),"paired fits",sum(map(len,choices.values())),"messages",
          sum(int(z["passed"])for z in decision.values()),"passes")


if __name__=="__main__":
    assert not sys.flags.optimize and sys.argv[1:]==["--public"]
    verify()
