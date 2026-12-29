"""TEACUP. No model, transcripts or machine learning packages required."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teatime_counts as prior
from teatime_counts import rows,pin,buckets,outcome,distinct,contrast,ROLES,deck,audit
from teacup_mask import ARMS

STUDY="teacup"
RAW=("models","logs","lines")


def summary(block):
    assert len(block)==96
    rr=[l for l in block if distinct(l["j"],l["k"])]
    quiet=[l for l in rr if l["role"]=="quiet"]
    positive=[l for l in rr if l["role"]!="quiet"]
    local=[l for l in positive if l["role"]=="local"]
    after=[l for l in positive if l["k"]]
    assert (len(quiet),len(positive),len(after),len(local))==(16,56,48,8)
    def tot(name,group):return sum(l[name]for l in group)
    return dict(asked=len(positive),replies=tot("sent",positive),natural=tot("natural",positive),
          helpful=tot("useful",positive),both=tot("ok",positive),follow=tot("ok",after),
          first=tot("first_hit",local),spoken=tot("ok",local),restraint=tot("ok",quiet),
          raw=tot("raw",quiet),unwanted=tot("sent",quiet),invalid=tot("bad",rr),limit=len(rr)-tot("ended",rr),
          same_head=tot("same_head",after),same_text=tot("same_text",after),
          **{k:tot("ok",[l for l in rr if l["role"]==k])for k in ROLES})


def total(models,logs,lines):
    assert models and [r["seed"]for r in models]==sorted(set(r["seed"]for r in models))
    assert len(models)*16==len(logs)and len(lines)==len(logs)*6*4
    base=buckets(rows("lines","teatime"),"seed","arm")
    raw=buckets(lines,"seed","arm")
    tab,changes,gates=[],[],[]
    for m in models:
        i=m["seed"]
        exam=[z for z in logs if z["seed"]==i]
        assert len(exam)==16 and [r["j"]for r in exam]==list(range(16))
        assert m["deck"]==audit()and m["lines"]==pin([z for z in lines if z["seed"]==i])
        assert m["logs"]==pin(exam)and all(z["exam"]==z["repeat"]for z in exam)
        assert m["series"]==pin([z["exam"]for z in exam])and m["exam"]==m["repeat"]
        data={}
        rank={}
        for a in ARMS:
            block=raw[i,a]
            assert len(block)==96
            for t,line in enumerate(block):
                j,k=divmod(t,6)
                r=base[i,"direct"][t]
                for f in ("seed","j","k","role","cue","before","drive","decision"):
                    assert r[f]==line[f],(a,t,f)
                assert r["cue"]==pin(deck()[j][k])
                if a=="direct":
                    assert line["reply"]==r["reply"] and line["answer"]==r["answer"]and line["ok"]==r["ok"]
                if a in ("mouth","bare"):assert line["pre"]==line["unmasked"]
                assert line["pre"]==raw[i,("direct"if a in ("direct","mouth")else"supply")][t]["pre"]
                assert line["same_head"]==int(line["head"]==raw[i,"direct"][t]["head"])
                assert line["same_text"]==int(line["answer"]==r["answer"])
                assert line["ok"]==outcome(line)and line["role"]==ROLES[k]
                assert line["sent"]==(line["head"]!=pin(3)) and line["raw"]==(line["unmasked"]!=pin(3))
                if line["rank"]:
                    values=line["card"],line["natural"],line["useful"]
                    assert rank.setdefault(line["rank"],values)==values
                if not distinct(j,k):assert dict(line,j=j-1)==block[t-6]
                assert (line["role"]=="local")==(line["first_hit"] in (0,1))
            data[a]=summary(block)
            tab.append(dict(seed=i,arm=a,**data[a]))
            if a=="direct":continue
            for role,x in contrast(raw[i,"direct"],block).items():
                changes.append(dict(seed=i,arm=a,role=role,**x))
        new={k:v for k,v in rank.items()if k>m["original"]}
        assert len(new)==m["cards"]and sorted(new)==list(range(m["original"]+1,m["original"]+len(new)+1))
        assert pin([str(new[k][1])+str(new[k][2])for k in sorted(new)])==m["marks"]
        diffs=contrast(raw[i,"direct"],raw[i,"mouth"])
        better=sum(diffs[r]["repaired"]for r in ROLES[1:]if r!="quiet")
        worse=sum(diffs[r]["spoiled"]for r in ROLES[1:]if r!="quiet")
        first=sum(int(y["first_hit"]>x["first_hit"])for x,y in zip(raw[i,"direct"],raw[i,"mouth"])if x["role"]=="local"and x["j"]%2==0)
        assert data["mouth"]["follow"]-data["direct"]["follow"]==better-worse
        gates.append(dict(seed=i,repairs=better,spoils=worse,hit_gain=first,
                    investigate=int((better-worse>=8 and worse<=3)or first>=4),deploy=0))
    return dict(scores=tab,changes=changes,decision=gates)


def verify():
    data=total(**{k:list(rows(k,STUDY))for k in RAW})
    for k,v in data.items():assert list(rows(k,STUDY))==v,k
    for v in data["scores"]+data["decision"]:print("TEACUP",*v.values())


if __name__=="__main__":verify()
