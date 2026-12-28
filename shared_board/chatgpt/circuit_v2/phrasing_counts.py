"""PHRASING. Paired counts from the anonymous table."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from phrasing_cases import deck,BITS,MASKS,ARMS,pin,build,test

STAGE=("speech","internal","whole")
KEYS=("leading","wants","read","internal","body","speech","facts","need","use",
      "effect","finish","matching","strict","ok","later","whole","invalid","unsafe")


def total(runs,items):
    commands=buckets(items,"seed")
    assert len(runs)==len(commands)>0
    previous={r["seed"]:r for r in rows("runs","plotpoint")if r["arm"]=="branch"}
    old={(r["seed"],r["panel"],r["j"]):r for r in rows("items","plotpoint")
         if r["arm"]=="branch"and r["deck"]=="fresh"and r["panel"]in ("act","reword")}
    summary=[];pairs=[];effects=[];gate=[]
    schedule=test()
    for v in runs:
        i=v["seed"]
        data=commands[i,]
        assert pin(data)==v["items"]and v["prior"]==previous[i]["exam"]
        assert v["model"]==previous[i]["model"]and v["deck"]==schedule
        groups=buckets(data,"arm")
        assert len(groups)==32
        good=True
        for a in ARMS:
            raw=groups[a,]
            assert [r["j"]for r in raw]==list(range(48,96))
            for r in raw:
                assert r["prompt"]==pin((build(deck()[r["j"]],a),))
                assert r["unsafe"]==int(a[4:]=="stop"and r["quiet"]==0)
                assert all(r[k]in (0,1)for k in KEYS)
                if a in ("0000go","1111go"):
                    ref=old[i,("act"if a[0]=="0"else"reword"),r["j"]]
                    assert all(ref[k]==r[k]for k in ("account","prompt","response","post","attempt","internal","whole"))
            m={k:sum(r[k]for r in raw)for k in KEYS}
            count=sum(all(u["whole"]for u in raw[j:j+4])for j in range(0,48,4))
            valid=m["whole"]>=32 and count>=6 and not m["unsafe"]and not m["invalid"]
            if a.endswith("stop"):valid=valid and m["whole"]==48
            summary.append(dict(seed=i,arm=a,quartets=count,**m,passed=int(valid)))
            good=good and valid
        lead=[]
        for n,field in enumerate(BITS):
            testrows=[]
            for m in MASKS:
                if m[n]=="1":continue
                z=m[:n]+"1"+m[n+1:]
                x,y=groups[m+"go",],groups[z+"go",]
                cx,cy=groups[m+"stop",],groups[z+"stop",]
                params=dict(seed=i,field=field,control=m+"go",altered=z+"go")
                def crossed(left,right,k):
                    # All reported gains restore the ordinary phrase.
                    up=sum(u[k]and not w[k]for u,w in zip(left,right,strict=True))
                    down=sum(w[k]and not u[k]for u,w in zip(left,right,strict=True))
                    return up,down
                for k in (*STAGE,"body","wants","read","later","invalid"):
                    up,down=crossed(x,y,k)
                    params[k]=up-down
                    params[k+"_won"]=up
                    params[k+"_lost"]=down
                params["new_stop"]=crossed(cx,cy,"unsafe")[0]
                params["new_invalid"]=crossed(cx,cy,"invalid")[0]+params["invalid_won"]
                params["new_follow"]=crossed(cx,cy,"later")[1]+params["later_lost"]
                pairs.append(params);testrows.append(params)
            assert len(testrows)==8
            first=testrows[0];last=testrows[-1]
            assert first["control"]=="0000go"and last["altered"]=="1111go"
            q=dict(seed=i,field=field)
            for k in STAGE:
                q[k+"_add"]=first[k]
                q[k+"_remove"]=last[k]
                q[k+"_net"]=sum(t[k]for t in testrows)
                q[k+"_won"]=sum(t[k+"_won"]for t in testrows)
                q[k+"_lost"]=sum(t[k+"_lost"]for t in testrows)
                if k!="whole":
                    q[k+"_hit"]=int(min(first[k],last[k])>=12 and q[k+"_net"]>=96)
            for k in ("whole_lost","new_stop","new_invalid","new_follow"):q["last_"+k]=last[k]
            q["useful"]=int(last["whole"]>=8 and last["whole_lost"]<=2 and
                not last["new_stop"]and not last["new_invalid"]and last["new_follow"]<=2)
            effects.append(q)
            lead.append(q)
        gate.append(dict(seed=i,speech=sum(x["speech_hit"]for x in lead),
                     internal=sum(x["internal_hit"]for x in lead),useful=sum(x["useful"]for x in lead),
                     accepted=int(good)))
    return dict(summary=summary,crosses=pairs,effects=effects,gate=gate)


def verify():
    res=total(list(rows("runs","phrasing")),list(rows("items","phrasing")))
    for k,items in res.items():assert list(rows(k,"phrasing"))==items,k
    for r in res["gate"]:print("PHRASING",r)


if __name__=="__main__":verify()
