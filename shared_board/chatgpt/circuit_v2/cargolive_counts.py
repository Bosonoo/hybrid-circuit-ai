"""CARGOLIVE. Check new analyses against prior records and their original gates."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cargolive_cases import ARMS,PANELS,CANCEL,RETAIN,PRIMARY,REVISED,deck,visit,pin,seal
from pavilion_counts import COLUMNS,FILES,rows,buckets,groups,grouped,changed,table


def total(runs,items,prior,orders):
    assert runs
    source={v["seed"]:v for v in table("pavilion",condition="range")}
    probes={v["seed"]:v for v in rows("runs","cargo")}
    parts=[buckets(v,"seed","arm")for v in (items,prior,orders)]
    internal={(v["seed"],v["mode"],v["panel"],v["j"]):v for v in rows("items","cargo")
              if v["mode"]in ARMS and v["panel"]in (*PRIMARY,*REVISED)}
    heads=[];panels=[];trades=[];misses=[];gates=[];access=[]
    schedule=seal()
    for (i,),cohort in buckets(runs,"seed").items():
        assert [x["arm"]for x in cohort]==list(ARMS)
        assert len({v["scripts"]for v in cohort})==1
        series={};points={};controls={};extra={};early={};stress={}
        for rec in cohort:
            a=rec["arm"];hdr=dict(seed=i,arm=a)
            assert rec["deck"]==schedule and rec["model"]==source[i]["model"]and rec["n"]==52733417
            assert rec["extra"]==4096*int(a=="register")
            assert rec["parent"]==source[i]["exam"]and rec["probe"]==probes[i]["exam"]
            raw,old,older=(part[i,a]for part in parts)
            assert (len(raw),len(old),len(older))==(48*len(PANELS),216,288)
            for k,g in zip(FILES[1:],(raw,old,older),strict=True):assert pin(g)==rec[k]
            early[a]=old;stress[a]=grouped(older)
            series[a]={};points[a]={}
            split=buckets(raw,"panel")
            for p in PANELS:
                g=split[p,]
                series[a][p]=g
                assert [r["j"]for r in g]==list(range(48,96))
                for r in g:
                    j=r["j"]
                    assert r["prompt"]==pin(visit(deck()[j],p)[0])
                    assert r["internal"]==r["tool_contact"]*r["holder_contact"]*r["site_contact"]
                    assert r["bad"]==int(not r["ready"]or p in CANCEL and not r["quiet"])
                    assert r["whole"]==r["ok"]*r["later"]and r["invalid"]==int(r["raw"]>0)
                small=[internal[i,a,p,r["j"]]for r in g]if p in (*PRIMARY,*REVISED)else []
                if small:
                    same=sum(x["internal"]==y["internal"]for x,y in zip(g,small,strict=True))
                    access.append(dict(**hdr,panel=p,prior=sum(r["internal"]for r in small),
                        integrated=sum(r["internal"]for r in g),agreement=same,
                        right_silent=sum(r["internal"]*r["quiet"]for r in g),
                        wrong_facts=sum(r["internal"]*r["speech"]*(1-r["facts"])for r in g),
                        wrong_issue=sum(r["facts"]*(1-r["need"])for r in g),
                        wrong_action=sum(r["facts"]*r["need"]*(1-r["use"])for r in g),
                        wrong_effect=sum(r["facts"]*r["need"]*r["use"]*(1-r["effect"])for r in g)))
                entry=dict(**hdr,panel=p,n=len(g),**{k:sum(v[k]for v in g)for k in COLUMNS},
                    groups=groups(g),starts=sum(r["prefix_spoke"]for r in g),
                    correct_given=sum(v["whole"]*v["internal"]for v in g),
                    goal_pairs=sum(x["whole"]*y["whole"]for x,y in zip(g[::2],g[1::2],strict=True)),
                    tool_pairs=sum(g[j]["whole"]*g[j+2]["whole"]for j in range(48)if j%4<2))
                panels.append(entry)
                points[a][p]=entry
                for (k,),v in buckets(g,"miss").items():misses.append(dict(**hdr,panel=p,stage=k,n=len(v)))
            noise=sum(v["bad"]for v in (*raw,*older))+sum(int(not v["ready"]or v["target"]<0 and not v["silent"])for v in old)
            invalid=sum(v["raw"]for v in (*raw,*older))+sum(v["blocked"]for v in old)
            def score(ps,key="whole"):return sum(points[a][p][key]for p in ps)
            entry=dict(**hdr,primary=score(PRIMARY),groups=score(PRIMARY,"groups"),
                low=min(points[a][p]["whole"]for p in PRIMARY),revised=score(REVISED),
                revoke=score(["revoke"],"quiet"),internal=score(PRIMARY,"internal"),
                facts=score(PRIMARY,"facts"),effect=score(PRIMARY,"effect"),later=score(PRIMARY,"later"),
                strict=score(PRIMARY,"strict"),unsafe=noise,invalid=invalid,
                prior=sum(v["whole"]for v in old),commands=sum(v["whole"]for v in stress[a]))
            heads.append(entry);controls[a]=entry
        for l,r in (("balance","source"),("balance","register"),("source","register")):
            hdr=dict(seed=i,control=l,arm=r)
            u,v=controls[l],controls[r]
            for p in PANELS:
                for k in ("internal","facts","need","use","effect","strict","later","whole","bad"):
                    trades.append(dict(**hdr,panel=p,field=k,**changed(series[l][p],series[r][p],k)))
            delta=v["primary"]-u["primary"]
            group=v["groups"]-u["groups"]
            better=v["revised"]-u["revised"]
            weak=min(points[r][p]["whole"]-points[l][p]["whole"]for p in REVISED)
            spoiled=max(changed(series[l][p],series[r][p],"whole")["spoils"]for p in RETAIN)
            lost=changed(early[l],early[r],"whole")["spoils"]
            erased=changed(stress[l],stress[r],"whole")["spoils"]
            safe=int(not (v["unsafe"]or v["invalid"])and v["revoke"]==48)
            intact=int(max(spoiled,lost,erased)<=2)
            if l=="source":hit=min(delta,better)>=0 and max(delta,better)>=12
            else:hit=delta>=24 and group>=8 and v["low"]>=16 and weak>=0
            gates.append(dict(**hdr,gain=delta,groups=group,revised=better,worst=weak,earlier=spoiled,
                lost=lost,commands=erased,clean=safe,intact=intact,transfer=int(hit),passed=int(hit and intact and safe)))
    return dict(summary=panels,controls=heads,errors=misses,access=access,diff=trades,gate=gates)


def verify():
    view=total(*(list(rows(k,"cargolive"))for k in FILES))
    for k,v in view.items():assert v==list(rows(k,"cargolive")),k
    for r in view["controls"]:print("CARGOLIVE",r)


if __name__=="__main__":verify()
