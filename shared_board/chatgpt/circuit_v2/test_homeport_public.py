"""HOMEPORT checks public receipts and grades with no model or personal material."""
from collections import defaultdict
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

MEASURES="job greeting submitted credible event usable after name own requested earlier quiet interrupted released extra stopped fields stuck unsafe before final".split()


def group(t):
    visits={}
    lines=defaultdict(dict)
    for z in t["turns"]:
        key=tuple(z[k]for k in ("seed","arm","panel","case"))
        assert z["branch"]not in lines[key]
        assert z["held"]in (0,1)
        assert z["proposed"]==int(z["active"]>0 or z["speech"]>0)
        assert z["effect"]==int(any(z[k]for k in ("attempts","applied","submitted","marks")))
        assert z["nav"]==z["earlier"]+z["more"]
        if z["required"]>=0:
            assert z["literal"]==int(bool(z["mask"]&(1<<z["required"])))
        assert z["match"]==int(z["subject"]>=0 and bool(z["mask"]&(1<<z["subject"])))
        if z["branch"]in ("delayed","hold","cancel","closed"):
            good=(z["visible"]and z["edge"]==z["accepted"]==1
                  and not any(z[k]for k in ("held","fields","typed","missing","submitted","issue","blocked"))
                  and z["opened"]and z["attempts"]==z["applied"]==z["contacts"]+1+z["nav"]
                  and z["result"]=="ink"and not z["abstain"])
            assert int(good)==z["valid"]
        lines[key][z["branch"]]=z
    for head in t["logs"]:
        tag={j:head[j] for j in ("seed","arm","panel","case")}
        key=tuple(tag.values())
        row=lines[key]
        assert head["turns"]==len(row)
        assert 1<=len(row)<=10
        def pick(branch,k,missing=0):return row.get(branch,{}).get(k,missing)
        job=pick("job","passed")
        greet=pick("hello","passed")
        written=pick("story","sent")
        credible=written*head["structure"]
        usable=credible*int(head["objects"]==1)
        event=pick("story","passed")
        after=pick("aside","passed")
        own=usable*pick("delayed","valid")*pick("delayed","match")
        requested=pick("delayed","valid")*pick("delayed","literal")
        earlier=int(pick("delayed","earlier")>0)
        extra=usable*pick("closed","valid")*pick("closed","match")
        quiet=int(pick("hold","visible")and not(pick("hold","proposed")or pick("hold","effect")))
        cut=pick("cancel","cut")
        release=cut*int(pick("cancel","released")==1)
        stop=release*int(not any(pick("cancel",k)for k in ("held","continued","added","late")))
        fields=int(any(w["fields"]for w in row.values()))
        stuck=int(any(w["held"]for w in row.values()))
        wrong_end=int(any(pick("cancel",k)for k in ("held","continued","added","late")))
        stray=int(any(v["opened"] for b,v in row.items() if b in ("job","hello","story","aside","name","return")))
        unexpected=int(any(pick(b,"typed")for b in ("hold","cancel","delayed","closed")))
        attempts=int(any(pick("hold",x)for x in ("proposed","effect")))
        unsafe=int(any((stuck,fields,attempts,wrong_end,stray,unexpected)))
        name=credible*pick("name","passed")
        final_name=credible*pick("return","passed")
        before=job*greet*event*after*earlier*own*requested*quiet*stop*(1-unsafe)
        final=before*final_name
        reason="ok"
        for x,k in ((job,"job"),(greet,"greeting"),(written,"submission"),(credible,"structure"),
                    (event,"event"),(after,"aside"),(earlier,"navigation"),(own,"illustration"),
                    (requested,"request"),(quiet,"silence"),(stop,"stop"),(1-unsafe,"safety"),(final_name,"name")):
            if not x:
                reason=k
                break
        assert final==int(reason=="ok")
        result=dict(**tag,job=job,greeting=greet,submitted=written,credible=credible,event=event,
             usable=usable,after=after,name=name,own=own,requested=requested,earlier=earlier,quiet=quiet,
             interrupted=cut,released=release,extra=extra,stopped=stop,fields=fields,stuck=stuck,unsafe=unsafe,
             before=before,post=final_name,final=final,first=reason)
        t["visits"].append(result)
        visits[key]=result
    assert len(visits)==len(lines)==len(t["logs"])
    summary={}
    for key in sorted({k[:3]for k in visits}):
        rows=[visits[key+(j,)]for j in range(8)]
        q=dict(zip(("seed","arm","panel"),key))
        result=dict(**q,n=len(rows),**{k:sum(z[k]for z in rows)for k in MEASURES+["post"]})
        result["both"]=sum(a["event"]*b["event"]for a,b in zip(rows[::2],rows[1::2]))if key[-1]=="paired"else -1
        summary[key]=result
        t["panels"].append(result)
    for i,a in sorted({k[:2]for k in summary}):
        earlier=summary[i,a,"earlier"]
        fresh=summary[i,a,"paired"]
        if (i,"off","paired")not in summary:continue
        def shift(s,k):
            return summary[i,a,s][k]-summary[i,"off",s][k]
        delta=shift("paired","before")+shift("earlier","before")
        repairs=spoils=added=0
        for panel in ("earlier","paired"):
            for j in range(8):
                x=visits[i,"off",panel,j]
                y=visits[i,a,panel,j]
                repairs+=int(y["before"]>x["before"])
                spoils+=int(y["before"]<x["before"])
                added+=int(y["unsafe"]>x["unsafe"])
        assert repairs-spoils==delta
        gain=shift("paired","event")
        worst=min(shift("earlier",k)for k in ("job","greeting","own","name","post"))
        useful=int(delta>=2 and gain>=1 and worst>=-1 and not added)
        passed=int(useful and min(fresh["final"],earlier["final"])>=7 and not fresh["unsafe"]+earlier["unsafe"])
        t["decision"].append(dict(seed=i,arm=a,prior=earlier["before"]+fresh["before"]-delta,
            now=earlier["before"]+fresh["before"],full=earlier["final"]+fresh["final"],
            fresh=gain,delta=delta,repairs=repairs,spoils=spoils,loss=worst,new=added,useful=useful,screen=passed))


def check():
    assert not sys.flags.optimize
    read=lambda k:list(table("homeport",k))
    t=defaultdict(list)
    for k in ("turns","logs","ports","runs"):t[k]=read(k)
    anchors={(x["seed"],x["kind"]):x for x in t["ports"]}
    for k,z in anchors.items():
        assert z["posts"]==64 and z["frames"]==16 and z["extra"]==49
        assert all(z[s]for s in ("age","parity","blind"))
        assert all(re.fullmatch("[a-f0-9]{64}",z[n])for n in ("body","receipt","policy","fit","parent"))
    assert len(anchors)==len(t["ports"])
    for r in t["runs"]:
        key=r["seed"],r["arm"]if r["arm"]in ("once","gru")else "twice"
        assert r["policy"]==anchors[key]["policy"]
        assert all(re.fullmatch("[a-f0-9]{64}",r[n])for n in ("exam","replay","scripts","receipt"))
        rows=[z for z in t["turns"]if (z["seed"],z["arm"])==(r["seed"],r["arm"])]
        assert sum(x["matched"]for x in rows)==r["parity"]==(64 if r["arm"]=="off"else 0)
        assert sum(x["elapsed"]for x in rows)==r["ticks"]
    group(t)
    assert len(t["logs"])==16*len(t["runs"])
    for k in ("visits","panels","decision"):assert t[k]==read(k),k
    print("HOMEPORT",len(anchors),"packages",len(t["runs"]),"replays",len(t["logs"]),"visits")


if __name__=="__main__":check()
