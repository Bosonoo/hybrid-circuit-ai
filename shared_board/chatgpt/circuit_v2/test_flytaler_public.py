"""FLYTALER. Grade complete histories and verify matched exposure across the four courses."""
from collections import defaultdict
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flytaler_cases as d
from test_flytale_public import score,universe,truth,table,SPEC,READERS,SETS

MODES=("hard","cross")


def grade(t):
    golden=universe()
    deck=truth(d.pairs())
    assert all(sum(x!=z for x,z in zip(k[:6],k[6:]))==2 for k in deck)
    for n in d.FRESH:golden[n]=deck
    assert tuple(golden)==d.PANEL
    prior={(v["seed"],v["reader"]):v for v in table("flytale","fits")}
    lessons={(v["seed"],v["reader"],v["step"]):v["stream"]for v in table("flytale","learning")}
    old={(v["seed"],v["arm"]):v for v in table("flytale","runs")}
    base={(v["seed"],v["arm"],v["mode"],v["panel"]):v for v in table("flytale","panels")}
    clocks={}
    def fixed(k,v):
        assert clocks.setdefault(k,v)==v,k
    traces=defaultdict(list)
    for v in t["learning"]:
        i,k,u,j=v["seed"],v["reader"],v["course"],v["step"]
        assert u in d.ARMS[1:]and v["parent"]==lessons[i,k,j]
        assert math.isfinite(float(v["loss"])) and math.isfinite(float(v["grad"]))
        for field in ("labels","parent","ticks","available"):fixed((i,j,field),v[field])
        fixed((i,j,u,"stream"),v["stream"])
        assert v["moved"]==(0 if u=="order"else v["available"])
        fixed((i,j,u=="order","blank"),v["pauses"])
        if u=="gaps":assert not v["order"]
        else:fixed((i,j,"changed"),v["order"])
        traces[i,k,u].append(v)
    fits={}
    for v in t["fits"]:
        i,k,u=tag=v["seed"],v["reader"],v["course"]
        assert v["steps"]==768 and v["checked"]==10
        assert (v["n"],v["width"])==SPEC[k]and v["start"]==prior[i,k]["start"]
        assert v["parent"]==prior[i,k]["last"]and tag not in fits
        fits[tag]=v["last"]
        r=traces.pop(tag)
        assert [v["step"]for v in r]==list(range(1,769)) and r[-1]["net"]==v["last"]
        t["exposure"].append(dict(seed=i,reader=k,course=u,**{
            f:sum(row[f] for row in r)for f in ("order","moved","ticks","available")}))
    assert not traces
    runs={}
    for v in t["runs"]:
        i,a,u=key=v["seed"],v["arm"],v["course"]
        assert u in d.ARMS and key not in runs and i in (1,2,3)
        assert old[i,a]["replay"]==v["source"]and old[i,a]["relay"]==v["relay"]
        for r in SPEC:assert v[r]==(prior[i,r]["last"]if u=="plain"else fits[i,r,u])
        runs[key]=v
    def panel(v):return v["seed"],v["arm"],v["course"],v["mode"],v["panel"]
    counts=defaultdict(list)
    for v in t["blocks"]:
        i,a,u,m,n=tag=panel(v)
        counts[tag].append(v["j"])
        for f in ("judge","seen","length","events"):
            fixed((n,v["j"],f),v[f])
        k=READERS[a]if m=="hard"else ("gru"if a=="slots"else"rc")
        for f in ("reader","levels"):
            fixed((i,u,k,n,v["j"],f),v[f])
    backups=set()
    for v in t["restore"]:
        i,a,u,m,n=tag=panel(v)
        assert n==("fresh"if u=="plain"else"contrast")and v["cut"]==14
        assert tag not in backups and 0<=float(v["gap"])<.0001
        backups.add(tag)
    rows=defaultdict(list)
    for v in t["groups"]:rows[panel(v)].append(v)
    summary={}
    for i,a,u in sorted(runs):
        for m in MODES:
            tag=i,a,u,m
            fields=dict(seed=i,arm=a,course=u,mode=m)
            results={}
            for n,targets in golden.items():
                mark=dict(**fields,panel=n)
                archive=u=="plain"and n in SETS
                if archive:
                    z={**base[i,a,m,n],"course":u}
                else:
                    seq=tag+(n,)
                    values=rows.pop(seq)
                    assert counts.pop(seq)==list(range(len(targets)//4))
                    if n==("fresh"if u=="plain"else"contrast"):backups.remove(seq)
                    if n in ("hidden","blind"):
                        assert all(q["answer"][:6]==q["answer"][6:]for q in values)
                    z=score(mark,values,targets)
                t["panels"].append({**mark,**z,"earlier":int(archive)})
                results[n]=z
            summary[tag]=results
            g=lambda n:results[n]["whole"]
            minimum=min(map(g,SETS[:5]))
            delta=g("contrast")-g("pause")
            read=min(results[n]["reading"]for n in SETS[:5])
            prior_loss=max(base[i,a,m,n]["whole"]-g(n)for n in SETS[:2])
            ordinary=int(minimum>=40 and delta<=2 and g("far")>=32 and g("opposite")>=20
                         and g("opposite")-g("canonical")>=16 and read and prior_loss<=2)
            fresh=int(min(g("fresh"),g("broken"))>=20 and g("fresh")-g("broken")<=2 and
                       g("fresh")-g("blind")>=16 and g("broken")-g("hidden")>=16)
            t["decision"].append(dict(**fields,minimum=minimum,pause_loss=delta,
                prior_loss=prior_loss,read=read,long=g("far"),opposite=g("opposite"),
                combined=g("combined"),pause=g("pause"),fresh=g("fresh"),broken=g("broken"),
                main=ordinary,transfer=fresh,passed=int(m=="hard"and ordinary and fresh)))
    assert not rows and not counts and not backups
    for i,a,m in sorted({(i,a,m)for i,a,u,m in summary}):
        if not all((i,a,u,m)in summary for u in d.ARMS):continue
        def net(left,right,n):
            return summary[i,a,left,m][n]["whole"]-summary[i,a,right,m][n]["whole"]
        order=net("order","plain","combined")
        gaps=net("gaps","plain","pause")
        duo=net("joint","gaps","combined")
        delay=net("joint","order","pause")
        t["effects"].append(dict(seed=i,arm=a,mode=m,order=order,gaps=gaps,duo=duo,delay=delay,
                             factor=int(min(order,gaps,duo,delay)>=16),
                             relative=int(min(duo,delay,net("joint","plain","pause"),
                                              net("joint","plain","combined"))>=16)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","learning","runs","blocks","restore","groups"):t[k]=list(table("flytaler",k))
    grade(t)
    for k in ("exposure","panels","decision","effects"):assert t[k]==list(table("flytaler",k)),k
    print("FLYTALER",len(t["fits"]),len(t["runs"]),t["effects"])


if __name__=="__main__":check()
