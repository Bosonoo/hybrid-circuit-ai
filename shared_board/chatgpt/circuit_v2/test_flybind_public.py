"""Recount FLYBIND experiments on the public tables with the standard library."""
from pathlib import Path
import sys,math,re
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from flybind_grade import d,score,ARMS,HOLDERS,KINDS,EVENTS

RAW=("fits","learning","runs","reports","answers","restart")
NORM=("panels","decision")


def audit(t):
    key=lambda v:(v["seed"],v["reader"],v["arm"])
    parent={(v["seed"],v["reader"]):v for v in table("flytaler","fits")if v["course"]=="joint"}
    data={(v["seed"],v["reader"],v["step"]):v for v in table("flytaler","learning")if v["course"]=="joint"}
    back={(v["seed"],v["arm"]):v for v in table("flytaler","runs")if v["course"]=="joint"}
    fitted={}
    traces=defaultdict(list)
    known={}
    def same(a,b):
        assert known.setdefault(a,b)==b,a
    for r in t["learning"]:
        i,k,a=key(r)
        ref=data[i,k,r["step"]]
        for term in ("labels","stream","parent","ticks","pauses","order","available","moved"):
            assert r[term]==ref[term]
        for q in ("grad","loss"):assert math.isfinite(float(r[q]))and float(r[q])>=0
        traces[i,k,a].append(r)
    for r in t["fits"]:
        i,k,a=z=key(r)
        assert z not in fitted and a in ARMS[:-1]and k in KINDS[:-1]
        compact=a=="compact"
        assert r["n"]==((1286 if compact else 1278)if k=="rc"else 1302)
        assert r["width"]==((96 if compact else 144)if k=="rc"else(72 if compact else 108))
        assert r["steps"]==768 and r["checked"]==10 and r["parent"]==parent[i,k]["last"]
        assert r["start"]!=r["last"]and float(r["seconds"])>0 and float(r["again"])>0
        assert all(re.fullmatch("[0-9a-f]{64}",r[q])for q in ("fit","repeat","cut","weights","rows","scripts","wire"))
        if not compact:same(("start",i,k),r["start"])
        same(("wire",k,a),r["wire"])
        rows=traces.pop(z)
        assert [v["step"]for v in rows]==list(range(1,769))and r["last"]==rows[-1]["net"]
        fitted[z]=r
    assert not traces
    for k in KINDS[:-1]:
        wires={a:r["wire"]for (i,u,a),r in fitted.items()if k==u}
        assert len(wires)==len(set(wires.values()))
    trials={}
    starts=defaultdict(set)
    for v in t["restart"]:
        k=(v["seed"],v["arm"])
        assert v["cut"]==14 and 0<=float(v["gap"])<.0001
        name=v["mark"]
        assert name not in starts[k]and all(len(v[q])==64 for q in ("file","initial","later","seen","words"))
        starts[k].add(name)
    for v in t["runs"]:
        i,a=v["seed"],v["arm"]
        assert (i,a)not in trials
        for k in KINDS[:-1]:
            cand=parent[i,k]if a=="full"else fitted[i,k,a]
            assert v[k]==cand["last"]
        for holder in HOLDERS:
            assert v[holder]==back[i,holder]["relay"]
            assert v["source"+holder]==back[i,holder]["replay"]
        assert starts.pop((i,a))=={k+"_"+h+"_bag"for h in HOLDERS for k in KINDS[:-1]}
        trials[i,a]=v
    assert not starts
    def block(v):
        j=v["j"]
        size=4 if v["panel"]in d.OLD else 8
        assert 0<=j<len(d.histories(v["panel"]))
        return (v["seed"],v["arm"],v["reader"],v["panel"],j//size)
    for v in t["reports"]:
        for label in ("charge","levels","judge","seen"):
            same((label,block(v)),v[label])
        if v["reader"]=="ideal":
            same(("oracle",v["panel"],v["j"]),v["levels"])
    for v in t["answers"]:
        q=(block(v),v["holder"],v["side"])
        same(("trial",q),(v["history"],v["answer"]))
        if v["reader"]=="ideal":
            n="spaced"if v["panel"]=="hidden"else v["panel"]
            same(("ideal",v["seed"],n,v["j"],v["holder"],v["side"]),v["values"])


def test():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in RAW:t[k]=list(table("flybind",k))
    audit(t)
    score(t)
    for k in NORM:assert t[k]==list(table("flybind",k)),k
    print("FLYBIND",len(t["fits"]),"fits",len(t["runs"]),"exams",len(t["answers"]),"rows",
          [v for v in t["decision"]if v["reader"]=="rc"and v["holder"]=="slots"])


if __name__=="__main__":test()
