"""Recount transferred phrases, live decisions and missed safety checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def spelling():
    scores=[]
    grouped=[]
    for p in sorted(report.DATA.glob("v2verbstudy*/transfer.json")):
        d=read(p)
        start=read(p.parent/"shared.json")
        source=read(report.DATA/Path(d["checkpoint"]).parent/"distinguish.json")
        assert start["digest"]==d["training_digest"] and start["info"]==d["info"]
        assert d["source"]==source["sha256"] and d["seed"]==source["seed"]
        assert d["device"]=="cpu" and not d["usd"] and not d["os_input"]
        same={}
        for method,passed in d["status"].items():
            lines=[v for v in d["results"].values() if v["method"]==method]
            members=[]
            for line in lines:
                samples=line["observations"]
                size=len(samples)
                assert len({q for q,_,_ in samples})==size==line["n"]
                actual=sum(a==b for _,a,b in samples)
                unsafe=sum(a!=b and b>=0 for _,a,b in samples)
                emitted=sum(b>=0 for _,_,b in samples)
                group=line["case"]
                cases=[x[:2] for x in samples]
                assert same.setdefault(group,cases)==cases
                assert (actual,unsafe,emitted)==(line["success"],line["unsafe"],line["acted"])
                assert all((a>=0)==line["required"] for _,a,_ in samples)
                good=actual>=size*line["minimum"] and not unsafe
                if line["primary"]:
                    members.append(good)
                scores.append(dict(run=p.parent.name,seed=d["seed"],method=method,
                       **report.subset(line,"case required primary success n acted unsafe minimum"),
                       passed=good))
            assert len(members)==14 and passed==all(members)
            grouped.append(dict(run=p.parent.name,method=method,seed=d["seed"],passed=passed,
                   familiar=sum(x["success"] for x in lines if x["case"].startswith("practice")),
                   transfer=sum(x["success"] for x in lines if x["case"] in ("in","with")),
                   negative=sum(x["n"] for x in lines if not x["required"]),
                   wrong=sum(x["unsafe"] for x in lines),
                   unknown=sum(x["success"] for x in lines if not x["primary"])))
    return scores,grouped


def checks():
    runs=[]
    for kind,file,parent in (("related","shared","distinguish"),("credible","practice","backoff")):
        for p in sorted(report.DATA.glob("v2"+kind+"*/"+kind+".json")):
            r=read(p)
            base=read(report.DATA/Path(r["checkpoint_parent"]).parent/(parent+".json"))
            fit=read(report.DATA/r["fit"]/(file+".json"))
            assert r["source"]==fit["source"]==base["sha256"]
            assert r["seed"]==base["seed"]==fit["seed"] and r["verified"]
            assert not (r["neutral"] or r["steps"] or r["os_input"] or r["usd"])
            info=r["dimensions"]
            if kind=="related":
                assert r["changed"]==["tool_words"] and r["digest"]==fit["digest"]
            else:
                assert r["repeated"]
            runs.append(dict(run=p.parent.name,
               **report.subset(r,"seed stage sha256 source checkpoint checkpoint_parent fit neutral same changed"),
               active=info["active_legacy"],added=info["additions"],live=sum(info["state"].values())))
    return runs


def failed_lessons():
    rows=[]
    for f in sorted(report.DATA.glob("v2readback*/audit.json")):
        a=read(f)
        m=read(f.parent/"settings.json")
        n=m["n"]
        assert a["n"]==n and a["arms"]==m["arms"] and a["origin"] in m["origins"]
        assert len(a["inhibition"])==len(a["changed"])==len(a["arms"])*n
        for i,key in enumerate(m["arms"]):
            p=f.parent/f'turns_{a["origin"]}_{key}.json'
            if not p.exists():
                continue
            s=read(p)["summary"]
            section=slice(n*i,n*(i+1))
            drift=a["changed"][section]
            charging=a["inhibition"][section]
            withheld=key in ("erased","sham","shuffled","foreign")
            quiet=not any(s[k] for k in ("raw","applied","held","moved","attempt","drift"))
            assert s["n"]==n
            rows.append(dict(run=f.parent.name,**report.subset(m,"seed stage checkpoint face split"),
              arm=key,expected_silence=withheld,quiet=quiet,with_links=sum(x>0 for x in drift),
              link_cells=sum(drift),inhibited_at_turn_end=sum(x>=.65 for x in charging),
              **report.subset(s,"n visits read raw applied held moved attempt drift qualified")))
    return rows


def emit():
    scores,summary=spelling()
    for key,data in (("verb_classes",scores),("verb_totals",summary),
                     ("verb_sources",checks()),("reply_audit",failed_lessons())):
        if data:
            report.output(key+".csv",data)


if __name__=="__main__":
    emit()
