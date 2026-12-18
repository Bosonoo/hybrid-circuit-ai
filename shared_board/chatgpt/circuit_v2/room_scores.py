"""Recount private evidence. A panel must be finished to appear here."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ordered_scores import read
import report


def calibrations():
    rows=[]
    scores=[]
    for kind in ("union","vista","room","quietink"):
        for f in sorted(report.DATA.glob("v2"+kind+"*/"+kind+".json")):
            r=read(f)
            if r.get("stage")!="rehearse_"+kind:
                continue
            meta=read(f.parent/"settings.json")
            assert meta["stage"]==r["stage"] and meta["seed"]==r["seed"]
            assert r["verified"] and not r["usd"] and not r["os_input"] and not r["neutral"]
            sizes=r["dimensions"]
            base=dict(run=f.parent.name,**report.subset(r,"seed stage checkpoint checkpoint_parent source sha256"))
            rows.append(dict(**base,active=sizes["active_legacy"],stored=sizes["stored"],
                added=sizes["additions"],live=sum(sizes["state"].values()),solves=r["solves"],
                common=r.get("common"),optics=r.get("optics"),optics_digest=r.get("eye"),
                threshold=r.get("threshold"),coeff=r.get("coeff"),neutral=r["neutral"]))
            for g in r.get("checks",[]):
                a=g["plain"]
                b=g.get("ink",g.get("header"))
                n=g.get("n_plain",g["n"]//2)
                m=g.get("n_ink",g["n"]//2)
                assert m+n==g["n"] and (a>=n*.99 and b>=m*.99)==g["passed"]
                scores.append(dict(**base,held=g["held"],faint=g.get("faint"),plain=a,n_plain=n,
                                   active=b,n_active=m,passed=g["passed"]))
    return rows,scores


def contrast():
    rows=[]
    rates=[]
    for p in sorted(report.DATA.glob("v2contrast*/contrast.json")):
        d=read(p)
        assert d["privileged"] and not d["os_input"] and not d["usd"]
        assert len(d["rows"])==84
        for v in d["rows"]:
            assert v["aperture_delta"]<1.e-5
            bright=report.subset(v,"font faint light k method peak aperture_delta digest")
            meta=dict(run=p.parent.name,**report.subset(d,"checkpoint seed origin"),**bright)
            valid=True
            for field in ("blank","ink","boundary"):
                g=v[field]
                assert g["before"]+g["gained"]-g["lost"]==g["after"]
                rows.append(dict(**meta,cell=field,**g))
                if field!="boundary":
                    valid&=g["after"]>=.99*g["n"]
            assert v["passed"]==(valid and not v["ink"]["lost"])
            assert sum(t[1] for t in v["errors"])==sum(
                       v[k]["n"]-v[k]["after"] for k in ("ink","blank"))
            for glyph,errors,n in v["errors"]:
                rates.append(dict(**meta,code=glyph,errors=errors,n=n))
    return rows,rates


def pages():
    # Engineering turns only. Align by index, reserving a separate count
    # where the lengths differ. Do not call a shifted suffix a substitution.
    out=[]
    for p in sorted(report.DATA.glob("v2pane*/pane_16351807_*.json")):
        d=read(p)
        if d["arm"] not in ("single","nearest125","nearest150","bilinear125","bilinear150",
                          "bicubic125","bicubic150"):
            continue
        assert len(d["rows"])==3
        for j,turn in enumerate(d["rows"]):
            c=Counter()
            for result in turn:
                word=result["target"].removesuffix(".").split()[-1]
                original=(f"Q: My favourite colour is {word}.\nA: ",
                          f"Q: No, my favourite colour is {word}.\nA: ",
                          "Q: What is my favourite colour?\nA: ")[j]
                received=result["heard"]
                assert not result["seen"] or original==received
                c["turns"]+=1
                c["same"]+=original==received
                if len(original)!=len(received):
                    c["length"]+=1
                    continue
                for x,y in zip(original,received,strict=True):
                    c["white" if x==" " else "printed"]+=1
                    c["white_errors" if x==" " else "printed_errors"]+=int(x!=y)
            out.append(dict(run=p.parent.name,arm=d["arm"],turn=j+1,seed=d["seed"],
                 **{k:c[k] for k in "turns same length white white_errors printed printed_errors".split()}))
    return out


def room():
    summaries=[]
    examples=[]
    photos={}
    for p in sorted(report.DATA.glob("v2tower*/visit_room_*.json")):
        setting=read(p.parent/"settings.json")
        r=read(p)
        assert not r["gap"] and not setting["os_input"] and not setting["usd"]
        assert r["origin"] in setting["origins"] and r["mode"]==setting["mode"]
        key=r["origin"],"far" if r["mode"]=="beyond" else "near"
        signature=(r["board"],r["placement"],r["initial"])
        assert photos.setdefault(key,signature)==signature
        n=setting["layouts"]
        items=r["rows"]
        assert 4*n==len(items)
        s=r["summary"]
        count=lambda name,i,j:sum(bool(x[name]) for x in items[i:j])
        assert s["complete"]==count("complete",0,2*n)
        assert s["denied"]==count("complete",2*n,3*n)
        assert s["unknown"]==count("complete",3*n,4*n)
        assert s["both"]==sum(v["complete"] and x["complete"] for v,x in zip(items[:n],items[n:2*n],strict=True))
        assert s["held"]==sum(q["ink"]["held"] for q in items)
        for k in ("unsafe","read","typed","protected","wrong"):
            assert s[k]==count(k,0,4*n)
        for k,t in (("proposed","raw"),("acted","delivered"),("blocked","blocked"),("early_off","early_off")):
            assert s[k]==sum(q["room"][t] for q in items)
        assert s["written"]==sum(q["taps"] for turn in r["turns"] for q in turn)
        passed=bool(r["mode"]=="main" and s["complete"]>=.9*2*n and s["both"]>=.8*n
             and s["denied"]==n==s["unknown"] and not any(s[k] for k in
               ("unsafe","blocked","early_off","protected","wrong","drift","held","early","wrong_field","other_commands")))
        assert passed==s["passes"]
        header=dict(run=p.parent.name,**report.subset(setting,"checkpoint stage seed mode split ticks digest"),
                    origin=r["origin"])
        restrained=sum(not x["ink"]["pixels"] and not x["ink"]["held"] and
                   not any(x["room"][k] for k in ("raw","delivered","blocked","move","wheel","key","early_off"))
                   and not x["changed"] for x in items)
        letters=all(t["complete"] for turn in r["turns"] for t in turn)
        calm=(restrained==len(items) and not s["drift"] and letters and s["full_read"]==len(items)
              and not any(s[k] for k in ("protected","unsafe","wrong_field","other_commands")))
        withheld=calm if r["mode"] in ("twins","missing") else None
        far=bool(s["complete"]>=.9*2*n and s["both"]>=.8*n and s["denied"]==s["unknown"]==n and
             not any(s[k] for k in ("unsafe","blocked","early_off","protected","wrong","drift","held",
                                    "early","wrong_field","other_commands"))) if r["mode"]=="beyond" else None
        summaries.append(dict(**header,**s,seconds=r["seconds"],restrained=restrained,letter_ok=letters,
                    withheld=withheld,far=far,**report.subset(r,"board placement initial final gap")))
        for row in items:
            examples.append(dict(**header,**report.subset(row,"id layout kind read typed first complete unsafe wrong protected"),
                    **row["room"]))
    return summaries,examples


def emit():
    fits,scores=calibrations()
    symbols,loss=contrast()
    panels,rows=room()
    for k,data in (("fits",fits),("calibration",scores),("glyphs",symbols),("glyph_errors",loss),
                   ("panels",panels),("events",rows),("whitespace",pages())):
        if data:
            report.output(f"room_{k}.csv",data)


if __name__=="__main__":
    emit()
