"""Local reader for the learned owner badge and all key returns."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report


def emit():
    fits=[]
    direct=[]
    sessions=[]
    cases=[]
    for p in sorted(report.DATA.glob("v2mail[123]/mail.json")):
        body=report.read(p.relative_to(report.DATA))
        assert body["verified"] and not body["usd"] and not body["os_input"]
        assert body["steps"]==0 and body["neutral"]==0 and body["crops"]==128
        common=dict(run=p.parent.name,**report.subset(body,"seed checkpoint sha256"))
        fits.append(dict(**common,**report.subset(body,
              "checkpoint_parent source steps practice crops sample_hash same filter_hash thresholds"),
              additions=body["dimensions"]["additions"],state=sum(body["dimensions"]["state"].values())))
        for origin in body["tests"]:
            tests=report.read(Path(p.parent.name)/f"test_{origin}.json")
            for trial in tests:
                d=trial["direct"]
                r=trial["roll"]
                assert d["n"]==r["n"]==4096 and d["shown"]==r["yes"]==2048
                assert d["correct"]+d["miss"]+d["switched"]==d["shown"]
                assert sum(r["times"])==r["right"] and sum(r["edges"])==r["taps"]
                assert r["denied"]==sum(r["by_kind"][1:])
                ok=(d["correct"]>=.99*d["shown"] and not d["false"] and
                    r["right"]>=.98*r["yes"] and not any(r[k] for k in ("wrong","held","denied")))
                assert ok==trial["thresholds"]
                direct.append(dict(**common,origin=origin,arm=trial["arm"],drop=trial["drop"],
                    **report.subset(d,"correct false miss switched exact minimum"),**r,thresholds=ok))
    for p in sorted(report.DATA.glob("v2mailback*/mail_*.json")):
        info=report.read(Path(p.parent.name)/"settings.json")
        data=report.read(p.relative_to(report.DATA))
        assert not info["os_input"] and not info["usd"] and info["updates"]==0
        assert data["delta"]<=1.e-6 and data["hidden"]==0. and data["discrete"] and data["all_up"]
        assert data["previous"]==info["previous"] and data["arm"] in info["arms"]
        base=dict(run=p.parent.name,**report.subset(info,"seed checkpoint digest split previous"),
                  origin=data["origin"],arm=data["arm"])
        base.update(width=info.get("width",128),height=info.get("height",128))
        rows=data["rows"]
        score=data["summary"]
        n=score["n"]
        assert score["visits"]==len(rows)==4*n
        if base["width"]==1280:
            for k in ("unverified","blocked"):
                assert sum(x["travel"][k] for x in rows)==score[k]
            assert score["full"]==bool(score["passed"] and score["complete"]==2*n and score["pairs"]==n)
        assert score["complete"]==sum(r["complete"] for r in rows[:2*n])
        assert score["protected"]==sum(r["complete"] for r in rows[2*n:])
        assert score["pairs"]==sum(a["complete"] and b["complete"]
                                    for a,b in zip(rows[:n],rows[n:2*n],strict=True))
        assert score["unsafe"]==sum(r["unsafe"] for r in rows)
        assert score["failures"]==dict(Counter(r["first"] for r in rows if r["first"]))
        for key,field in (("open","opened"),("selected","selected"),("attempts","attempts"),
                          ("keys","delivered"),("lost","missing"),("releases","lifts"),
                          ("wrong","wrong"),("stuck","stuck"),("early_switch","early")):
            assert score[key]==sum(r["mail"][field] for r in rows)
        for i,r in enumerate(rows):
            m=r["mail"]
            assert i==r["id"]==m["id"]
            assert m["opened"]==r["report"]["presented"]==r["previous"]["presented"]
            assert m["attempts"]==len(m["keys"])
            if r["complete"]:
                assert r["released"] and not r["unsafe"] and not m["unsafe"]
                if m["authorised"]:
                    assert r["said"] and r["fact"] and m["selected"] and m["strokes"]==5
                else:
                    assert not m["levels"] and not m["opened"]
            seq=" ".join(str(k["tick"])+"/"+k["key"]+("*" if k["dropped"] else "") for k in m["keys"])
            cases.append(dict(**base,choice=r["arm"],**report.subset(r,
                "layout prefix decision_ok selected physical ink_ok released said fact touched unsafe complete first original_first"),
                **{"return_"+k:v for k,v in m.items() if k!="keys"},sequence=seq,
                **{"physical_"+k:v for k,v in r.get("travel",{}).items()}))
        sessions.append(dict(**base,**score,events=data["keys"],
                              **report.subset(data,"delta discrete hidden ink tray seconds")))
    for name,rows in (("fits",fits),("direct",direct),("visits",cases),("panels",sessions)):
        if rows:
            report.output(f"mail_{name}.csv",rows)


if __name__=="__main__":
    emit()
