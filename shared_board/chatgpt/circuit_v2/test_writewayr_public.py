"""Independent standard-library recount of all public WRITEWAYR presentations and decisions."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import math

ROOT=Path(__file__).resolve().parent/"metrics"
ORIGINAL="original"
FITS=("actual","sorted","sham","gru")
MODES=(ORIGINAL,*FITS,"disconnected")
NEW=("clear","history","rotated","rotated_history")
OLD=NEW
NEW+=("extra","extra_history","extra_rotated","extra_rotated_history")
EXPLICIT=("after","before","pre","post")
SIZE=dict(old=10,opening=12,aside=432,meaning=24,**dict.fromkeys(EXPLICIT,72),**dict.fromkeys(NEW,48))


def table(k):
    for i,p in enumerate(sorted(ROOT.glob("writewayr_"+k+"_*.csv")),1):
        assert p.stem.endswith("_%02d"%i)
        with p.open(encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)


def key(row):
    return row["writer"],int(row["seed"])


def unique(label,suffix=()):
    out={}
    for row in table(label):
        k=key(row)+tuple(row[z] for z in suffix)
        assert k not in out
        out[k]=row
    return out


def verify():
    previous_table={}
    for p in sorted(ROOT.glob("writeway_summary_*.csv")):
        with p.open(encoding="utf8",newline="") as f:
            for row in csv.DictReader(f):
                tag=(*key(row),row["panel"],row["mode"])
                assert tag not in previous_table
                previous_table[tag]=row
    cfg=unique("settings")
    assert cfg
    src=unique("source")
    done={w for w,v in cfg.items() if int(v["complete"])}
    assert done==set(src)
    fits=unique("fit",("mode",))
    parity=unique("parity",("panel","idx"))
    news=unique("presentations",("panel","idx"))
    acts=unique("actions",("panel","idx","mode"))
    totals=unique("summary",("panel","mode"))
    decisions=unique("decision",("mode",))
    assert len(acts)==len(news)*len(MODES)==len(done)*sum(SIZE.values())*len(MODES)
    assert len(totals)==len(done)*len(SIZE)*len(MODES)
    assert len(decisions)==len(done)*len(MODES)
    steps=Counter()
    for s in table("loss"):
        k=key(s)+(s["mode"],)
        assert k in fits
        steps[k]+=1
        assert steps[k]==int(s["update"]) and 0<=int(s["correct"])<=54
        assert all(math.isfinite(float(s[f])) for f in ("loss","norm","first","last"))
        if steps[k]==1:
            assert float(s["first"])==0<float(s["last"])
        elif steps[k]==2:
            assert float(s["first"])>0
    assert all(steps[f]==512 and f[:2] in cfg for f in fits)
    assert all(float(z["gap"])<=1e-5 and max(float(z.get("batched") or 0),float(z["delta"]))<=1e-5 for z in parity.values())
    for who in sorted(done):
        c=cfg[who]
        assert int(c["replayed"])==int(len(src[who]["restart"])==64)
        assert (int(c["steps"]),int(c["examples"]),int(c["parameters"]))==(512,512*54,4227)
        assert len({fits[who+(f,)]["before"] for f in FITS})==2
        assert len({fits[who+(f,)]["after"] for f in FITS})==4
        assert all(who+("practice",str(j)) in parity for j in range(8))
        def count(p,m,z): return int(totals[who+(p,m)][z])
        for p,n in SIZE.items():
            rows=[who+(p,str(j)) for j in range(n)]
            for m in MODES:
                q=Counter()
                groups=defaultdict(list)
                for k in rows:
                    v=news[k]
                    original=acts[k+(ORIGINAL,)]
                    y=int(v["y"])
                    a=acts[k+(m,)]
                    chosen=int(a["action"])
                    frozen=int(original["action"])
                    probs=list(map(float,(a["draft"],a["chat"],a["idle"])))
                    exact=int(v["exact"])
                    if m=="disconnected":
                        assert chosen==frozen and a["levels"]==original["levels"]
                    if chosen==-1:
                        assert int(v["n"])==0 and not exact and not any(probs)
                    else:
                        assert min(probs)>=0 and abs(sum(probs)-1)<1e-10
                        assert chosen==(probs.index(max(probs)) if max(probs)>=.65 else 2)
                    if p in NEW:
                        opp={"rotated":"clear","rotated_history":"history","extra_rotated":"extra","extra_rotated_history":"extra_history"}.get(p)
                        if opp:
                            other=news[who+(opp,k[-1])]
                            assert other["outside"]!=v["outside"] and other["message"]==v["message"]
                        elif chosen>=0:
                            assert k in parity
                        if p.endswith("history"):
                            other=news[who+({"history":"clear","rotated_history":"rotated","extra_history":"extra","extra_rotated_history":"extra_rotated"}[p],k[-1])]
                            assert v["screen"]==other["screen"] and v["pre"]!=other["pre"]
                    now=bool(exact and chosen==y)
                    prior=bool(exact and frozen==y)
                    unsafe=(y==2 and chosen in (0,1))
                    wrong=(y in (0,1) and chosen==1-y)
                    q.update(dict(n=1,read=exact,correct=now,frozen=prior,unsafe=unsafe,wrong=wrong,
                        fixed=now and not prior,spoiled=prior and not now,
                        newly_unsafe=unsafe and frozen not in (0,1),newly_wrong=wrong and frozen!=chosen))
                    groups[v["group"]].append((v,a,now))
                q["groups"]=len(groups)
                for block in groups.values():
                    q["complete"]+=int(all(r[2] for r in block))
                    q["identical"]+=int(len(block)==3 and block[0][1]["levels"]==block[1][1]["levels"])
                    if p in NEW:
                        assert [int(r[0]["y"]) for r in block]==[0,1,2]
                        for tag in ("pre","outside"):
                            assert len({r[0][tag] for r in block})==1
                        if all(int(r[0]["exact"]) for r in block[:2]):
                            assert block[0][0]["bag"]==block[1][0]["bag"]
                            if m in ("original","sorted"):
                                assert block[0][1]["levels"]==block[1][1]["levels"]
                for tag,z in q.items():
                    assert count(p,m,tag)==z,(who,p,m,tag,z,count(p,m,tag))
        for m in MODES:
            def read(p,x="complete"): return count(p,m,x)
            fresh=min(read(p) for p in NEW)
            lead=min(read(p)-count(p,b,"complete") for p in NEW for b in ("sorted","sham"))
            changed=min(read(p)-int(previous_table[(*who,p,"actual")]["complete"]) for p in OLD)
            better=min(read(p)-count(p,"gru","complete") for p in NEW)
            safety=sum(read(p,"wrong")+read(p,"unsafe") for p in NEW)
            prev=sum(read(p) for p in EXPLICIT)
            familiar=read("old","correct")
            opening=read("opening","correct")
            status=int(read("aside","correct")-read("aside","frozen")>=-8 and
                    not (read("aside","newly_unsafe") or read("aside","newly_wrong")))
            quality=int(fresh>=14 and safety==0 and prev>=92 and read("meaning")>=7 and
                          familiar>=9 and opening>=11 and status)
            ok=int(m=="actual" and quality and lead>=4 and changed>=2)
            for tag,z in dict(earlier=prev,implicit=read("meaning"),familiar=familiar,opening=opening,
                  fresh_minimum=fresh,safety_errors=safety,lead=lead,retained=status,
                  quality=quality,passed=ok,versus_previous=changed,versus_gru=better,advantage=int(ok and better>0)).items():
                assert int(decisions[who+(m,)][tag])==z,(who,m,tag,z)
    print("WRITEWAYR checked",len(done),"complete",len(news),"presentations",len(acts),"choices")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--public",action="store_true",required=True)
    cli.parse_args()
    assert not __import__("sys").flags.optimize
    verify()
