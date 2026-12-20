"""TAILPIECE. Only counts and fingerprints leave the private data root."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from tailpiece_cases import TREAT,ARMS,COURSE,FORK,ASK,stories,COUNT,CAP
from tailpiece_audit import SIZES,freeze
from tailpiece_run import spec,folder,where,signature,digest,HELD,HISTORY,compare
from tailpiece_match import config,stats,key,SOURCES,words
from quarto_run import index
from quarto_cases import correct,subjects,quality
from spindle_cases import single
from refrain_cases import simple

DATA=report.DATA
PARTS=tuple("fresh_"+m for m in TREAT)+tuple(m+str(j) for m in TREAT for j in range(4))
FRAGMENTS={1:"suve",3:"tove"}


def get(p):
    return report.read(p.relative_to(DATA))


def audit(t):
    path=DATA/"v2tailpieceaudit"
    verified,pool=freeze(DATA)
    assert get(path/"result.json")==verified and verified["examples"]==HELD
    for i in (1,2,3):
        for k in SIZES:
            f=path/(k+str(i)+".json")
            a=get(f)
            t["audit"].append(dict(seed=i,course=k,held=HELD,parts=a["parts"],hits=sum(a["hits"]),
                messages=a["phrases"],seconds=a["seconds"],**{k:v for k,v in
                        a["settings"].items() if k not in ("seed","course")},file=digest(f)))
    return verified,list(stories(pool))


def motivation(t,m,desk,d):
    j=d["i"]
    p=desk/("case"+str(j)+".json")
    old=get(p)
    first=old["rows"][0]
    orig=desk/(index(d,"draft")+".private")
    direct=p.with_suffix(".private")
    assert first["stage"]=="draft" and digest(orig)==first["text"] and digest(direct)==old["control"]
    for label,text,r,stop in (("physical",orig.read_bytes().decode("ascii"),first["text"],first["submitted"]),
       ("direct",json.loads(direct.read_bytes())["draft"],first["control"]["text"],first["control"]["submitted"])):
        assert sha256(text.encode()).hexdigest()==r and quality(d,text,stop)==old[label]
        seq=words(text)
        t["previous"].append(dict(**m,i=j,way=label,document=r,source=digest(p),**old[label],
              truncated=seq.count(FRAGMENTS[j]) if j in FRAGMENTS else "",ended=stop))


def compact(u,v):
    name,thing,line=(u[q] for q in ASK)
    for row in u.values():
        assert row["stop"] in (0,1) and 1<=row["pieces"]<=CAP
        assert row["stop"] or row["pieces"]==CAP
    def exact(r,w):
        return single(dict(text=r["text"],reason="end" if r["stop"] else "cap"),w)
    seq=words(line["text"])
    lead=v["target"].lower()
    foe=v["alternative"].lower()
    return dict(name=exact(name,lead),other=exact(name,foe),object=exact(thing,v["thing"]),
        line=int(bool(line["stop"] and len(seq)>=3 and lead in seq and foe not in seq)),
        mentioned=int(lead in seq),competing=int(foe in seq),
        wrong_word=int(foe in words(name["text"])),target_word=int(lead in words(name["text"])),
        name_stop=name["stop"],object_stop=thing["stop"],line_stop=line["stop"],
        name_len=name["pieces"],object_len=thing["pieces"],line_len=line["pieces"],
        blanks=sum(not r["text"].strip() for r in u.values()))


def grouped(rows):
    pairs=defaultdict(list)
    for r in rows:
        pairs[r["pair"]].append(r)
    assert len(rows)==COUNT*6 and len(pairs)==COUNT
    correct=completed=0
    for group in pairs.values():
        assert {(x["side"],x["fork"]) for x in group}=={(s,k) for s in (0,1) for k in FORK}
        hit=all(r["name"] and r["object"] for r in group)
        correct+=int(hit)
        completed+=int(hit and all(r["line"] for r in group))
    return dict(pairs=correct,strict=completed,all_cases=len(rows),
        short=sum(r["name"] for r in rows if r["side"]==1 and r["fork"]=="change"),
        long=sum(r["name"] for r in rows if r["side"]==0 and r["fork"]=="change"),
        renames=sum(r["other"] for r in rows if r["fork"]!="change"),
        rename_line=sum(r["competing"] for r in rows if r["fork"]!="change"),
        **{k:sum(r[k] for r in rows) for k in ("name","other","object","line","blanks")})


def short_scores(t,m,samples,deck,ref):
    assert set(samples)=={k+"_"+q for k in FORK for q in ASK}
    assert all(len(a)==len(deck)==COUNT*2 for a in samples.values())
    table=[]
    for j,case in enumerate(deck):
        for v in case["versions"]:
            k=v["label"]
            block={q:samples[k+"_"+q][j] for q in ASK}
            for q,a in block.items():
                assert a["first"]==ref[k+"_"+q][j]["first"]
            r=dict(**m,pair=case["pair"],side=case["side"],fork=k,**compact(block,v))
            t["fresh"].append(r)
            table.append(r)
    for k in FORK:
        for side in (0,1):
            a=[r for r in table if r["fork"]==k and r["side"]==side]
            assert len(a)==COUNT
            t["short"].append(dict(**m,fork=k,side=side,n=len(a),**{
               x:sum(r[x] for r in a) for x in table[0] if x not in m and x not in ("pair","side","fork")}))
    score=grouped(table)
    t["pairs"].append(dict(**m,**score))
    return score


def early_decision(t,m,s):
    if set(s)!=set(TREAT):
        return
    selected=s["select"]
    prior=s["muted"]
    gain=min(selected["pairs"]-s[k]["pairs"] for k in ("muted","lag","turned"))
    protected=int(selected["object"]>=prior["object"] and selected["renames"]<=prior["renames"]
                  and selected["rename_line"]<=prior["rename_line"] and selected["short"]>=prior["short"])
    ok=int(selected["pairs"]>=9 and selected["strict"]>=6 and gain>=2 and protected)
    end=selected["short"]-s["never"]["short"]
    t["transfer"].append(dict(**m,**selected,gain=gain,no_regression=protected,ending_gain=end,
             specific=int(end>=2 and ok),passed=ok))


def story(t,m,d,record,raw,baseline,screen):
    j=d["i"]
    part=m["mode"]
    if part=="muted":
        assert compare(raw,screen/("case"+str(j)+".json"))==record["repeated"]
    for label in ("wait","gave","draft"):
        assert raw[label]["first"]==baseline[label]["first"]
    assert set(raw)==set(record["lengths"]) and len(raw)==record["turns"]
    ans={}
    for k in HISTORY:
        if k in raw:
            w=raw[k]
            text=w["content"]
            z=w["metrics"]
            assert z["ink"]==len(text) and z["text"]==sha256(text.encode()).hexdigest()
            assert z["draws"]==record["lengths"][k] and z["clean"]==z["submitted"]
            good=correct(d,k,text,z["submitted"])
            switched=int(k=="idea_prop" and simple(text)==d["other"])
            ans[k]=dict(attempted=1,ok=good,switched=switched,**z)
        else:
            ans[k]=dict(attempted=0,ok=0,switched=0,submitted=0)
        t["answers"].append(dict(**m,i=j,stage=k,**ans[k]))
    gen=raw["draft"]["content"]
    draft=quality(d,gen,ans["draft"]["submitted"])
    q=dict(**m,i=j,**draft,truncated=words(gen).count(FRAGMENTS[j]) if j in FRAGMENTS else "",
        stop=ans["draft"]["submitted"],switched=ans["idea_prop"]["switched"],
        complete=sum(x["ok"] for x in ans.values()),repeated=record["repeated"])
    t["stories"].append(q)
    return q,ans


def grade(baseline,variant):
    gain=lost=replies=renamed=stops=prior=content=ready=0
    easy=True
    for j,((before,prev),(after,rows)) in enumerate(zip(baseline,variant,strict=True)):
        gain+=int(not before["early"] and after["early"])
        lost+=int(before["early"] and not after["early"])
        if j in (0,2):
            easy=bool(easy and after["early"])
        for k in prev:
            if k!="draft":
                replies+=int(prev[k]["ok"] and not rows[k]["ok"])
            renamed+=int(not prev[k]["switched"] and rows[k]["switched"])
            stops+=int(prev[k]["submitted"] and not rows[k]["submitted"])
        prior+=sum(int(before[x] and not after[x]) for x in
                ("late","job","item","adequate","union_pass","studied_pass"))
        prior+=int(not before["foil"] and after["foil"])
        content+=int(after["adequate"] and after["union_pass"])
        ready+=int(after["union_pass"] and all(r["ok"] for r in rows.values()))
    retained=int(bool(easy and not (lost+replies+renamed+stops+prior)))
    gate=int(bool(gain and retained))
    return dict(added=gain,lost=lost,both_easy=int(easy),answers_lost=replies,
        new_confusions=renamed,stops_lost=stops,quality_lost=prior,adequate_new=content,
        complete=ready,narrow=gate,qualified=int(bool(gate and ready>=3)))


def overlap(t,i,entries,proofs):
    dest=DATA/("v2tailpiecematch"+str(i))
    spans={}
    for k in SOURCES:
        f=dest/(k+".json")
        if not f.is_file():
            continue
        v=get(f)
        assert len(proofs)==6 and len(entries)==144
        assert v["setup"]==config(DATA,i,proofs,k) and set(v["rows"])==set(entries)
        t["matches"].append(dict(seed=i,source=k,turns=v["turns"],total=v["total"],seconds=v["seconds"],
             file=digest(f),settings=signature(v["setup"])))
        spans[k]=v["rows"]
    if len(spans)<3:
        return
    for code,(s,_) in entries.items():
        s.update(stats(s["words"],{k:d[code] for k,d in spans.items()},s["course"]))
    for c in COURSE:
        for f in ARMS:
            base=[entries[key(f,c,j,"muted")] for j in range(4)]
            for mode in TREAT:
                x=[entries[key(f,c,j,mode)] for j in range(4)]
                t["writing"].append(dict(seed=i,course=c,family=f,mode=mode,**grade(base,x)))


def examine(t,i,c,f,entries,proofs,pool,verified):
    m=dict(seed=i,course=c,family=f)
    desk=folder(DATA,f,i,c,"live")
    origin=get(desk/"settings.json")
    for d in subjects():
        motivation(t,m,desk,d)
    p=where(DATA,f,i,c)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==spec(origin,desk,verified)
    stamp=signature(cfg)
    final=(p/"result.json").exists()
    if final:
        proof=get(p/"result.json")
        assert proof["settings"]==stamp and set(proof["replies"])==set(PARTS)
        proofs[c+"_"+f]=digest(p/"result.json")
    t["settings"].append(dict(**m,done=int(final),settings=stamp,**cfg["hashes"],
        **{k:v for k,v in cfg.items() if k not in ("modes","hashes","references","seed")},wiring=cfg["seed"]))
    samples={}
    results={}
    for tag in PARTS:
        path=p/(tag+".json")
        if not path.is_file():
            assert not final
            continue
        r=get(path)
        mode=r["mode"]
        assert r["settings"]==stamp and mode in TREAT
        part=path.with_suffix(".private")
        assert digest(part)==r["private"]
        if final:
            assert digest(path)==proof["replies"][tag]
        raw=json.loads(part.read_bytes())
        a=dict(**m,mode=mode)
        t["measurements"].append(dict(**a,tag=tag,file=digest(path),raw=r["private"],seconds=r["seconds"]))
        if tag.startswith("fresh_"):
            assert tag=="fresh_"+mode and r["cases"]==24 and r["questions"]==9
            samples[mode]=raw
            results[mode]=short_scores(t,a,raw,pool,samples["muted"])
        else:
            j=r["number"]
            assert tag==mode+str(j)
            d=list(subjects())[j]
            ref=json.loads((p/("muted"+str(j)+".private")).read_bytes())
            entries[key(f,c,j,mode)]=story(t,a,d,r,raw,ref,desk)
    early_decision(t,m,results)


def emit():
    t=defaultdict(list)
    verified,pool=audit(t)
    for i in (1,2,3):
        entries={}
        proofs={}
        for c in COURSE:
            for f in ARMS:
                examine(t,i,c,f,entries,proofs,pool,verified)
        overlap(t,i,entries,proofs)
    print("TAILPIECE",len(t["measurements"]),len(t["transfer"]),len(t["writing"]))
    for k,rows in t.items():
        for j in range(0,len(rows),2000):
            idx=("_%02d"%(j//2000+1)) if k in ("fresh","answers") else ""
            assert idx or j==0
            report.output("tailpiece_"+k+idx+".csv",rows[j:j+2000])


if __name__=="__main__":
    emit()
