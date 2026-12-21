"""Replay the writer's own page from the original INKWELL action logs. Offline simulator only."""
import argparse
import base64
import json
from pathlib import Path
import re
import sys
import zlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from coda_reader import Recorder,Verify,atlas,BLUE,RED
from inkwell_scores import study,task,extract,key,count,outcome,read,digest,signature
from notepad_reader import phase

# Examples are selected after scoring. Never use the film selection as a denominator.
LOSS=("write_hurt","read_hurt")
GAIN=("write_fixed","read_fixed")
FAMILIES={"barebriefbase":"5M circuit","bareequalres":"5M GRU","onceballadlarge":"52M circuit"}


def selection(data):
    picks=[]
    for k in GAIN+LOSS:
        for j,s in enumerate(data):
            if s[k] and j not in picks:
                picks.append(j)
    for trial in ("write_file","success"):
        if not any(data[j][trial] for j in picks):
            for j,s in enumerate(data):
                if s[trial]:
                    picks.append(j)
                    break
    if not picks:
        picks=[0]
    return sorted(set(picks))


def examples(h,a,i):
    p=study.folder(h,a,i)
    reg=read(p/"settings.json")
    assert all(reg[k]==v for k,v in study.spec(h,a,i).items())
    heads=[]
    cases=[]
    pairs=[]
    scores=[]
    for j in task.VISITS:
        heads.append(digest(p/("pair"+str(j)+".json")))
        z,t=extract(h,a,i,j,reg,read)
        actions,measures,twins=count(t,a,i,j)
        pairs.extend(twins)
        scores.extend(measures)
        for d in task.SAMPLES:
            out={}
            x=task.row(j,d)
            primary={k["phase"]:k for k in actions if k["draw"]==d and k["arm"]=="own"}
            index={(k["phase"],k["arm"]):k for k in actions if k["draw"]==d}
            for k in ("intro","check","quiet","write","read"):
                assert phase(k)==k
                if k not in primary:
                    continue
                for route in (task.BRANCH if k in ("write","read") else ("own",)):
                    n=key(d,k,route)
                    c=t[n]
                    m=c["receipt"]
                    path=index[k,route]
                    previous=None if k=="intro" else "check" if k=="read" else "intro"
                    title=k+"_"+route if k in ("write","read") else k
                    out[title]=dict(id=n,part=k,previous=previous,document=c["doc"],reply=c["text"],
                        stimulus=x[k],submitted=m["submitted"],ticks=m["ticks"],seen=path["view"]*path["light"],
                        clicked=m["presses"],first=m["first"],opened=m["opened"],shared="shared" in c,
                        held=m["down"],passed=path["success"],rival=path["rival"],requested=path["request"],
                        receipt=m["moved"],ack=int(k!="read" or primary["check"]["success"]))
            assert len(out)==len([v for v in actions if v["draw"]==d])
            cases.append(dict(j=j,draw=d,job=x["job"],item=x["item"],events=out,
                stats=measures[d],twin=t[key(1-d,"intro")]["text"]))
    for k in ("result","restart"):
        assert read(p/(k+".json"))==dict(config=digest(p/"settings.json"),checks=heads,
                                          restored=int(k=="restart"))
    return dict(actor=a,name=FAMILIES[a]+" · "+str(i),seed=i,rows=cases,picks=selection(scores),
        totals=outcome(scores,pairs),proof=digest(p/"restart.json"))


def movies(h,rec,r,prior):
    p=study.folder(h,r["actor"],r["seed"])
    for n in r["picks"]:
        row=r["rows"][n]
        j,d=row["j"],row["draw"]
        subject=task.row(j,d)
        path=p/("pair"+str(j)+".json")
        traces=read(path.with_suffix(".private"))
        if prior:
            rec.row=prior["rows"][n]
        rec.begin()
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as tape:
            for k,v in row["events"].items():
                raw=traces[v["id"]]
                prev=v["previous"]
                assert tuple(raw["cursor"] or ())==tuple(rec.ends[prev] or ())
                clip=rec.put(k,prev,v["document"],subject,v["part"],tape[v["id"]],
                       raw["receipt"],v["reply"])
                assert len(clip["frames"])==v["ticks"]+1
                v["movie"]=clip


def collect(h,seeds,prior=None):
    images,font=atlas(h)
    rec=Recorder(images) if prior is None else Verify(images,prior["images"])
    rows=[]
    for i in seeds:
        for a in task.ACTORS:
            panel=examples(h,a,i)
            movies(h,rec,panel,None if prior is None else prior["panels"][len(rows)])
            rows.append(panel)
            print(a,i,len(panel["rows"]),len(panel["picks"]),flush=True)
    films=[e["movie"] for r in rows for n in r["picks"] for e in r["rows"][n]["events"].values()]
    stamps=[r["proof"] for r in rows]
    out=dict(protocol=task.lock(),seeds=list(seeds),panels=rows,font=font,
        images=prior["images"] if prior else rec.film.images,blue=BLUE,red=RED,
        clips=len(films),frames=sum(len(q["frames"]) for q in films),receipt=signature(stamps))
    print(out["clips"],out["frames"],len(out["images"]),out["receipt"],flush=True)
    if prior:
        assert len(rec.seen)==len(out["images"]) and (out["frames"],out["clips"])==(rec.frames,rec.clips)
        assert json.loads(json.dumps(out,allow_nan=False))==prior
    return out


def render(root,name,seeds,verify):
    assert re.fullmatch("[a-z0-9_]{4,56}",name)
    dest=(root/"private_readings").resolve()
    assert dest.is_relative_to(root.resolve()) and not dest.is_relative_to(Path(__file__).resolve().parents[3])
    dest.mkdir(exist_ok=True)
    page=dest/(name+".html")
    assert not page.is_symlink() and sorted(set(seeds))==seeds and seeds[0]==1
    head,tail=Path(__file__).with_suffix(".html").read_text(encoding="utf8").split("__DATA__")
    if verify:
        text=page.read_text(encoding="utf8")
        assert text.startswith(head) and text.endswith(tail)
        data=json.loads(zlib.decompress(base64.b64decode(text[len(head):-len(tail)],validate=True)))
        collect(root,seeds,data)
    else:
        data=collect(root,seeds)
        packet=base64.b64encode(zlib.compress(json.dumps(data,separators=(",",":"),
                     ensure_ascii=True,allow_nan=False).encode(),6)).decode()
        with page.open("xb") as f:
            f.write((head+packet+tail).encode("utf8"))
    print("verified" if verify else "created",name,digest(page),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--seeds",type=int,nargs="+",choices=(1,2,3),default=[1,2])
    cli.add_argument("--verify",action="store_true")
    render(**vars(cli.parse_args()))
