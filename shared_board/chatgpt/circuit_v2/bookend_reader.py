"""Replay the writer's own page from the original BOOKEND action logs. Offline simulator only."""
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
import bookend_run as m
from bookend_run import task,read,signature,digest
from inkwell_reader import FAMILIES


def panel(h,a,i,rec,cohort,prior):
    p=m.folder(h,a,i)
    cfg=read(p/"settings.json")
    assert all(cfg[key]==val for key,val in m.settings(h,a,i).items())
    proof=[]
    cases=[]
    for v in task.PANEL:
        b=m.source.ending.original(h,a,i,"open")/(v+".json")
        assert digest(b.with_suffix(".private"))==read(b)["proof"]
        books=read(b.with_suffix(".private"))
        tasks=m.c.cases(v)
        pages=[m.born.task.texts(v,seq,tasks)["own"] for seq in books]
        for d in task.ROWS:
            for j in cohort:
                path=p/(m.token(v,d,j)+".json")
                row=task.page(v,j,d)
                z=m.replay_existing(path,cfg)
                raw=read(path.with_suffix(".private"))
                assert z["route"]==signature(row)
                assert m.evidence(v,d,j,books,raw)==(z["controls"],z["result"])
                proof.append(z)
                doc=pages[d][j]
                assert len(doc)==z["letters"]
                who=m.c.named(v,tasks[j],books[d][j])
                peer=m.c.named(v,tasks[j],books[1-d][j])
                entry=dict(j=j,panel=v,draw=d,name=who,twin=peer,question=row["read"],
                    words=len(books[d][j]["story"]["text"].split()),body=doc,
                    stats=z["result"],events={},proof=digest(path))
                if prior:
                    rec.row=prior["rows"][len(cases)]
                rec.begin()
                with np.load(path.with_suffix(".npz"),allow_pickle=False) as tape:
                    for k in task.MODES:
                        said=raw[k]["text"]
                        s=raw[k]["receipt"]
                        sheet="" if k=="blank" else pages[1-d][j] if k=="other" else doc
                        m.replay_scene(rec.bank,row,"read",None,sheet,tape[k],s,said)
                        clip=rec.put(k,None,sheet,row,"read",tape[k],s,said)
                        assert len(clip["frames"])==s["ticks"]+1
                        entry["events"][k]=dict(movie=clip,opening=sheet[:240],
                            answer=said,grade=z["controls"][k]["grade"],
                            status={key:s[key] for key in ("ticks","appeared","submitted","presses",
                                    "applied","wrong","dropped","opened","buttons","menu","page_calls")})
                cases.append(entry)
    name="pilot" if cohort==task.PILOT else "result"
    receipt=p/(name+".json")
    assert read(receipt)==m.finish(cfg,proof)
    return dict(actor=a,name=FAMILIES[a]+" · Seed "+str(i),seed=i,rows=cases,
                totals=read(receipt)["totals"],proof=digest(receipt))


def collect(h,seeds,actors,full,prior=None):
    images,font=atlas(h)
    rec=Recorder(images) if prior is None else Verify(images,prior["images"])
    rows=[]
    for i in seeds:
        for a in actors:
            child=panel(h,a,i,rec,task.COHORT if full else task.PILOT,
                        prior["panels"][len(rows)] if prior else None)
            rows.append(child)
            print(a,i,len(child["rows"]),flush=True)
    films=[e["movie"] for r in rows for row in r["rows"] for e in row["events"].values()]
    stamps=[r["proof"] for r in rows]
    out=dict(protocol=task.lock(),seeds=list(seeds),actors=list(actors),full=full,panels=rows,font=font,
        images=prior["images"] if prior else rec.film.images,blue=BLUE,red=RED,
        clips=len(films),frames=sum(len(q["frames"]) for q in films),receipt=signature(stamps))
    print(out["clips"],out["frames"],len(out["images"]),out["receipt"],flush=True)
    if prior:
        assert len(rec.seen)==len(out["images"]) and (out["frames"],out["clips"])==(rec.frames,rec.clips)
        assert json.loads(json.dumps(out,allow_nan=False))==prior
    return out


def render(root,name,seeds,actors,full,verify):
    assert re.fullmatch("[a-z0-9_]{4,56}",name)
    dest=(root/"private_readings").resolve()
    assert dest.is_relative_to(root.resolve()) and not dest.is_relative_to(Path(__file__).resolve().parents[3])
    dest.mkdir(exist_ok=True)
    page=dest/(name+".html")
    assert not page.is_symlink() and sorted(set(seeds))==seeds and len(actors)==len(set(actors))
    head,tail=Path(__file__).with_suffix(".html").read_text(encoding="utf8").split("__DATA__")
    if verify:
        text=page.read_text(encoding="utf8")
        assert text.startswith(head) and text.endswith(tail)
        data=json.loads(zlib.decompress(base64.b64decode(text[len(head):-len(tail)],validate=True)))
        collect(root,seeds,actors,full,data)
    else:
        data=collect(root,seeds,actors,full)
        packet=base64.b64encode(zlib.compress(json.dumps(data,separators=(",",":"),
                     ensure_ascii=True,allow_nan=False).encode(),6)).decode()
        with page.open("xb") as f:
            f.write((head+packet+tail).encode("utf8"))
    print("verified" if verify else "created",name,digest(page),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--seeds",type=int,nargs="+",choices=(1,2,3),default=[1])
    cli.add_argument("--actors",nargs="+",choices=tuple(FAMILIES),default=["onceballadlarge"])
    cli.add_argument("--full",action="store_true")
    cli.add_argument("--verify",action="store_true")
    render(**vars(cli.parse_args()))
