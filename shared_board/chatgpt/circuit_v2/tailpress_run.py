"""Live image to simulated mouse through the same frozen writer and hand.
The direct story file is read after the last event of that visit, for comparison.
"""
from pathlib import Path
import sys
import argparse
import json
import torch
from hashlib import sha256

sys.path.insert(0,str(Path(__file__).resolve().parent))
from typecase_cell import last_voltage
from ligaturer_cell import Selective
from tailpiece_run import where,spec,HELD,choose
from quarto_run import (ALL,subjects,restore,folder,setup,signature,digest,save,
    opening,physical,assemble,quality,FAMILIES,COURSES,index,atomic)
from quarto_replay import replay,identity,openings,atlas,load,load_log

ORDER=(3,1,2,0)


class Writer(Selective):
    def sense(self,symbols,previous):
        # Same state as forward(). The menu does not need vocabulary logits.
        v,body=last_voltage(self.body,symbols,previous[:-1])
        link=previous[-1]
        for symbol in symbols.unbind(1):
            _,link=self.tick(symbol,link)
        return v,body+(link,)


def place(root,f,i,c):
    return root/("v2tailpress"+c+f+str(i))


def settings(old,parent):
    assert parent["old"]==signature(old) and parent["fresh"]==HELD
    a={k:digest(Path(__file__).with_name(k+".py")) for k in
         ("tailpress_run","tailpiece_run","ligaturer_cell","ligature_cell","typecase_cell",
          "quarto_run","quarto_replay","ribbon_screen","doorway_cell")}
    return dict(**old,transfer=a,authorized=signature(parent),revision="select")


def prior(q,k,data):
    assert q["mode"]=="select" and q["number"]==k and q["private"]==sha256(data).hexdigest()
    text=json.loads(data)
    assert len(text)==q["turns"]
    out={}
    for label,row in text.items():
        value=row["content"]
        metric=row["metrics"]
        assert label in ALL and sha256(value.encode()).hexdigest()==metric["text"]
        assert metric["draws"]==q["lengths"][label]
        out[label]=(value,metric)
    return out


def transport(dest,cfg,actor,bank,reference,d):
    j=d["i"]
    label="case"+str(j)
    summary=dest/(label+".json")
    direct=summary.with_suffix(".private")
    q=reference/("select"+str(j)+".json")
    if not summary.exists():
        if not q.exists():
            raise FileNotFoundError("Finish direct condition before transport")
        sent=physical(dest,cfg,actor,bank,d)
        meta=load_log(q)
        assert meta["settings"]==cfg["authorized"]
        free=prior(meta,j,q.with_suffix(".private").read_bytes())
        # Only the examiner sees a direct reply. The physical run has ended.
        content=json.dumps({k:v[0] for k,v in free.items()},sort_keys=True,ensure_ascii=True).encode()
        if direct.exists():
            assert direct.read_bytes()==content
        else:
            atomic(direct,lambda s:s.write_bytes(content))
        rows=assemble(d,sent,free)
        story=quality(d,sent["draft"][1],sent["draft"][0]["submitted"])
        control=quality(d,free["draft"][0],free["draft"][1]["submitted"])
        save(summary,dict(setup=signature(cfg),i=j,control=digest(direct),physical=story,
                          direct=control,rows=rows,source=digest(q)))
    doc=load_log(summary)
    assert doc["setup"]==signature(cfg) and doc["control"]==digest(direct) and doc["source"]==digest(q)
    for r in doc["rows"]:
        if r["attempted"]:
            file=dest/index(d,r["stage"])
            assert r["receipt"]==digest(file.with_suffix(".json"))
            assert r["text"]==digest(file.with_suffix(".private"))
    print(cfg["family"],cfg["seed"],cfg["course"],j,
          [x["complete"] for x in doc["rows"]],doc["physical"],flush=True)


def review(root,dest,cfg,d):
    bank,ink=atlas(root)
    sensor,info=load(root/"v2keywaylens","lines")
    w=sensor["light"]
    proof=dict(**identity(dest),eye=info["weights"],font=ink)
    f=dest/"replay.json"
    if not f.exists():
        save(f,dict(proof=proof,rows=openings(dest,bank,w)))
    assert load_log(f)["proof"]==proof
    p=dest/("replay"+str(d["i"])+".json")
    if not p.exists():
        save(p,dict(proof=proof,**replay(dest,d,bank,w,signature(cfg))))
    v=load_log(p)
    assert v["proof"]==proof and v["stamp"]==digest(dest/("case"+str(d["i"])+".json"))
    print("replay",d["i"],sum(r.get("ticks",0) for r in v["checks"]),flush=True)


@torch.inference_mode()
def run(root,f,i,c,part):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    (reader,port),actor,bank,proof=restore(root,f,i,c,"live")
    oldpath=folder(root,f,i,c,"live")
    old=setup(root,f,i,c,"live",proof)
    assert old==load_log(oldpath/"settings.json")
    parent=where(root,f,i,c)
    source=load_log(parent/"settings.json")
    assert source==spec(old,oldpath,load_log(root/"v2tailpieceaudit/result.json"))
    cfg=settings(old,source)
    dest=place(root,f,i,c)
    dest.mkdir(exist_ok=True)
    save(dest/"settings.json",cfg)
    assert reader.net is actor.net and port is actor.port
    actor.net=Writer(reader.net,reader.codec).eval().requires_grad_(False)
    choose(actor.net,"select")
    opening(dest,cfg,actor,bank)
    fresh=load_log(dest/"openings.json")
    before=load_log(oldpath/"openings.json")
    assert fresh["rows"]==before["rows"] and fresh["file"]==before["file"]
    for j in ORDER:
        if part=="all" or str(j)==part:
            d=list(subjects())[j]
            transport(dest,cfg,actor,bank,parent,d)
            review(root,dest,cfg,d)
    files=["replay"+str(j)+".json" for j in range(4)]
    if all((dest/k).exists() for k in files):
        save(dest/"result.json",dict(settings=signature(cfg),replays=[digest(dest/k) for k in files]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("course",choices=COURSES)
    p.add_argument("part",choices=("all","0","1","2","3"))
    a=p.parse_args()
    run(a.root,a.family,a.seed,a.course,a.part)
