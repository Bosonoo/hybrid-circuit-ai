"""Fresh-deck replay. Read actual replies from every test group for the selected seed."""
from pathlib import Path
import sys
import json
from hashlib import sha256
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tableaur_train import panels
from tableau_reader import (atlas, Archive, VARIANTS, scene, mark, stamp, trial, path, prompt,
                            OBJECTS, BLANK, MODELS as TITLES)

MODELS={k:TITLES[k] for k in ("free","rotated","grufree","grupair","paired")}


def compile_data(root,i,models,selected):
    bank,glyph=atlas(root)
    archive=Archive()
    pages=[]
    for d in panels("new"):
        if d["group"] not in selected:
            continue
        name=d["condition"]+str(d["group"])
        movie={v:scene(archive,bank,d,v) for v in VARIANTS}
        for arm in models:
            folder=path(root,arm,i).with_name("new")
            fit=folder.parent
            proof=json.loads((fit/"fit.json").read_bytes())
            assert proof["alphabet"]==glyph and proof["seed"]==i
            doc=json.loads((folder/(name+".json")).read_bytes())
            assert doc["scene"]==stamp(d) and doc["fit"]==proof["sha256"]
            f=folder/(name+".npz")
            assert mark(f.read_bytes())==doc["trace"]
            with np.load(f,allow_pickle=False) as tape:
                for idx,v in enumerate(VARIANTS):
                    stage=movie[v]
                    info=doc["takes"][idx]
                    assert stage["record"]==info["record"] and info["variant"]==v
                    assert mark(tape[v].tobytes())==info["action"] and not tape[v].any()
                    assert len(stage["film"])+BLANK==len(tape[v])
                    stage["trials"][arm]=[trial(archive,bank,d,v,k,doc,tape[v+str(k)]) for k in range(5)]
        asks=[prompt(d,k) for k in range(5)]
        pages.append(dict(scene=d["group"]+1,condition=d["condition"],movie=movie,asks=asks,
                       names=d["people"],objects=[OBJECTS[j] for j in d["shapes"]],
                       delay=d["delay"],drop=d["drop"]))
        print(name,len(archive.frames),flush=True)
    return dict(pages=pages,blank=BLANK,sprites=archive.frames,seed=i,
                versions={key:MODELS[key] for key in models})


def build(root,seed,arms,which,out):
    assert out.isidentifier() and out.isascii() and len(out)<=45
    assert len(set(arms))==len(arms) and all(k in MODELS for k in arms)
    assert len(arms)>0 and 0<=(min(which))<=max(which)<12
    package=compile_data(root,seed,arms,which)
    template=Path(__file__).with_name("tableau_reader.html").read_text(encoding="utf-8")
    assert template.count("/*PAYLOAD*/{}")==1
    template=template.replace("CIRCUIT  /  VISUAL MEMORY","FRESH TEST  /  VISUAL MEMORY")
    data=json.dumps(package,separators=(",",":"),ensure_ascii=True).replace("<",r"\u003c")
    page=template.replace("/*PAYLOAD*/{}",data).encode("utf-8")
    store=root/"private_readings"
    store.mkdir(exist_ok=True)
    dst=store/(out+".html")
    if dst.exists():
        assert dst.read_bytes()==page
    else:
        with dst.open("xb") as stream:
            stream.write(page)
    print(out,seed,len(arms),len(package["pages"]),len(page),sha256(page).hexdigest())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("models",nargs="+",choices=MODELS)
    cli.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    cli.add_argument("--groups",nargs="+",type=int,default=list(range(12)))
    a=cli.parse_args()
    build(a.root,a.seed,a.models,a.groups,a.name)
