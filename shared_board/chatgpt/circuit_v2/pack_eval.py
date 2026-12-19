"""Export synthetic inference weights and measured-code dependencies only.

No transport capability. No imported private histories, optimiser, credentials
or whole-directory copy. Public CFB member checks run both before and after.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import successors

import torch
import numpy as np
import assembly
import checkpoint as ck
import release
from fit_mature import parent_check
from folio_origin import calibrated,restored,practice
from trainer import now
import atlas_test
import dock_choice  # dynamically reached at the chooser in open_story.prefix
import penpal as pp
import wire_probe as wire
import salute
import lantern
import beacon
import lucid
from visit_full import fp


def allowed_text(b):
    s=b.decode("utf8")
    tests=(r"(?<![a-zA-Z0-9_])[a-zA-Z]:[\\/](?![\"'])",r"(?i)(?:/h[o]me/|[/\\]Users[/\\])[^/\\]+",
           r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",r"(?:ghp_|hf_|AKIA)[A-Za-z0-9]{15,}",
           r"\b(?:\d{1,3}\.){3}\d{1,3}\b",r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
    for test in tests:
        if re.search(test,s):
            return False
    return True


def checked(meta):
    if set(meta)!={"model","release","config","stamp","step"}:
        raise ValueError("An inference-only deployment is required")
    assert all(isinstance(value,torch.Tensor) and value.layout==torch.strided
               for value in meta["model"].values())
    assert meta["release"]==release.MANIFEST
    assert allowed_text(json.dumps([meta["config"],list(meta["model"])]).encode())


def compact(seed,model):
    it=f"v2{model}{seed}/deploy.pt"
    net,d=assembly.load(it,"cpu")
    checked(d)
    assert d["config"]["seed"]==seed and d["config"]["stage"]=="rehearse_"+model
    assert ck.differences(net.state_dict(),d["model"])==0.
    records=set()
    def load(pt,kind):
        label=ck.locate(pt).parent.name
        assert re.fullmatch(r"v2[a-z0-9]+",label) and re.fullmatch(r"[a-z0-9_]+[.]json",kind)
        meta=parent_check(pt,kind)
        assert meta["checkpoint"]==pt and meta["seed"]==seed
        rel=Path(pt)
        records.add(rel.parent/kind)
        records.add(rel.with_suffix(".sha256"))
        return meta

    meta=load(it,model+".json")
    assert meta["sha256"]==release.digest(ck.locate(it).read_bytes())
    from folio_origin import lesson
    meta=lesson(meta,load)
    prior=calibrated(meta,load)
    base=restored(prior,load)
    _,line=practice(base,load)
    records.add(Path(line["checkpoint"]).parent/"practice.json")
    return net,it,records


class Out:
    def __init__(self,root):
        self.base=root
        self.files={}

    def add(self,rel,data,kind="text"):
        rel=Path(rel)
        if rel.is_absolute() or ".." in rel.parts or re.fullmatch(r"[a-zA-Z0-9_./-]+",rel.as_posix()) is None:
            raise ValueError("Bad export path")
        if kind=="text":
            if rel.suffix==".py":
                data=data.replace(b"\r\n",b"\n")
                compile(data,str(rel),"exec")
            scan=data
            if rel.parent==Path("src")/release.HERE.relative_to(release.ROOT):
                # These are the exact reviewed multiplication sites in three dependencies.
                ops={"defer_after.py":(b"now@" + b"core.ending",b"now@" + b"core.code"),
                     "fit_defer.py":(b"now@" + b"core.code",),
                     "fit_hue.py":(b"x.T@" + b"torch.linalg.solve",)}
                for op in ops.get(rel.name,()):
                    assert scan.count(op)==1
                    scan=scan.replace(op,op.replace(b"@",b" @ "))
            if not allowed_text(scan):
                raise ValueError("Private text check "+str(rel))
        elif kind=="glyphs":
            assert rel.as_posix()=="data/letters.npy"
        elif kind=="release":
            assert rel.as_posix()=="public.tar"
        elif kind=="weights":
            assert re.fullmatch(r"data/v2(?:case|salute|caser|greet|lantern|halo|beacon|lucid|spectra|lens|bifocal)[123]/deploy[.]pt",rel.as_posix())
        else:
            raise ValueError("Missing export type")
        p=self.base/rel
        key=rel.as_posix()
        if key in self.files:
            assert self.files[key]==release.digest(data)
            return
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open("xb") as f:
            f.write(data)
        self.files[key]=release.digest(data)


@torch.no_grad()
def build(a):
    folder=ck.private(a.name)
    assert a.seeds and set(a.seeds)<=set((1,2,3))
    folder.mkdir(exist_ok=False)
    out=Out(folder/"eval")
    hashes=release.manifest()
    member=release.BENCH.relative_to(release.ROOT)
    for name in ("hf_v1_1/SHA256SUMS",):
        out.add("src"/member/name,(release.BENCH/name).read_bytes())
    archive=io.BytesIO()
    with tarfile.open(release.ARCHIVE) as src,tarfile.open(fileobj=archive,mode="w") as dst:
        for seed in a.seeds:
            obj=f"v1_run3_CFB_s{seed}.pt"
            found=[m for m in src.getmembers() if m.isfile() and Path(m.name).name==obj]
            assert len(found)==1
            data=src.extractfile(found[0]).read()
            assert release.digest(data)==hashes[obj]
            meta=tarfile.TarInfo(obj)
            meta.size=len(data)
            dst.addfile(meta,io.BytesIO(data))
            info=f"CFB_s{seed}.json"
            p=member/"results/circuit_v1/run3"/info
            raw=(release.ROOT/p).read_bytes()
            assert release.digest(raw.replace(b"\r\n",b"\n"))==hashes["results/"+info]
            out.add("src"/p,raw)
    out.add("public.tar",archive.getvalue(),"release")
    pad=pp.Pad("cpu")
    # Re-encode the raster array, omitting any container metadata.
    glyph=io.BytesIO()
    arr=np.load(release.HOME/"letters.npy",allow_pickle=False)
    assert arr.shape==(6,95,16,8) and arr.dtype==np.uint8 and release.digest(arr.tobytes())==pad.info["sha256"]
    np.save(glyph,arr,allow_pickle=False)
    out.add("data/letters.npy",glyph.getvalue(),"glyphs")
    out.add("data/letters.json",json.dumps(dict(sha256=pad.info["sha256"])).encode())
    for seed in a.seeds:
        net,path,records=compact(seed,a.model)
        for rel in records:
            out.add("data"/rel,(release.HOME/rel).read_bytes())
        out.add("data"/Path(path),ck.locate(path).read_bytes(),"weights")
        assert not net.training
    selected=set()
    for module in list(sys.modules.values()):
        f=getattr(module,"__file__",None)
        if not isinstance(f,str) or not f.endswith(".py"):
            continue
        # PyTorch's dynamically generated registries expose a relative
        # synthetic filename (for instance _classes.py). The source
        # modules we actually import all have absolute paths in -I mode.
        if not Path(f).is_absolute():
            if (Path.cwd()/f).is_file():
                raise ValueError("Unresolved module source")
            continue
        p=Path(f).resolve()
        if not p.is_relative_to(release.ROOT):
            continue
        root=release.BENCH.parents[1]
        if not p.is_relative_to(release.HERE):
            if not p.is_relative_to(root):
                raise ValueError("Unexpected module "+p.name)
            # The CFB imports shared language and device primitives. Require
            # byte identity (up to checkout line endings) with the public tree.
            import subprocess
            ref="874ce12ea421e9ce18e30a4e34d29fb76ba64bd0:"+p.relative_to(release.ROOT).as_posix()
            old=subprocess.check_output(["git","show",ref],cwd=release.ROOT)
            assert old.replace(b"\r\n",b"\n")==p.read_bytes().replace(b"\r\n",b"\n")
        selected.add(p.relative_to(release.ROOT))
    assert Path(__file__).resolve().relative_to(release.ROOT) in selected
    for path in sorted(selected):
        out.add("src"/path,(release.ROOT/path).read_bytes())
    manifest=dict(files=out.files,seeds=a.seeds,model=a.model,glyphs=pad.info["sha256"])
    ck.record(out.base/"pack.json",manifest)
    f=folder/"bundle.tar"
    with tarfile.open(f,"x") as z:
        for i in [*sorted(out.files),"pack.json"]:
            raw=(out.base/i).read_bytes()
            entry=tarfile.TarInfo(i)
            entry.size=len(raw)
            z.addfile(entry,io.BytesIO(raw))
    stamp=dict(seeds=a.seeds,at=now(),n=len(out.files),scripts=len(selected),size=f.stat().st_size,
               sha256=release.digest(f.read_bytes()),header=release.digest((out.base/"pack.json").read_bytes()))
    # These expected worlds are outside the transport archive. The
    # examiner on the portable side regenerates them from source.
    frozen={"posts":dict(cases=atlas_test.test.subjects())}
    bank=atlas_test.names()
    for panel in range(atlas_test.COUNT):
        _,_,cases,layouts=atlas_test.setup(panel,bank)
        frozen[str(panel)]=dict(cases=cases,layouts=layouts)
    ck.record(folder/"worlds.json",frozen)
    ck.record(folder/"summary.json",stamp)
    print(stamp)


@torch.no_grad()
def verify(a):
    """Synthetic assertion using exactly the available deployment files."""
    folder=release.ROOT.parent
    assert (folder/"data").resolve()==release.HOME and release.ARCHIVE.resolve()==folder/"public.tar"
    manifest=json.loads((folder/"pack.json").read_bytes())
    for path,wanted in manifest["files"].items():
        assert release.digest((folder/path).read_bytes())==wanted
    assert a.seed in manifest["seeds"]
    g=Path("v2"+manifest["model"]+str(a.seed))/"deploy.pt"
    start=time.perf_counter()
    _,label,_=compact(a.seed,manifest["model"])
    model,_=assembly.load(label,a.device)
    assert label==g.as_posix()
    dev=pp.Pad(a.device)
    deck=pp.subjects()
    indices=wire.choose(deck)
    cpu=pp.Pad("cpu")
    frame=pp.ui.sheet(cpu,[v["turns"][0][0] for v in deck],pp.ORIGIN,"clean",pp.ui.palette(cpu))
    screen=pp.take(frame,torch.tensor(indices))
    page=type(screen)(*(value.to(a.device) for value in screen))
    setup=time.perf_counter()
    roll=pp.ui.Roll(model,dev,page)
    st=pp.ui.begin(model,page)
    start_run=time.perf_counter()
    after,matrix=roll.run(page,st)
    if a.device=="cuda":
        torch.cuda.synchronize()
    seconds=time.perf_counter()-start_run
    prompts,answers=zip(*(deck[i]["turns"][0] for i in indices),strict=True)
    records=pp.grader.measure(dev,"clean",0,matrix,list(answers),list(prompts),after,page.when.tolist())
    rows=[{k:v for k,v in row.items() if k in ("events","heard","wanted","voltage","seen","first","complete")}
          for row in records]
    assert all(t["heard"]==p for t,p in zip(rows,prompts,strict=True))
    choices=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    info=dict(seed=a.seed,sha256=fp(label),time=seconds,loading=setup-start,build=start_run-setup,
              elapsed=time.perf_counter()-start,header=release.digest((folder/"pack.json").read_bytes()),
              engine=a.device,torch=str(torch.__version__),numpy=str(np.__version__),
              frame=pp.hash_tensor(screen.frame),choices=choices,n=len(records),
              exact=sum(z["complete"] for z in records),ticks=pp.ui.TICKS,os_input=False)
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    ck.record(dest/"portable.json",info)
    print(json.dumps(info))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    sub=cli.add_subparsers(dest="action",required=True)
    offer=sub.add_parser("build")
    offer.add_argument("--model",choices=successors.TRIALS,default="case")
    offer.add_argument("--seeds",nargs="+",type=int,required=True)
    trial=sub.add_parser("verify")
    trial.add_argument("--seed",type=int,required=True)
    trial.add_argument("--device",choices=("cpu","cuda"),required=True)
    opts=cli.parse_args()
    if opts.action=="build":
        build(opts)
    else:
        verify(opts)
