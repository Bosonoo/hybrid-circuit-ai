"""Build an explicit numerical study directory. No provider calls or automatic export."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tarfile
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_lesson as course
import incharacter_cases as c
import seafold_wire as w
from ribbon_port import SheetAlphabet
from tokenizers import Tokenizer

PACKAGE=("manifest.json","queries.json","aligned.i16","shuffled.i16","supervision.i16")
ALLOWED={"torch","math","sys","os","json","hashlib","shutil","numpy","time","pathlib",
         "triton","scriptorium_cases",*w.SOURCE}


# These are optional constructors and a verification utility in two reviewed
# public source files. Do not include them, invoke them or send their dependencies.
UNUSED={("book_cell","make"):{"book_slate","book_moor","book_bind","book_crossbar","book_scrap",
                              "book_pad","book_control","book_residual"},
        ("book_affix","verify"):{"tokenizers","book_pack"}}


def sources():
    home=Path(__file__).resolve().parent
    scripts={}
    for name in w.SOURCE:
        path=home/(name+".py")
        assert path.is_file() and path.resolve()==path and not path.is_symlink()
        text=path.read_bytes()
        assert sha256(text).hexdigest()==w.code()[name]
        assert not re.search(rb"(?i)(?:users[\\/]|[A-Za-z]:[\\/]|https?://|[.\w+-]+@[a-z0-9.-]+\.[a-z]+|bearer.\w+|(?:ghp_|hf_|AKIA)\w{15,})",text)
        tree=ast.parse(text)
        lazy={id(n):UNUSED[name,f.name]for f in tree.body if isinstance(f,ast.FunctionDef)
              and (name,f.name)in UNUSED for n in ast.walk(f) if isinstance(n,ast.ImportFrom)}
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):
                assert node.module.split(".")[0]in ALLOWED|lazy.get(id(node),set()),(name,node.module)
            elif isinstance(node,ast.Import):
                assert all(x.name.split(".")[0]in ALLOWED for x in node.names)
            elif isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
                assert node.func.id not in ("eval","exec","compile","__import__")
        scripts[path.name]=text
    # These are the three public constants actually imported by the writer.
    import scriptorium_cases as baseline
    assert baseline.TAU==4 and baseline.COURSES==("open","early") and baseline.WIDTH==128
    scripts["scriptorium_cases.py"]=w.ONLY
    return scripts


def prompts(h,seed):
    symbol=h/"v2books/edition1/alphabet.json"
    assert w.digest(symbol)==w.ALPHABET
    tokenizer=Tokenizer.from_file(str(symbol))
    def ids(q):
        k=[z+8 for z in tokenizer.encode(q).ids]
        assert k and min(k)>=8 and max(k)<4096
        return k
    def turn(q):
        return [1,*ids(q),3,2]
    panel={}
    for u,f in enumerate(c.FORMS):
        bank=[]
        for d,k in c.DIRECTIONS:
            rows=[c.trial(f,j,d,k)for j in range(c.N)]
            start=[ids(r["setup"]) for r in rows]
            tasks={}
            for idx,task in enumerate(c.BRANCHES):
                block=[]
                for beginning,r in zip(start,rows,strict=True):
                    full=ids(r["setup"]+" "+r["ask"][idx])
                    assert full[:len(beginning)]==beginning and len(full)>len(beginning)
                    block.append([*full[len(beginning):],3,2])
                tasks[task]=block
            bank.append(dict(context=[[0,1,*a]for a in start],**tasks,
                          name=turn(c.ASK_NAME[u]),aside=turn(c.DISTRACT)))
        panel[f]=bank
    retained=[[[0,*turn(pair[t][0])]for pair in course.controls()]for t in range(4)]
    mask=SheetAlphabet(symbol).mask.tolist()
    rolls=torch.rand((c.BUDGET,c.N),generator=torch.Generator().manual_seed(c.SEED+3001*seed),
                     dtype=torch.float64).tolist()
    return dict(**panel,noise=rolls,legal=mask,retained=retained)


def make(h,i,out,base=None):
    assert 1<=i<=3 and not out.exists() and out.parent.resolve()==h.resolve()
    assert course.frozen()==w.PLAN and c.lock()==w.PROBES
    assert (c.SEED,course.STEPS,course.BATCH,course.TICKS)==(w.SEED,w.STEPS,w.BATCH,w.TICKS)
    assert (c.FORMS,c.N,c.BRIEF,c.BUDGET,c.TEMP)==(w.HOLD,24,12,192,.8)
    w.disk(h)
    files=sources()
    pair,y,_,meta=course.generate(h,i)
    contents={"queries.json":json.dumps(prompts(h,i),sort_keys=True,allow_nan=False).encode()}
    for k,v in (("aligned",pair[0]),("shuffled",pair[1]),("supervision",y)):
        a=v.astype("<i2")
        assert np.array_equal(a.astype(v.dtype),v)
        contents[k+".i16"]=a.tobytes()
    if base is not None:
        assert base.is_file() and not base.is_symlink() and base.resolve()==base
        assert base.stat().st_size==4*w.AMOUNT and w.digest(base)==w.PARENTS[i-1]
    cfg=dict(seed=i,source=w.code(),alphabet=w.ALPHABET,plan=w.PLAN,probes=w.PROBES,
             data={k:sha256(v).hexdigest()for k,v in contents.items()},
             weights="random" if base is None else w.PARENTS[i-1],synthetic=meta)
    out.mkdir()
    for name,buf in {**files,**contents}.items():
        with (out/name).open("xb") as f:
            f.write(buf)
    if base is not None:
        # Only an already approved parameter-only file can reach this line.
        # Do not copy or transform a checkpoint in this packer.
        with (out/"initial.f32").open("xb") as f:
            f.write(base.read_bytes())
    seal=w.write(out/"manifest.json",cfg)
    assert w.prepare(out,"cpu")==cfg
    print("SEAFOLD",i,seal,cfg["weights"],meta["exposed"],len(files),flush=True)
    return cfg


def archive(out,dest):
    # Recheck and allowlist, exclude all experiment output and any other local files.
    assert not dest.exists() and dest.parent==out.parent and dest.suffix==".tar"
    cfg=w.prepare(out,"cpu")
    names=set(PACKAGE)
    for key,value in sources().items():
        assert (out/key).read_bytes()==value
        names.add(key)
    if cfg["weights"]!="random":
        p=out/"initial.f32"
        assert p.stat().st_size==4*w.AMOUNT and cfg["weights"]==w.PARENTS[cfg["seed"]-1]==w.digest(p)
        names.add("initial.f32")
    assert {p.name for p in out.iterdir()}==names
    with tarfile.open(dest,"x",format=tarfile.USTAR_FORMAT)as bundle:
        for name in sorted(names):
            src=out/name
            assert src.is_file() and not src.is_symlink() and src.resolve()==src
            header=tarfile.TarInfo(name)
            header.size=src.stat().st_size
            header.mode=0o600
            with src.open("rb")as f:
                bundle.addfile(header,f)
    with tarfile.open(dest,"r:")as bundle:
        assert bundle.getnames()==sorted(names)
        for item in bundle:
            assert item.isfile() and item.name in names
            with bundle.extractfile(item)as f:
                assert sha256(f.read()).hexdigest()==w.digest(out/item.name)
    print("Verified pack",len(names),dest.stat().st_size,w.digest(dest))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    root=Path(sys.argv[1]).resolve()
    i=int(sys.argv[2])
    label=sys.argv[3]
    assert re.fullmatch(r"v2seafold[a-z0-9]{1,34}",label)
    out=root/label
    use=sys.argv[4:]
    assert use in ([],["archive"],["approved","archive"])
    weights=root/("v2seafoldapproved"+str(i))/"accepted.f32" if "approved"in use else None
    make(root,i,out,weights)
    if "archive"in use:
        archive(out,root/(label+".tar"))
