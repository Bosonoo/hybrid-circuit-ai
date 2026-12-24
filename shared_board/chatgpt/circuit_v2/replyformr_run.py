"""REPLYFORMR. Run the crossed curriculum on verified, unchanged WRITELINK outputs."""
from pathlib import Path
from time import monotonic
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import replyform_run as earlier
from replyformr_fit import location as directory,c,w,tokenizer,files,data,fit,VARIANTS,ALSO
from writelink_run import cards


def scripts():
    return {**earlier.scripts(),**files(),"replyformr_run":w.digest(Path(__file__))}


def compare(prev,branch):
    for old,new in zip(prev,branch,strict=True):
        assert set(old)==set(new)
        for key,row in old.items():
            item=new[key]
            assert set(row)==set(item)
            assert all(row[k]==item[k]for k in row if k!="tries")
            assert all(row["tries"][k]==item["tries"][k]for k in ("old","fixed"))


def reload(h,i):
    p=directory(h,i)
    proof=w.read(p/"fit.json")["proof"]
    assert proof==w.read(p/"repeat.json")["proof"]
    assert proof["spec"]["files"]==files()and proof["spec"]["seed"]==i
    kit={}
    for a in (*VARIANTS,*ALSO):
        info=proof["arms"][a]
        net=c.make(i,a if a in ALSO else "intent")
        assert w.flat(net)==info["initial"]and net.count==info["params"]
        w.load_flat(p/(a+".f32"),net,net.count,info["final"])
        kit[a]=net.requires_grad_(False).eval()
    return kit


def replay(h,i,source,phase):
    data.check(h)
    assert source in ("linked","twice")and phase in ("exam","replay")
    start=monotonic()
    tok=tokenizer(h)
    table=c.sensor(tok)
    models=reload(h,i)
    dest=directory(h,i)
    archive=h/f"v2writelink{i}"/source
    base=w.read(archive/"exam.json")["proof"]
    assert base==w.read(archive/"replay.json")["proof"]and base["seed"]==i and base["arm"]==source
    book=w.read(h/f"v2seafoldcourse{i}"/"queries.json")
    extra=w.read(h/f"v2foreshadow{i}"/"branches.json")
    deck=cards(tok,book,extra)
    assert w.stamp(deck)==base["deck"]
    proof=dict(seed=i,parent=source,files=scripts(),net=base["net"],fit=w.digest(dest/"fit.json"),
             repeated=w.digest(dest/"repeat.json"),deck=base["deck"],panels=base["panels"],
             prior=w.digest(archive/"exam.json"),restored=w.digest(archive/"replay.json"),rows={})
    assert len(deck)==len(base["panels"])==14
    past=earlier.directory(h,i)/source
    orig=w.read(past/"exam.json")["proof"]
    assert orig==w.read(past/"replay.json")["proof"]and orig["files"]==earlier.scripts()
    for k in ("net","parent","seed","deck","panels","prior","restored"):assert orig[k]==proof[k]
    proof.update(original=w.digest(past/"exam.json"),confirmed=w.digest(past/"replay.json"))
    proof["rows"]={name:{}for name in VARIANTS}
    reverse=phase=="replay"
    for key in sorted(deck,reverse=reverse):
        path=archive/(key+".json")
        assert w.digest(path)==base["panels"][key]
        record=w.read(path)
        for name in VARIANTS:
            kit=dict(intent=models[name],**{a:models[a]for a in ALSO})
            group=earlier.block(tok,kit,table,deck[key],book["legal"],record,key)
            compare(orig["rows"][key],group)
            proof["rows"][name][key]=group
    prefix=dest/source
    prefix.mkdir(exist_ok=True)
    if reverse:assert proof==w.read(prefix/"exam.json")["proof"]
    fit.write(prefix/(phase+".json"),dict(proof=proof,seconds=monotonic()-start))
    print("REPLYFORMR",i,source,phase,w.stamp(proof),round(monotonic()-start,1),flush=True)


if __name__=="__main__":replay(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
