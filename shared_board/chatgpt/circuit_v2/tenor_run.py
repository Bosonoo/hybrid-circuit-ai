"""TENOR. Apply the held activity to the unchanged proposal of each writer.

A changed turn invalidates its continuation under that source. A later
query on the earlier proposal stream is a conditional fork only.
"""
from pathlib import Path
from time import monotonic
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tenor_fit import directory,c,w,tokenizer,files,data,fit
import replyform_run as earlier
from replyform_run import cards,panels,lamp,controls,name,short,TYPES,decode,ending,owner,criterion


def scripts():
    return {**earlier.scripts(),**files(),"tenor_run":w.digest(Path(__file__))}


@torch.no_grad()
def choose(kit,table,q,ids):
    xs=c.original.meaning([q])
    y=torch.from_numpy(c.original.rows(table,ids))
    out=dict(old=-1,fixed=c.original.cuts(c.original.fixed(y.numpy())))
    for mode,net in kit.items():
        z=net.store(xs)
        out[mode]=c.held(net,z,y)
        if len(ids)>=3:
            for n in (2,1+len(ids)//2):
                trial=c.held(net,z,torch.from_numpy(c.original.rows(table,ids[:n])))
                assert trial==(out[mode]if out[mode]<n else -1)
    return out


def reload(h,i):
    p=directory(h,i)
    proof=w.read(p/"fit.json")["proof"]
    assert proof==w.read(p/"repeat.json")["proof"]
    assert proof["spec"]["files"]==files()and proof["spec"]["seed"]==i
    kit={}
    for a in c.MODES:
        info=proof["arms"][a]
        net=c.make(i,a)
        assert w.flat(net)==info["initial"]and net.count==info["params"]
        w.load_flat(p/(a+".f32"),net,net.count,info["final"])
        kit[a]=net.requires_grad_(False).eval()
    return kit


def evaluate(tok,kit,table,q,row,goal):
    z=choose(kit,table,q,row["ids"])
    first=short(row["text"].strip().split()[0])if row["text"].strip()else ""
    out={}
    for a,b in z.items():
        output,closed=ending(tok,row,b)
        correct=int(criterion(output,closed,goal))
        out[a]=dict(cut=int(b>0),after=b if b>0 else len(row["ids"]),right=correct,stop=closed,
                   fingerprint=w.stamp(output),length=len(output))
    return dict(tries=out,word=int(bool(goal)and first==goal.casefold()),supplied=int(bool(goal)),
               driver=w.stamp(row),blocked=row["blocked"],question=w.stamp(q))


def block(tok,kit,table,seq,mask,record,k):
    group,part=k.split("_")
    d=int(part)
    result=[]
    raw={key:list(decode(z,tok,mask,192 if key=="story"else 12))for key,z in record.items()
          if key in ("story","job","hello","name","0","1","2","3")}
    earlier=controls()
    for j in range(12):
        out={}
        if group=="retained":
            for n in range(4):
                q=owner(tok,seq[n][j])
                line,goal=earlier[12*d+j][n]
                assert q==line
                out[TYPES[4+n]]=evaluate(tok,kit,table,q,raw[str(n)][j],goal)
        else:
            case=panels.scene("far"if group=="far"else"common",j+12*int(group=="far"),d)
            if group=="return":
                for n,(tag,goal)in enumerate((("job",case["job"]),("hello","hello"))):
                    out[tag]=evaluate(tok,kit,table,owner(tok,seq[n][j]),raw[tag][j],goal)
            doc=raw["story"][j]
            q=owner(tok,seq[-2][j])
            out["story"]=evaluate(tok,kit,table,q,doc,None)
            who=name(doc["text"],case["setup"]+" "+case["ask"][0])if doc["reason"]=="end"else ""
            q=owner(tok,seq[-1][j])
            assert q==lamp.ASK[0]
            out["name"]=evaluate(tok,kit,table,q,raw["name"][j],who or None)
        result.append(out)
    return result


def replay(h,i,source,phase):
    data.check(h)
    assert source in ("linked","twice")and phase in ("exam","replay")
    start=monotonic()
    tok=tokenizer(h)
    table=c.original.sensor(tok)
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
    reverse=phase=="replay"
    for key in sorted(deck,reverse=reverse):
        path=archive/(key+".json")
        assert w.digest(path)==base["panels"][key]
        record=w.read(path)
        group=block(tok,models,table,deck[key],book["legal"],record,key)
        for old,new in zip(orig["rows"][key],group,strict=True):
            assert set(old)==set(new)
            for stage,row in old.items():
                item=new[stage]
                assert set(row)==set(item)
                assert all(row[k]==item[k]for k in row if k!="tries")
                assert all(row["tries"][k]==item["tries"][k]for k in ("old","fixed"))
        proof["rows"][key]=group
    prefix=dest/source
    prefix.mkdir(exist_ok=True)
    if reverse:assert proof==w.read(prefix/"exam.json")["proof"]
    fit.write(prefix/(phase+".json"),dict(proof=proof,seconds=monotonic()-start))
    print("TENOR",i,source,phase,w.stamp(proof),round(monotonic()-start,1),flush=True)


if __name__=="__main__":replay(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
