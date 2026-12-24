"""REPLYFORM. Causal termination before a new piece, with unchanged proposal source.

After any early termination the source suffix is invalid. Later queries
are independent branches on the original writer, never from that suffix.
"""
from pathlib import Path
from time import monotonic
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from replyform_fit import directory,c,w,tokenizer,files,data,fit
from writelink_run import cards,readback,panels,lamp
from incharacter_lesson import controls
from incharacter_cases import name,short,TYPES
from seafold_verify import decode


def scripts():
    names=("replyform_run","writelink_run","lampdesk_cases","seafold_verify")
    return {**files(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in names}}


def reload(h,i):
    p=directory(h,i)
    proof=w.read(p/"fit.json")["proof"]
    assert proof==w.read(p/"repeat.json")["proof"]
    assert proof["spec"]["files"]==files()and proof["spec"]["seed"]==i
    kit={}
    for a in c.ARMS:
        info=proof["arms"][a]
        net=c.make(i,a)
        assert w.flat(net)==info["initial"]and net.count==info["params"]
        w.load_flat(p/(a+".f32"),net,net.count,info["final"])
        kit[a]=net.requires_grad_(False).eval()
    return kit


def owner(tok,row):
    assert row[0]in (0,1)and row[-2:]==[3,2]and list(row).count(1)==1
    return readback(tok,row[1+int(row[0]==0):-2])


def ending(tok,row,point):
    if point<0:return row["text"],int(row["reason"]=="end")
    assert 0<point<len(row["ids"])
    return tok.decode([p-8 for p in row["ids"][:point]]),1


def evaluate(tok,kit,table,q,row,goal):
    z=c.choose(kit,table,q,row["ids"])
    first=short(row["text"].strip().split()[0])if row["text"].strip()else ""
    out={}
    for a,b in z.items():
        output,closed=ending(tok,row,b)
        correct=int(criterion(output,closed,goal))
        out[a]=dict(cut=int(b>0),after=b if b>0 else len(row["ids"]),right=correct,stop=closed,
                   fingerprint=w.stamp(output),length=len(output))
    return dict(tries=out,word=int(bool(goal)and first==goal.casefold()),supplied=int(bool(goal)),
               driver=w.stamp(row),blocked=row["blocked"],question=w.stamp(q))


def criterion(output,closed,goal):
    if not closed or goal is None:return False
    if goal=="":return not output
    return short(output)==goal.casefold()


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
    table=c.sensor(tok)
    kit=reload(h,i)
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
    reverse=phase=="replay"
    for key in sorted(deck,reverse=reverse):
        path=archive/(key+".json")
        assert w.digest(path)==base["panels"][key]
        proof["rows"][key]=block(tok,kit,table,deck[key],book["legal"],w.read(path),key)
    prefix=dest/source
    prefix.mkdir(exist_ok=True)
    if reverse:assert proof==w.read(prefix/"exam.json")["proof"]
    fit.write(prefix/(phase+".json"),dict(proof=proof,seconds=monotonic()-start))
    print("REPLYFORM",i,source,phase,w.stamp(proof),round(monotonic()-start,1),flush=True)


if __name__=="__main__":replay(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
