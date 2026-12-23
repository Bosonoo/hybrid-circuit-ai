"""Encode synthetic examples. Local-only. Inputs built from a fixed public generator."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chapbook_fiction as c
from incharacter_lesson import alphabet
from local_headroom import wait_disk


def mark(value):
    return hashlib.sha256(value).hexdigest()


def unique(path,raw):
    if not path.exists():
        with path.open("xb")as f:f.write(raw)
    assert path.read_bytes()==raw
    return mark(raw)


def raw(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def questions(tok):
    def owner(q):return [1,*tok(q),3,2]
    blocked=set(c.original.reserved())
    decks={}
    for which in c.FORMS:
        deck=[]
        for d in range(4):
            msg=[c.scenario(which,j,d)[1]for j in range(c.N)]
            blocked.update(msg)
            deck.append([[0,*owner(t)]for t in msg])
        for j in range(c.N):
            ids=[deck[d][j]for d in range(4)]
            assert len(set(map(tuple,ids)))==4 and all(Counter(ids[m])==Counter(ids[m+1])for m in (0,2))
        decks[which]=deck
    asks=[[q.format(t)for t in c.EDITS]for q in c.CHECK]
    for qs in asks:blocked.update(qs)
    blocked.update(c.OPEN)
    decks["later"]=[[owner(q)for q in qs]for qs in asks]
    decks["open"]=[[0,*owner(t)]for t in c.OPEN]
    # Precomputed identical noise for assignments, wordings, models and seeds.
    rng=np.random.default_rng(161539)
    decks["draft"]=rng.random((768,c.N)).tolist()
    decks["wide"]=rng.random((2048,c.N)).tolist()
    return decks,blocked


def produce(h,i):
    tok=alphabet(h)
    c.book.verify()
    test,reserved=questions(tok)
    blocked=set(tuple(tok(t))for t in reserved)
    batch=np.zeros((c.STEPS,c.BATCH,c.TICKS),dtype="<i2")
    # Turn labels in columns zero to four. Two paired decisions use the
    # other columns for index, alternative next piece and shared length.
    v=np.full((c.STEPS,c.BATCH,5,8),-100,dtype="<i2")
    v[:,:,:,(0,5)]=0
    stories=[]
    depth=[[],[]]
    short=[]
    used=set()
    calls=Counter()
    words=[]
    length=answers=count=0
    for j,streams in enumerate(c.generate(i)):
        assert len(streams)==c.BATCH
        drafts=[]
        for b,(turns,marks)in enumerate(streams):
            seq=[0]
            for u,(q,a,targets) in enumerate(turns):
                contact=tok(q)
                assert q not in reserved and tuple(contact)not in blocked
                used.add(tuple(contact))
                seq.extend([1,*contact,3,2])
                v[j,b,u,:5]=[len(seq)-1,*targets]
                reply=tok(a)if a else []
                if u==0 and marks is not None:
                    scene,d,k=marks
                    assert d==b<4 and len(turns)==5 and targets[-1]==2
                    z=c.root.words(a)
                    assert z.count(c.TERMS[k])==2 and c.NAMES[targets[0]].lower()in z
                    assert [s for s in c.TERMS if s in z]==[c.TERMS[k]]
                    assert [s for s in c.book.TOOLS if s in z]==[c.book.TOOLS[targets[1]]]
                    assert [s for s in c.NAMES if s.lower()in z]==[c.NAMES[targets[0]]]
                    assert 100<=len(z) and z.index(c.TERMS[k])<.35*len(z)<=.65*len(z)<=len(z)-1-z[::-1].index(c.TERMS[k])
                    loc=c.book.SCENES[scene].issues[d//2]
                    assert any(q.startswith(loc.effect)for q in z[z.index(loc.item)+1:])
                    drafts.append((reply,len(seq)-1,scene,d,k))
                    stories.append(a)
                    words.append(len(c.root.words(a)))
                if b==4 and u==0 and targets[-1]==2:short.append(a)
                assert (not a)==(targets[-1]==0)
                seq.extend([*reply,3])
                answers+=len(reply)+1
                calls[targets[-1]]+=1
            assert len(seq)<=c.TICKS,(i,j,b,len(seq))
            count+=len(seq)
            length=max(length,len(seq))
            batch[j,b,:len(seq)]=seq
        assert len(drafts)==4 and len({(z[2],z[4])for z in drafts})==1
        for b,(own,base,_,_,_)in enumerate(drafts):
            for u,xor in enumerate((1,3)):
                alt=drafts[b^xor][0]
                # Every comparison has a real choice BEFORE the stop.
                step=next(m for m,(a,f)in enumerate(zip(own,alt))if a!=f)
                assert own[:step]==alt[:step] and own[step]!=alt[step] and min(own[step],alt[step])>=8
                v[j,b,u,5:]=[base+step,alt[step],step]
                depth[u].append(step)
    assert sum(calls.values())==27648 and len(stories)==4096 and len(short)==512
    info=dict(seed=i,pieces=count,answers=answers,maximum=length,blocked=len(blocked),
        unique=len(used),calls=[calls[k]for k in range(7)],stories=mark(raw(stories)),calls_total=sum(calls.values()),
        messages=mark(raw(sorted(used))),split=mark(raw(sorted(blocked))),
        language=[min(words),sum(words),max(words)],extra=mark(raw(short)),
        forks=[[len(x),min(x),sum(x),max(x)]for x in depth])
    return {"dialogue.i16":batch.tobytes(),"forks.i16":v.tobytes(),"branches.json":raw(test)},info


def save(h,i):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    wait_disk(h)
    root=h/("v2chapbook"+str(i))
    outputs,info=produce(h,i)
    info["files"]={name:mark((Path(__file__).resolve().parent/(name+".py")).read_bytes())for name in
                   ("chapbook_cases","chapbook_chat","chapbook_fiction","chapbook_data","foreshadow_cases","wishbone_cases","interlude_cases","incharacter_cases",
                    "incharacter_lesson","crossorder_lesson")}
    root.mkdir(exist_ok=True)
    wait_disk(root)
    info["payload"]={k:unique(root/k,src)for k,src in outputs.items()}
    digest=unique(root/"deck.json",raw(info))
    print("deck",i,info["maximum"],info["unique"],info["pieces"],info["answers"],digest,flush=True)


if __name__=="__main__":save(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
