"""ESCROW. Electrical switch selected only from past and present owner contacts.

A shared experimental prefix saves computation. No sibling answer is visible
on normal turns, even at shared prefixes. Only 'reverse' uses the twin's bit.
"""
from pathlib import Path
from hashlib import sha256
import sys
import time
import json
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from escrow_train import load,digest,signature,store,parse,programs
from escrow_cases import ARMS,VISIT,DECKS,KEYS,exam,CAP,sessions
from escrow_cell import latch,pack,EARLY
from book_train import atomic
from crosswire_run import replay,state_distance,contacts,decode_batch
from hinge_run import CAP as MAXIMUM,program as legacy,plan

STUDY="d7f39a53852848aa60c81c3389e35ace10161cc385878f64316eaf2974edffad"
PAIRS=dict(apply="leave",leave="apply",yes="no",no="yes")
SAY=("q0","q1","apply","leave","yes","no")
CONTEXTS=("clear","delayed","late")
STEPS={"clear":("start",),"delayed":("start","filler"),"late":("start","pause")}
LABELS=("start","apply","yes","opening")


def dossier(cfg,fit):
    assert cfg["lock"]==STUDY
    return dict(arm=cfg["arm"],seed=cfg["seed"],config=signature(cfg),fit=signature(fit),weights=fit["weight"],
         lock=STUDY,arms=list(ARMS),limits=[CAP,MAXIMUM],n=cfg["n"],visits=list(VISIT),
         agent=programs(),hinge=legacy(),test=digest(Path(__file__)))


def signals(table,net,coded):
    # Causal even in early control. Read only at the requested piece.
    z=pack(coded)
    last,early=net(table,z)
    assert torch.isfinite(last).all() and torch.isfinite(early).all()
    return dict(final=last.tolist(),early=early.tolist())


def select(view,key,values):
    if view=="labels":
        return [key in LABELS]*12
    if view in ("native","hold"):
        return [view=="native"]*12
    if view=="reverse":
        key=PAIRS.get(key,key)
        view="final"
    assert view in ("early","final")
    return [z>=0. for z in values[key][view]]


def owner(reader,mask,n,sequence,before,allow,reply=False,uniform=False,maximum=CAP):
    # All rows hear their new message. Only the committed conductances
    # can be rolled back. No thought, speaker history or lag is reset.
    keep=n>0 and not all(allow)
    stem=[0,1] if before is None else [1]
    suffix=[3,2] if reply and not keep else [3]
    words=[stem+s+suffix for s in sequence]
    if uniform:
        assert all(s==words[0] for s in words) and before is not None
        head,state=contacts(reader,words[0],before)
    else:
        head,state=reader.advance(words,before)
    if keep:
        state=latch(before,state,n,torch.tensor(allow))
        if reply:
            head,state=contacts(reader,[2],state)
    if not reply:
        return None,state
    return decode_batch(reader,(head,state),mask,None,maximum,True)


class Panel:
    """Ordinary transitions, reusing only exact common histories within a test."""
    def __init__(self,material,display,maximum=CAP):
        self.reader,self.mask,self.n,table,gate=material
        self.coded={k:[self.reader.tokens(s) for s in v] for k,v in display.items()}
        self.values={k:signals(table,gate,z) for k,z in self.coded.items()}
        if "yes" in display:
            for a,b in zip(self.coded["yes"],self.coded["no"],strict=True):
                assert len(a)>EARLY and len(b)>EARLY and a[:EARLY]==b[:EARLY]
            assert select("early","yes",self.values)==select("early","no",self.values)
        self.cache={}
        self.maximum=maximum

    def call(self,view,key,prev=((),None),reply=False,uniform=False,check=False):
        origin,before=prev
        permission=select(view,key,self.values)
        tag=origin+((key,tuple(permission) if self.n else (),reply,uniform),)
        def step(s):
            return owner(self.reader,self.mask,self.n,self.coded[key],s,permission,reply,uniform,self.maximum)
        if tag not in self.cache:
            self.cache[tag]=step(before)
        answers,state=self.cache[tag]
        if check:
            a2,s2=step(replay(before))
            assert a2==answers and state_distance(s2,state)==0
        return answers,(tag,state)


def probe(material,pool,deck,role):
    display=exam(pool,deck,role)
    p=Panel(material,display)
    answers={}
    for view in ARMS:
        _,s=p.call(view,"start")
        before=replay(s[1])
        _,d=p.call(view,"filler",s,uniform=True)
        _,delayed=p.call(view,"pause",s)
        data={}
        for key in ("q0","q1"):
            data[key],_=p.call(view,key,d,True,True,check=(key=="q0" and view=="final"))
        for context,origin in (("clear",s),("delayed",d)):
            for key in ("apply","leave"):
                data[context+"_"+key],_=p.call(view,key,origin,True)
        for act,key in (("apply","yes"),("leave","no")):
            _,z=p.call(view,key,delayed)
            data["late_"+act],_=p.call(view,"q0",z,True,True,check=(view=="final"))
        assert state_distance(s[1],before)==0
        answers[view]=data
    return dict(signals=p.values,answers=answers,shared=len(p.cache))


def visits(material):
    data=list(sessions("natural"))
    answers={v:[] for v in VISIT}
    signals_by_batch=[]
    shared=0
    for start in range(0,48,12):
        group=data[start:start+12]
        display={k:[r[k] for r in group] for k in ("opening","apply","leave","asked","spare")}
        p=Panel(material,display,MAXIMUM)
        signals_by_batch.append(p.values)
        for view in VISIT:
            opening,s=p.call(view,"opening",reply=True)
            before=replay(s[1])
            batch=[dict(open=a) for a in opening]
            for k in ("apply","leave"):
                first,z=p.call(view,k,s,True,check=(view=="final" and start==0))
                second,z=p.call(view,"asked",z,True)
                third,_=p.call(view,"spare",z,True)
                for row,parts in zip(batch,zip(first,second,third,strict=True),strict=True):
                    row[k]=list(parts)
            assert state_distance(s[1],before)==0
            answers[view].extend(batch)
        shared+=len(p.cache)
    return dict(signals=signals_by_batch,answers=answers,shared=shared)


def prior(root,name,cfg):
    tag=cfg["arm"]+str(cfg["seed"])
    if name=="natural":
        d=root/("v2hingeoriginal"+tag)
        assert json.loads((d/"settings.json").read_bytes())==plan(cfg["arm"],cfg["seed"],"original",cfg["base"])
        p=d/"natural.private"
        assert digest(p)==json.loads((d/"natural.json").read_bytes())["sha256"]
        return json.loads(p.read_bytes())
    d=root/("v2crosswireafter"+tag)
    assert json.loads((d/"settings.json").read_bytes())["proof"]==cfg["base"]
    p=d/(name+".private")
    assert digest(p)==json.loads((d/(name+".json")).read_bytes())["source"]
    raw=json.loads(p.read_bytes())["results"]
    ref={"q"+str(k):raw[str(k)+"_user"]["out"] for k in (0,1)}
    for context in ("clear","delayed"):
        for a,b in (("apply","apply"),("leave","consider")):
            ref[context+"_"+a]=raw["2_"+context+"__"+b+"__keep__keep"]["out"]
    return ref


def reference(record,ref,n):
    u=record["answers"]["native"]
    if isinstance(ref,dict):
        assert all(ref[k]==u[k] for k in ref),[k for k in ref if ref[k]!=u[k]]
    else:
        assert ref==u
    if n==0:
        assert all(v==u for v in record["answers"].values())


@torch.inference_mode()
def run(root,arm,i):
    reader,port,pool,table,gate,cfg,fit=load(root,arm,i)
    material=reader,port.mask,cfg["n"],table,gate
    dest=root/("v2escrow"+arm+str(i))
    dest.mkdir(exist_ok=True)
    setup=dossier(cfg,fit)
    if not (dest/"settings.json").exists():
        store(dest/"settings.json",setup)
    assert json.loads((dest/"settings.json").read_bytes())==setup
    hashes={}
    for name in [d+"_"+k for d in DECKS for k in KEYS]+["natural"]:
        proof=dest/(name+".json")
        path=dest/(name+".private")
        ref=prior(root,name,cfg)
        if not proof.exists():
            t=time.monotonic()
            doc=visits(material) if name=="natural" else probe(material,pool,*name.split("_"))
            reference(doc,ref,cfg["n"])
            body=json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
            if not path.exists():
                atomic(path,lambda q:q.write_bytes(body))
            assert body==path.read_bytes()
            store(proof,dict(panel=name,settings=signature(setup),source=sha256(body).hexdigest(),
                             reference=signature(ref),seconds=time.monotonic()-t,shared=doc["shared"]))
        result=json.loads(proof.read_bytes())
        assert digest(path)==result["source"] and result["settings"]==signature(setup)
        assert result["reference"]==signature(ref)
        hashes[name]=digest(proof)
        print(arm,i,name,result["shared"],round(result["seconds"],2),flush=True)
    target=dest/"complete.json"
    if not target.exists():
        store(target,hashes)
    assert json.loads(target.read_bytes())==hashes


if __name__=="__main__":
    run(**parse())
