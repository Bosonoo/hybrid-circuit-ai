"""SUBTEXT. Same DUOLOGUE Equal fit, changing just 16 lessons once in four."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duologue_fit as base
import subtext_material as data
from subtext_cases import TRAIN,QUOTED,batch,words
from duologue_fit import (torch,pin,read,save,sha,setup,cell,x,stream,fingerprint,Floor,previous,STEPS)
from fourfold_fit import sample as original

ALL=("equal",*TRAIN)
MODES=("direct","original",*ALL)
PARENT=base.code
OBJECTIVE=base.lesson


def code():
    return dict(parent=pin(PARENT()),practice=pin(data.code()),fit=sha(Path(__file__)))


def place(h,i,a=""):
    assert a in ("",*TRAIN)
    d=data.folder(h,i)/"commands"/a
    assert d.resolve()==d
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    for d in (h/"v2subtext29").iterdir():
        assert d.resolve()==d
        data.guard(d,t,16*2**20)


def splice(view,other):
    (old,_,mask),y=view
    z,v=other
    assert len(old)==32 and len(z)==len(QUOTED)==16 and z.size(-1)==old.size(-1)==136
    ids=list(QUOTED)
    width=max(mask.size(1),v.size(1))
    new=old.new_zeros((32,width,136))
    valid=mask.new_zeros((32,width))
    new[:,:mask.size(1)]=old
    valid[:,:mask.size(1)]=mask
    new[ids]=0
    valid[ids]=False
    new[ids,:v.size(1)]=z
    valid[ids,:v.size(1)]=v
    return (new,None,valid),y


def sample(i,k,r,a,source):
    quotes,added=source
    assert a=="together"
    view=original(i,k,r,a,quotes)
    if r%4!=k%4:return view
    return splice(view,added[k])


def inspect(i,a,k,quotes,added):
    # Compare all inputs and targets outside the changed rows exactly.
    r=k%4
    q=original(i,k,r,"together",quotes)
    obs=sample(i,k,r,"together",(quotes,added))
    (u,_,m),y=q
    (z,_,v),target=obs
    same=[n for n in range(32)if n not in QUOTED]
    ids=list(QUOTED)
    assert torch.equal(y,target)and torch.equal(u[same],z[same,:m.size(1)])
    assert torch.equal(m[same],v[same,:m.size(1)])and not v[same,m.size(1):].any()
    assert target[ids].tolist()==[c for _,c in batch(i,k,a)]
    assert v[ids].sum(1).tolist()==[len(words(s))for s,_ in batch(i,k,a)]
    assert torch.equal(z[ids,:added[k][1].size(1)],added[k][0])
    assert not z[:,:,39].count_nonzero()
    return int(v.sum()-m.sum())


def recipe(h,i,a,quotes,info):
    assert a in TRAIN
    bundle,proof=data.training(h,i,a)
    before=read(base.place(h,i)/"material.json")
    for key in ("actor","basis"):
        assert proof["cfg"][key]==before["cfg"][key]
    extra=sum(inspect(i,a,k,quotes,bundle)for k in range(128))
    report=dict(info,subtext=pin(proof),commands=data.LOCK[i-1][TRAIN.index(a)],
         revised_words=data.WORDS[i-1],parent_words=info["pieces"],pieces=info["pieces"]+8*extra,
         revised_pieces=sum(r["pieces"]for r in proof["parts"][a]))
    return bundle,report


@contextmanager
def reuse():
    # Reuse the pinned trainer and checkpoint validation. Keep its document
    # of *old* inputs at the original path, fitted weights under the new arm.
    source=base.place
    def destination(h,i,a=""):
        if a:return place(h,i,a)
        return source(h,i)
    def lesson(m,v,q,a):
        assert a in TRAIN
        return OBJECTIVE(m,v,q,"equal")
    with patch.multiple(base,code=code,guard=guard,place=destination,ARMS=TRAIN,
                        lesson=lesson,sample=sample):
        yield


def load(h,i,a):
    assert a in ALL
    if a=="equal":return base.load(h,i,a)
    with reuse():
        model,record=base.load(h,i,a)
    cfg=record["cfg"]
    assert cfg["commands"]==data.LOCK[i-1][TRAIN.index(a)] and cfg["revised_words"]==data.WORDS[i-1]
    assert cfg["subtext"]==pin(read(data.folder(h,i)/"material.json"))
    assert sum(v["pieces"]+v["terms"]for v in record["rows"])==cfg["pieces"]
    return model,record


def phase(h,i,mode):
    assert mode in ("pre","fit")
    (paths,quotes),info=base.material(h,h/"v2inlet27",i)
    _,prior=load(h,i,"equal")
    for a in TRAIN:
        t=time.monotonic()
        fresh,settings=recipe(h,i,a,quotes,info)
        assert settings["parent_words"]==prior["cfg"]["pieces"]
        guard(h,t)
        print("SUBTEXT",i,a,mode,settings["pieces"],settings["revised_pieces"],flush=True)
        with reuse():base.fit(h,i,mode,a,(paths,(quotes,fresh)),settings,t)
        del fresh
        guard(h,t)
    if mode=="fit":
        records=[load(h,i,a)[1]for a in TRAIN]
        for key in ("initial","n","order","author","base","old","practice","voices","paths"):
            assert all(q["cfg"][key]==prior["cfg"][key]for q in records)
        for key in ("mirror","batch","active","more","pieces"):
            assert len({pin([row[key]for row in q["rows"]])for q in (prior,*records)})==1
        for key in ("voice","terms"):
            assert len({pin([row[key]for row in q["rows"]])for q in records})==1
        for doc in records:
            for j,(a,b)in enumerate(zip(prior["rows"],doc["rows"],strict=True)):
                if j//128%4!=a["batch"]%4:assert a["voice"]==b["voice"]
        print("SUBTEXT restart 10 verified",i,[r["cfg"]["pieces"]for r in records],flush=True)


if __name__=="__main__":
    setup()
    for s in sys.argv[3:]:phase(Path(sys.argv[1]),int(s),sys.argv[2])
