"""PROMPTER. One altered interaction inside the same matched practice, visits and held decisions."""
from pathlib import Path
from unittest.mock import patch
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prompter_fit as train
import cueframe_run as cue
import helmsman_run as prior
from helmsman_run import old,previous,SHAPE,ORDERS,rows
from prompter_fit import torch,read,save,sha,pin,fingerprint,place,guard,ARMS,MODES,DECK,EXTRA
BASE=(("direct","direct"),("original","balanced"))


def code():
    return dict(before=pin(cue.code()),experiment=pin(train.code()),run=sha(Path(__file__)))


def sources(h,i):
    ref=cue.ready(h,i)
    d=cue.folder(h,i)
    x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
    r,=[r for r in rows("runs","cueframe")if r["seed"]==i]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==r["exam"]
    assert z["cfg"]["code"]==cue.code()and sha(d/"repeat.json")==r["repeat"]
    assert z["cfg"]["parent"]==pin(ref)and z["cfg"]["deck"]==pin(cue.manifest(i))
    return ref,z


def compare(new,old):
    for m,n in BASE:assert new[m]==old[n]


def stories_and_pairs(floor,nets,rev,ref):
    stories,pairs=prior.stories_and_pairs(floor,nets,rev,ref)
    for entry,v in zip(pairs,ref["conflict"],strict=True):
        assert all(entry[k]==v[k]for k in ("family","early","halt","original","inputs","middle","finish"))
        compare(entry["observed"],v["observed"])
    for block,u in zip(stories,ref["stories"],strict=True):compare(block["rows"],u["rows"])
    return stories,pairs


def replay(h,i,floor,nets,rev,pairs,diagnostic):
    stamps=[(MODES.index(a),cue.MODES.index(b))for a,b in BASE]
    t=time.monotonic()
    with patch.object(cue,"MODES",MODES):
        if rev:cell,anchor=cue.transfer(floor,nets,rev,dict(conflict=pairs))
        practice,begin=cue.practice(i,t,floor,nets,rev,h)
        if not rev:cell,anchor=cue.transfer(floor,nets,rev,dict(conflict=pairs))
    cell["practice"]=practice
    assert diagnostic["anchor"]==anchor and diagnostic["start"]==begin
    for name in cue.CROSS:
        for pack,ref in zip(cell[name],diagnostic["data"][name],strict=True):
            for r,y in zip(pack,ref,strict=True):
                assert all(r[m]==y[n]for m,n in stamps)
    return cell


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    d=place(h,i)
    guard(h,t)
    ref,diagnostic=sources(h,i)
    floor=train.Floor(h,out,i)
    oldnet,r=train.previous.base.load(h,i,"direct")
    assert ref["cfg"]["base"]==floor.mark==r["cfg"]["author"]
    nets={"direct":oldnet,"original":train.previous.load(h,i,"balanced")[0]}
    for x,y in BASE:assert fingerprint(nets[x].state_dict())==ref["cfg"]["model"][y]
    for a in ARMS:
        net,receipt=train.load(h,i,a)
        assert receipt["cfg"]["author"]==floor.mark and receipt["cfg"]["old"]==pin(r["cfg"])
        assert sum(v.numel()for v in net.parameters())==7047
        nets[a]=net
    for a in ("close","level"):
        off=train.cell.Phrase("original").eval().requires_grad_(False)
        off.load_state_dict(nets[a].state_dict(),strict=True)
        nets[a+"_cut"]=off
    assert tuple(nets)==MODES
    model={a:fingerprint(net.state_dict())for a,net in nets.items()}
    cfg=dict(seed=i,code=code(),model=model,base=floor.mark,deck=DECK,extra=EXTRA,prior=pin(ref),
             contrast=pin(diagnostic),engine=str(torch.__version__))
    dst=d/(phase+".json")
    if dst.exists():
        x=read(dst)
        assert x["proof"]["cfg"]==cfg and pin(x["proof"])==x["stamp"]
        if phase=="repeat":assert x["proof"]==read(d/"exam.json")["proof"]
        return
    rev=phase=="repeat"
    original={(r["panel"],r["depth"],r["place"]):r for r in ref["blocks"]}
    data={}
    with patch.object(old,"MODES",MODES),patch.object(prior,"MODES",MODES):
        if rev:stories,pairs=stories_and_pairs(floor,nets,rev,ref)
        for p,depth in old.order(SHAPE,rev):
            for order in old.order(ORDERS,rev):
                key=(p,depth,order)
                block=old.examine(floor,nets,*key,rev)
                baseline=original[key]
                assert all(block[k]==baseline[k]for k in ("inputs","anchor","ending"))
                compare(block["data"],baseline["data"])
                data[key]=block
                guard(h,t)
            print("PROMPTER",i,phase,p,depth,round(time.monotonic()-t,2),flush=True)
        if not rev:stories,pairs=stories_and_pairs(floor,nets,rev,ref)
        commands=replay(h,i,floor,nets,rev,pairs,diagnostic)
    assert model=={a:fingerprint(net.state_dict())for a,net in nets.items()}
    assert floor.mark["weights"]==floor.digest()
    proof=dict(cfg=cfg,blocks=[data[p,d,k]for p,d in SHAPE for k in ORDERS],stories=stories,conflict=pairs,commands=commands)
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard(h,t)
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))


if __name__=="__main__":
    train.setup()
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
