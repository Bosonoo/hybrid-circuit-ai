"""CANTICLE. Paired practice. All learning and loss weights come from PATCHWORK."""
from pathlib import Path
import hashlib, itertools, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import canticle_cases as p
from patchwork_cases import WORD
from patchwork_teach import torch,nn,c,ctl,u,N,SLOTS,step,learn_floor,labelled

PINS=(
 ('d0cd64c9b2e4920ac9987b00873604a608befc27f55d59d8a99cd71e8d448329', 'ac0bc7c98b0db36295bb8353c565eacd63dcd145f2372b35fe96466a18ae64a6', '065a651681f4c8f7cea3bb6c12f875cc524b0d2ba2752a4101a1bdeb38ba3bec', '4bbf47140fd5238f4d23538214577e55b67ff4bd48fa36ea59bbb09ec909d6d7', '5d8d21c03964d1273b59771dd921eb0e13f8109787b7c99597ae2852f8ef3b9f'),
 ('06c0c2a946c7934d7f474030ffdf8e4e01ad596a2d21e0caf8bf98e485c65f66', '1beca966eb6782c6f83afb8865da7cd0b160449ea034a081d6e93ed6a29ff0ec', '5e764366ed4278fff4cf1545fbf0de936a12eebe77a2e82bad5d0050a3a8b593', '512ab671df6c81c814c6a7b4439244316c67cd33eb5dd7b689c61a915055f8cd', 'e971fc65b2454d9613fc8784f2ebd02394398fc2977986253e495cb5bb3c7ffc'),
 ('ef7430060dfe962828a626e4a92446a762f9d05acf25037c852589f9b928f799', '3e55ec23802de480976709cca1c7697319d7482b4167ae7210700fb5aa05ff6f', '66e1978f8ebc6ffea16e361d6359c7411fc83ee1bcdc34c41bcb5406461bf354', '1f7be3a90ce654d5a6512357c180e26833acf76f0145523c383af6816183d2e7', 'dbe5809158f7dba6bacc650afb4f7f8526a56e23a0d0569078d33fae457960a1'))


def packet(i,j,lex,s,device,arm):
    batch=p.train(i,j,arm)
    assert all(1<=len(v)<=SLOTS for v in batch)
    rows=[lex.package(v)for v in batch]
    n=len(batch)
    # Charge both orders the same dense width. Only the extra wording on
    # the first pair can affect the length of this batch.
    other,=[a for a in p.ARMS if a!=arm]
    twin=[lex.package(v)for v in p.train(i,j,other)[:2]]
    assert all(sum(k>=0 for k in r[1])==sum(k>=0 for k in t[1])for r,t in zip(rows,twin))
    size=32*((max(len(x[0])for x in rows+twin)+31)//32)
    assert n==N and size<=288
    def grid(j,pad):
        return torch.tensor([x[j]+[pad]*(size-len(x[j]))for x in rows],device=device,dtype=torch.long)
    x,y,g,links=(grid(k,pad)for k,pad in enumerate((0,-100,-100,0)))
    # Slots are padded after the last request. Their observations and targets
    # cannot affect an earlier state. The ordinary writer never sees a slot ID.
    owners=list(itertools.chain.from_iterable([list(row)+[None]*(SLOTS-len(row))for row in batch]))
    seen=s.lines([req[0] if req else "Blank." for req in owners])
    width=seen[2].shape[-1]
    destination=torch.full((len(owners),width),width,dtype=torch.long)
    focus=[]; routes=[]; depth=[]
    for k,req in enumerate(owners):
        if req is None:
            focus.append(-100);routes.append(-100);depth.append(-100)
            continue
        line,reply,kind,roles,writes=req
        for a,b in labelled(line,writes)[1]:destination[k,a]=b
        query=bool(roles)and kind!=c.CANCEL
        focus.append(ctl.pattern.findall(line).index(roles[0])if query else -100)
        routes.append(1 if not reply else (2 if kind in c.SHORT or kind==WORD else 0))
        depth.append(int(kind=="place") if kind in c.SHORT else -100)
    def to_gpu(a):return a.to(device)
    info=tuple(map(to_gpu,seen))
    targets=(to_gpu(destination),*(torch.tensor(v,device=device)for v in (focus,routes,depth)))
    # Equivalent to the unpadded labels in batch order, including each stop.
    a,b=torch.where(y!=-100)
    t=links[a,b]
    assert (t<SLOTS).all()
    marker=[c.pin(batch)]+[c.pin(v)for v in rows]
    return x,(a,b,t,y[a,b],g[a,b]),info,targets,marker


def check_manifest(rows,i,arm):
    course=hashlib.sha256()
    codes=hashlib.sha256()
    for record in rows:
        tag=record["samples"]
        assert len(tag)==N+1
        course.update(tag[0].encode("ascii"))
        for tok in tag[1:]:codes.update(tok.encode("ascii"))
    k=1+2*p.ARMS.index(arm)
    assert (course.hexdigest(),codes.hexdigest())==PINS[i-1][k:k+2]
