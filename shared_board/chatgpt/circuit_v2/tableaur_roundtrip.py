"""Reproduce the parameter-gradient control on the final 64 examples."""
import sys
from pathlib import Path
from hashlib import sha256

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from tableaur_train import Lessons,datasets,verified,save,STEPS


def observe(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a,fit=verified(root,"PD4",1,"free")
    b,other=verified(root,"PD4",1,"free")
    assert fit==other
    assert all(torch.equal(u,v) for u,v in zip(a.state_dict().values(),b.state_dict().values(),strict=True))
    school=Lessons(datasets(),1)
    for _ in range(STEPS):
        x,p,q,_=school.next()
    assert school.fingerprint.hexdigest()==fit["practice"]
    rows=[]
    with torch.no_grad():
        first=a(x,p,q)
        for mode in (False,True):
            for grad in (False,True):
                b.train(mode)
                b.eye.requires_grad_(grad)
                b.contact.requires_grad_(grad)
                y=b(x,p,q)
                assert torch.equal(first,a(x,p,q))
                assert torch.equal(y,b(x,p,q))
                if not grad:
                    assert torch.equal(first,y)
                rows.append(dict(train=mode,grad=grad,changed=int((first!=y).sum()),
                    delta=float((first-y).abs().max()),batch=len(y),
                    letters=int((first.argmax(-1)!=y.argmax(-1)).sum()),
                    samples=int((first.argmax(-1)!=y.argmax(-1)).any(-1).sum()),
                    signature=sha256(y.numpy().tobytes()).hexdigest()))
    store=root/"v2tableaurpd4clock1free"/"compare.json"
    save(store,dict(control=rows,fit=fit["sha256"],examples=fit["practice"],
                    program=sha256(Path(__file__).read_bytes()).hexdigest()))
    print([(x["grad"],x["changed"],x["delta"],x["samples"]) for x in rows])


if __name__=="__main__":
    observe(Path(sys.argv[1]))
