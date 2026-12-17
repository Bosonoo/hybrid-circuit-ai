"""R3SEEK. Matched substitutions and privileged interventions before a lookup."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from mep_world import sequence,TEST,AT,plates,lexicon,glyphs,checksum
from mep_model import packed,spelling
from mep_exam import trained,flatten,decode,OUT,load,store

CODE="R3SEEK"
SALT=(217903,497369)
TAGS=tuple(f+a+s for s in "123" for f in "CG" for a in "CD")
CONDITIONS=("raw","words","icons","both","shapes","demo","query","privileged")


def forms(held):
    return torch.tensor(np.stack([glyphs(x)[0] for x in lexicon(held)]))


def positions(text,held=True):
    labels=packed(forms(held))
    ref,ids=labels.sort()
    signal=packed(text)
    lookup=torch.searchsorted(ref,signal).clamp_max(len(ref)-1)
    mask=ref[lookup]==signal
    assert mask.sum(-1).eq(1).all()
    return mask,ids[lookup][mask].view(mask.shape[:-1])


def alter(salt,case,n=TEST):
    start=sequence(salt,n,"away",shots=1,witness=True)[0]
    text,film=start.text.clone(),start.frames.clone()
    mask,ids=positions(text)
    main=ids[:,AT[0]]
    left=len(lexicon(True))//2
    assert torch.all((ids%left)==(main[:,None]%left))
    # Two equally likely first letters. No dependence on the true meaning.
    if case in ("words","both"):
        options=forms(False)
        right=len(options)//2
        new=(ids%left)%right+right*(ids//left)
        text[mask]=options[new.flatten()]
        mask,ids=positions(text,False)
    if case in ("icons","both"):
        icons=torch.from_numpy(plates(False)[1])
        choice=np.random.default_rng(salt+571).integers(0,16,(n//4,2))
        choice=np.repeat(choice+np.array([0,16]),4,axis=0)
        for j in range(text.shape[1]):
            film[:,j,0]=icons[choice[:,int(AT[0]<j<=AT[1])]]
    if case=="shapes":
        bank=torch.from_numpy(plates(False)[0])
        choice=np.random.default_rng(salt+577).random((n//4,len(bank))).argsort(1)[:,:38]
        images=bank[np.repeat(choice,4,0)].view(n,19,2,64)
        a,b=images.unbind(2)
        active=(film[:,:,3:]!=film[:,:,1:2]).any(-1,keepdim=True)
        film[:,:,1:3]=images
        film[:,:,3:]=torch.where(active,b[:,:,None],a[:,:,None])
    # Same instructions throughout each quartet. No future observation
    # reaches the model, including in the privileged position controls.
    for item in (text,film[:,:,:4],film[:,AT]):
        assert item.view(n//4,4,*item.shape[1:]).eq(item[::4,None]).all()
    world=start._replace(text=text,frames=film)
    return world,mask,checksum(*world,mask)


def infer(net,case,data):
    w,mask,proof=data
    state=net.initial(len(mask))
    drawn=[]
    exact=[]
    for t in range(w.text.size(1)):
        q=net.describe(w.text[:,t:t+1],w.frames[:,t:t+1])
        # Position only, no operation value or selected consequence.
        teach=t not in AT
        oracle=(case=="privileged" or case==("demo" if teach else "query"))
        intended=w.text[:,t][mask[:,t]]
        if oracle:
            q=q._replace(word=F.normalize(spelling(intended),dim=-1)[:,None])
        if not teach:
            a=net.answer(q,state)
            assert not q.write.any()
            drawn.append(a.logits[:,0].argmax(-1))
        if not teach or t in (0,1,9,10):
            exact.append((decode(q.word[:,0])==intended).all(1))
        if q.write.any():
            assert q.write.all()
            state=torch.cat((net.row(q),state[:,:-1]),1)
    return dict(proof=proof,choice=flatten(torch.stack(drawn,1)),literal=flatten(torch.stack(exact,1)))


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cases={(s,k):alter(s,k) for s in SALT for k in CONDITIONS}
    for tag in TAGS:
        net=trained(tag)
        panels={f"{s}_{k}":infer(net,k,v) for (s,k),v in cases.items()}
        store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,panels=panels,
              model=load(OUT/"R3MEP"/(tag+"_fit.json"))["model"]))
        print(tag,flush=True)


if __name__=="__main__":
    run()
