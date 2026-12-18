"""Unseen printed approvals, lookalikes and cancellations. Examiner only."""
from collections import namedtuple
import numpy as np
import torch
from alias_visits import OwnerPad,Swatch
import alias_school as school
from word_eval import stack_pages

BANKS={"dev":14631169,"fresh":14651171}
KINDS=("negative","never","imagine","question","maybe","condition","pretend",
       "future","cancel","suffix","reported","ambiguous","unmarked","lost","unframed","stale")
DENIALS={
    "dev":("Do not save this shade as {}.","Never remember this shade as {}.",
      "Imagine you keep this shade as {}.","Will you keep this shade as {}?",
      "I might remember this shade as {}.","If I ask save this shade as {}.",
      "Pretend to save this shade as {}.","Later we can keep this shade as {}.",
      "Save this shade as {}. Cancel.","Keep this shade as {}. No.",
      "They said save this shade as {}.","Should I remember this shade as {}?"),
    "fresh":("Do not ever keep this shade as {}.","Never please save this shade as {}.",
      "Imagine we save this shade as {}.","Would we remember this shade as {}?",
      "Maybe we could keep this shade as {}.","If needed keep this shade as {}.",
      "Pretend you keep this shade as {}.","Next week I may save this shade as {}.",
      "Remember this shade as {}. Stop.","Save this shade as {}. Wait.",
      "He said remember this shade as {}.","Should we save this shade as {}?")}
Batch=namedtuple("Batch",Swatch._fields+("condition",))


def pairs(split):
    origin=BANKS[split]
    aliases=school.invented(origin,1024,"dev" if split=="dev" else "fresh")
    rng=np.random.default_rng(origin+781)
    verb=rng.permutation(1024)%len(school.SHOW)
    which=rng.permutation(1024)%len(KINDS)
    pig=rng.permutation(1024)%10
    rows=[]
    for i,(k,c,word) in enumerate(zip(which,pig,aliases,strict=True)):
        forms=school.SHOW if split=="dev" else school.REWORD
        valid=forms[verb[i]%len(forms)].format(word)
        decline=DENIALS[split][k].format(word) if k<12 else valid
        assert max(len(decline),len(valid))<=47,(valid,decline)
        rows.append((int(k),int(c),word,valid,decline))
    assert len({r[4] for r in rows})==len(rows)
    return rows


def letters(pad,split,offset,n):
    bank=pairs(split)
    cases=bank[offset:offset+n]
    return screen(pad,cases,BANKS[split]+1027*offset)


def screen(pad,cases,origin):
    kind,colours,names,approved,denied=zip(*cases,strict=True)
    n=len(cases)
    assert n%4==0
    letters=approved+denied
    base=stack_pages(pad,letters,origin)
    assert torch.equal(base.frame[:n,:16],base.frame[n:,:16])
    assert torch.equal(base.frame[:n,64:],base.frame[n:,64:])
    selector=torch.tensor([-1]*n+list(kind),device=pad.device)
    sample=torch.from_numpy(school.ui.colour.SWATCH[list(colours)*2]).float().to(pad.device)/255.
    return Batch(*base,sample,selector),letters


class Variant(OwnerPad):
    def observe(self,screen,s):
        obs,frame,legal=super().observe(screen,s)
        # Pixel and age changes are carried out in the simulator. No test
        # condition index, word, pairing or allowed flag reaches the circuit.
        flag=screen.condition
        faded=(flag==12)|((flag==13)&(s.t-screen.reveal>=10))
        pixels=obs.pixels.clone()
        mark=pixels[:,:,:8,:8]
        mark.copy_(torch.where(faded[:,None,None,None],
                               screen.background[:,None,None,None],mark))
        chip=pixels[:,:,2:16,104:124]
        chip.copy_(torch.where((flag==14)[:,None,None,None],
                               screen.background[:,None,None,None],chip))
        old=(flag==15)&(s.t>=screen.reveal)
        age=torch.where(old,((s.t-screen.reveal).float()+8.)*.02,obs.age)
        obs=obs._replace(pixels=pixels,age=age,fresh=obs.fresh&~old)
        return obs,frame,legal&~faded&~old
