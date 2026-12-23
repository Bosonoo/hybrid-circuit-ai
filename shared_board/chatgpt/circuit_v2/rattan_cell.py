"""RATTAN. Use the ownership current inside the same continuous writer.

Every ordinary token is observed exactly once. The sensory table is a fixed
affine map for the leaky letter traces, not a table of words or answers.
"""
from pathlib import Path
import sys
import re
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wicker_cases import pulse,TRACES,WIDTH
from wicker_cell import R,D,DELAY,count
import wickerr_cell as field
import seafold_wire as w

ARMS=("linked","pooled","shuffled")
LINKS=2*R
LAYOUT=(R*R,R,R,1,R,DELAY*D,DELAY*R,R)
SENSOR=WIDTH+1
SIZE=SENSOR+sum(LAYOUT)+LINKS
assert SIZE==1562 and R==32 and D==48 and DELAY==3


def alphabet(h):
    import json
    p=h/"v2books/edition1/alphabet.json"
    assert w.digest(p)==w.ALPHABET
    raw=json.loads(p.read_text(encoding="utf8"))
    voc=raw["model"]["vocab"]
    assert set(voc.values())==set(range(4088))and raw["model"]["type"]=="BPE"
    assert raw["decoder"]["type"]=="ByteLevel"
    # Non-ASCII boundary symbols in this byte alphabet remain delimiters.
    chars=[""]*4096
    for k,i in voc.items():
        chars[i+8]=re.sub("[^A-Za-z]"," ",k).lower()
    assert all(re.fullmatch(" *[a-z]*",s)for s in chars)
    return chars


def constants(chars):
    table=np.zeros((4096,1+2*WIDTH),dtype=np.float32)
    for k,s in enumerate(chars):
        word=s.lstrip()
        begin=k<8 or len(word)!=len(s)or not word
        table[k,0]=float(begin)
        if word:
            if not begin:
                # In exact arithmetic these are the same leaky updates as
                # the individual letters in this observed piece.
                r=np.asarray(TRACES,dtype=np.float32)
                table[k,1:1+WIDTH]=np.repeat(r**len(word),26)
            table[k,1+WIDTH:]=pulse(word)
    return torch.from_numpy(table)


def scripts():
    return {n:w.digest(Path(__file__).with_name(n+".py"))for n in
            ("rattan_cell","wickerr_cell","wickerr_run","wickerr_cases","wicker_cell","wicker_cases","wicker_run")}


def load(h,i,arm):
    assert i in (1,2,3)and arm in ARMS
    label="pooled"if arm=="pooled"else "window"
    path=h/f"v2wickerr{i}"/("varied_"+label)
    fit=w.read(path/"fit.json")["proof"]
    exam=w.read(path/"exam.json")["proof"]
    assert exam==w.read(path/"replay.json")["proof"]
    assert exam["trained"]==w.digest(path/"fit.json")and fit["weight"]==w.digest(path/"model.pt")
    s=fit["settings"]
    code=scripts()
    for prefix,names in (("wicker_",s["scripts"]),("wickerr_",s["revision"])):
        assert len(names)==3 and all(code[prefix+k]==v for k,v in names.items())
    assert s==exam["config"]and s["wording"]=="varied"and s["treatment"]==label and s["seed"]==i
    region=field.make(i,label)
    region.load_state_dict(torch.load(path/"model.pt",map_location="cpu",weights_only=True),strict=True)
    assert w.flat(region)==fit["trained"]==exam["model"]
    del region.job,region.use
    assert count(region)==15559-36*(1+R)
    return region.requires_grad_(False).eval(),dict(study=exam["trained"],origin=exam["model"],
         region=w.flat(region),fields=count(region),coefficients=fit["weight"],alphabet=w.ALPHABET,
         relation=label,code=code,replay=w.digest(path/"replay.json"))


def read(region,m,q):
    return torch.cat(((q[:,None].bmm(m)[:,0]).tanh(),q.tanh()),-1)


def reduce(proposal):
    return .5*(proposal[:,:64]+proposal[:,64:])


class Contact(nn.Module):
    def __init__(self,region,table):
        super().__init__()
        self.region=region
        self.register_buffer("table",table)

    def initial(self,n):
        return self.table.new_zeros(n,SIZE)

    def forward(self,input_id,prev):
        assert input_id.shape==(len(prev),1)
        token=input_id[:,0]
        # Only the new region starts afresh on a new owner message.
        blank=(input_id==0)|(input_id==1)
        x=prev.masked_fill(blank,0.)
        spelling=x[:,:WIDTH]
        writing=x[:,WIDTH:SENSOR]
        state=x[:,SENSOR:SENSOR+sum(LAYOUT)]
        relation=x[:,-LINKS:]
        gate=writing+(input_id==1).float()
        observed=self.table.index_select(0,token)
        boundary=observed[:,:1]
        keep,new=observed[:,1:].chunk(2,-1)
        emit=boundary.bool() & (spelling.amax(-1,keepdim=True)>0.) & (writing>0.)
        next_word=(keep*spelling+new)*writing
        core=self.region
        m,a,b,n,r,y,p,q=state.split(LAYOUT,dim=1)
        parts=(m.view(-1,R,R),a,b,n,r,y.view(-1,DELAY,D),p.view(-1,DELAY,R),q)
        updates=core.step(parts,spelling,emit.float())
        shifted=torch.cat([z.flatten(1)for z in updates],1)
        nxt=torch.where(emit,shifted,state)
        # The end event commits the last word through the generic boundary.
        # Flush the remaining three pending keys without reading the reply.
        m,a,b,n,r,y,p,q=nxt.split(LAYOUT,dim=1)
        start=input_id==2
        pad=torch.nn.functional.pad(y,(0,D*DELAY))
        last=torch.stack([pad[:,j*D:(j+DELAY+1)*D]for j in range(DELAY)],1)
        query=q+(core.take(last).sigmoid()*p.view(-1,DELAY,R)).sum(1)
        matrix=core.joined(m.view(-1,R,R),a,b,n)
        evidence=torch.where(start,read(core,matrix,query),relation)
        return torch.cat((next_word,gate*(~start).float(),nxt,evidence),1)


class Writer(nn.Module):
    def __init__(self,writer,contact,interaction):
        super().__init__()
        self.writer=writer
        self.contact=contact
        self.interaction=interaction

    @property
    def intent(self):return self.writer.intent

    def initial(self,n):return ((self.contact.initial(n),),)+self.writer.initial(n)

    def evidence(self,tail):
        return tail[0][0][:,-LINKS:]

    def stage(self,tok,past):
        core=self.contact(tok,past[0][0])
        logits,state,_=self.writer.stage(tok,past[1:])
        return logits[:,0],((core,),)+state

    def read(self,raw,tok,state,donor=None):
        use=self.evidence(state)if donor is None else donor
        chosen=torch.cat((reduce(state[-1][-1]),use),1)
        return self.interaction.apply_to(raw,tok[:,0].eq(2),chosen)

    def forward(self,tok,past):
        scores,tail=self.stage(tok,past)
        return self.read(scores,tok,tail)[:,None],tail
