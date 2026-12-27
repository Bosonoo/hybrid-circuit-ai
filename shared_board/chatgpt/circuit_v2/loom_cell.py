"""LOOM. End-of-line association contacts inside the OPEN writer. No decoder search."""
from pathlib import Path
import sys, re, math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.nn import functional as F

ADDR=64
BITS=32
COUNT=6
VALUE=ADDR+BITS*COUNT
BODY=32
META=7
WINDOW=6
VOCAB=4096
BOUND=52
HIDDEN=32
FEATURE=BODY+META
VARIANTS=("joint","pool")
MODES=("writer","normal","single","double","zero","sham","exchange")


class Surface:
    """Canonical spelling of alphabetic runs from the CURRENT owner message only.

    Tables may be cached across practice episodes. The transition gets numerical
    currents for individual words in one completed message, without word IDs,
    labels for visible roles, or the spellings of any alternative answers.
    """
    def __init__(self,embedding,encode,cache=False):
        self.ids=encode
        self.mem={}if cache else None
        weight=embedding.detach().float().cpu().clone()
        assert weight.shape==(VOCAB,640)
        self.body=F.normalize(weight[:,:BODY],dim=1)*math.sqrt(BODY)
        # A raw sign cut of this embedding aliases different symbols. Preserve
        # the twelve lexical identity bits and add fixed, distributed contacts.
        # Same algebra for every entry, including previously unseen words.
        g=torch.Generator().manual_seed(321147)
        bits=torch.arange(VOCAB)[:,None].bitwise_right_shift(torch.arange(12)).bitwise_and(1)
        def fixed(n):return torch.randint(2,(VOCAB,n),generator=g)
        self.key=fixed(ADDR).float()*2.-1.
        self.book=torch.cat((bits,fixed(BITS-12)),1).float()*2.-1.
        assert all(torch.unique(v,dim=0).size(0)==VOCAB for v in (self.key,self.book))

    def word(self,word):
        if self.mem is not None and word in self.mem:return self.mem[word]
        pieces=list(self.ids(word))
        ix=torch.tensor(pieces)
        body=self.body[ix].sum(0)/math.sqrt(len(pieces))
        header=torch.stack([torch.roll(self.key[k],11*i)for i,k in enumerate(pieces)]).prod(dim=0)
        code=self.book.new_zeros(COUNT,BITS)
        y=(*pieces,3)[:COUNT]
        code[:len(y)]=self.book[list(y)]
        value=torch.cat((body,header,code.flatten()))
        if self.mem is not None:self.mem[word]=value
        return value

    @staticmethod
    def parse(text):
        units=list(re.finditer(r"[A-Za-z]+",text))
        if not 1<=len(units)<=BOUND:raise ValueError("line beyond LOOM view")
        return [(u.group(),(float(u.group()[0].isupper()),min(len(u.group()),16)/16,
                    float(i==0 or text[:u.start()].rstrip().endswith((".","!","?"))),
                    float(i==len(units)-1),
                    float(text[u.end():u.end()+1] in (".","!")),
                    float(text[u.end():u.end()+1]=="?"),float(text[u.end():u.end()+1]==",")))
                 for i,u in enumerate(units)]

    def lines(self,strings,width=None):
        parsed=[self.parse(x)for x in strings]
        n=len(parsed)
        sites=max(len(u)for u in parsed) if width is None else width
        assert 1<=sites<=BOUND and all(len(u)<=sites for u in parsed)
        zero=torch.zeros(BODY+VALUE)
        pad=(0.,)*META
        vecs=[]; info=[]
        for row in parsed:
            vecs.extend(self.word(w)for w,t in row)
            info.extend(t for w,t in row)
            vecs.extend([zero]*(sites-len(row)))
            info.extend([pad]*(sites-len(row)))
        allwords=torch.stack(vecs).view(n,sites,-1)
        bits=torch.tensor(info).view(n,sites,META)
        live=bits[:,:,1]>0.
        return torch.cat((allwords[:,:,:BODY],bits),-1),allwords[:,:,BODY:].contiguous(),live

    def desired(self,words):
        targets=[]
        for a in words:
            ids=(*self.ids(a),3) if a else (3,)
            assert len(ids)<=COUNT
            targets.append((*ids,*([-100]*(COUNT-len(ids)))))
        return torch.tensor(targets)


class Floor(nn.Module):
    """One learned local rule for all word pairs, left and right, within six sites."""
    def __init__(self,kind,book):
        super().__init__()
        assert kind in VARIANTS
        self.kind=kind
        self.register_buffer("spelling",book.detach().clone(),persistent=False)
        self.window=nn.Linear(FEATURE*5,HIDDEN)
        self.mix=nn.Linear(HIDDEN,HIDDEN)
        self.offer=nn.Linear(HIDDEN,2*WINDOW)
        self.accept=nn.Linear(HIDDEN,2*WINDOW)
        self.source=nn.Linear(HIDDEN,12)
        self.target=nn.Linear(HIDDEN,12)
        self.saline=nn.Linear(HIDDEN,2)
        self.question=nn.Linear(HIDDEN*3,HIDDEN)
        self.route=nn.Linear(HIDDEN,4)
        offsets=torch.arange(BOUND)
        gap=offsets[None,:]-offsets[:,None]
        mask=(gap.abs()<=WINDOW)&gap.ne(0)
        self.register_buffer("distance",torch.where(mask,(gap+WINDOW)-(gap>0).long(),0),persistent=False)
        self.register_buffer("allow",mask,persistent=False)

    def initial(self,n):
        return self.spelling.new_zeros((n,ADDR,VALUE))

    def activity(self,seen):
        x,values,valid=seen
        b,t,_=x.shape
        windows=F.pad(x,(0,0,2,2)).unfold(1,5,1).flatten(2)
        local=self.window(windows).tanh()
        v=local+self.mix(local).tanh()
        controls=self.saline(v)
        weight=controls[:,:,0].masked_fill(~valid,-1.e4).softmax(1)
        look=(weight.unsqueeze(1)@v).squeeze(1)
        drive=torch.cat((look,(v*valid[:,:,None]).sum(1)/valid.sum(1,True).float(),
                         v.masked_fill(~valid[:,:,None],-1.e4).amax(1)),1)
        choose=self.route(self.question(drive).tanh())
        addr=values[:,:,:ADDR]/math.sqrt(ADDR)
        query=F.normalize((weight.unsqueeze(1)@addr).squeeze(1),dim=1,eps=1.e-5)
        # Relative position is shared across all lines. No graph is supplied.
        d=self.distance[:t,:t].expand(b,t,t)
        edge=self.offer(v).gather(2,d)+self.accept(v).gather(2,d).transpose(1,2)
        edge=edge+self.source(v)@self.target(v).transpose(1,2)/math.sqrt(12)
        mask=self.allow[:t,:t]&valid[:,None,:]&valid[:,:,None]
        logits=torch.cat((edge.masked_fill(~mask,-1.e4),controls[:,:,1:2]),2)
        prob=logits.softmax(2)[:,:,:t]
        return addr,prob,query,choose

    def deposit(self,addr,prob,values):
        updated=prob@values
        if self.kind=="pool":
            # Same weighted word evidence, broken correspondence with its source.
            use=prob.sum(2,keepdim=True)
            total=use.sum(1,keepdim=True).clamp_min(1.e-6)
            updated=(use/total)*updated.sum(1,keepdim=True)
        return addr.transpose(1,2)@updated

    def return_signal(self,memory,query,mode):
        a=(query[:,None,:]@memory).squeeze(1)
        q=F.normalize(a[:,:ADDR],dim=-1,eps=1.e-4)
        b=(q[:,None,:]@memory).squeeze(1)
        mix=mode[:,3:].sigmoid()
        signs=torch.stack((a,b),1)[:,:,ADDR:].reshape(-1,2,COUNT,BITS)
        proposal=signs[:,0]+mix[:,:,None]*(signs[:,1]-signs[:,0])
        return proposal,signs

    def forward(self,old,seen,variant="normal"):
        addr,prob,query,mode=self.activity(seen)
        # Keep the pre-write view available for this question. No future token
        # or acknowledgement can change its result. Every owner turn advances.
        incoming=self.deposit(addr,prob,seen[1])
        memory=(old+incoming).clamp(-1.,1.)
        chosen=old
        if variant=="zero":chosen=torch.zeros_like(old)
        if variant=="sham":chosen=old.clone()
        if variant=="exchange":
            assert len(old)%4==0
            chosen=old[torch.arange(len(old),device=old.device)^2]
        proposal,tracks=self.return_signal(chosen,query,mode)
        if variant=="single":proposal=tracks[:,0]
        if variant=="double":proposal=tracks[:,1]
        return memory,mode,proposal,query

    def spell(self,v):
        # Dense voltage across the entire 4096-piece lexical interface.
        return F.linear(F.normalize(v,dim=-1,eps=.05),self.spelling)*(18./math.sqrt(BITS))

    def propose(self,usual,mode,trace,offset,variant="normal"):
        if variant=="writer":return usual
        # Bounded competition with a small neutral band. No externally chosen answer.
        weights=mode[:,:3].softmax(-1)
        weights=(weights-.02).clamp_min(0.)
        weights=weights/weights.sum(1,keepdim=True)
        quiet=torch.zeros_like(usual)
        quiet[:,3]=18.
        line=usual if offset>=COUNT else self.spell(trace[:,offset])
        return weights[:,:1]*usual+weights[:,1:2]*quiet+weights[:,2:]*line
