"""One recurrent language state with competition before changing a fast weight.

The transient trace holds signals from 48 contacts of the ongoing speaker.
A settled exposure writes four rows ONCE at a speaker boundary. The read
contacts add currents before the final alphabet decision. No role labels
or transcript are used in the tick. An unmodified model is a control.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from book_cell import norm,VOCAB
from typecase_cell import last_voltage

N=48
H=64
ATTR=6
LIGHT=2*H+ATTR
WORDS=4
P=12
C=128
STATE=WORDS*P*C
WIDTH=LIGHT+C
TYPES=("single","settle","shown","paired")
SEED=879551
LIMIT=.65
POWER=48.


def alphabet_taps(codec):
    # Fixed shape contacts. The table has no identities for names, roles,
    # actions, syntax classes, instructions or objects.
    values=[]
    for i in range(VOCAB):
        s="" if i<8 else codec.decode([i-8])
        w=s.lstrip(" ")
        values.append([int(bool(w) and w.isalpha()),int(s.startswith(" ")),
                       int(w[:1].isupper()),int("?" in w),int(w.isdigit()),int(bool(s))])
    g=torch.Generator().manual_seed(SEED)
    wave=torch.randint(2,(VOCAB,C),generator=g).float()*2.-1.
    wave[:3].zero_()
    wave[4:8].zero_()
    return torch.tensor(values).float(),wave


def sensory(body,shape,code,tokens,v):
    light=norm(body.embedding(tokens))[...,:H]
    return torch.cat((light,norm(v)[...,:H],shape[tokens],code[tokens]),-1)


def patches(frame,stop):
    """A local receptive field for each possible start, through its boundary.
    Returned word patterns are temporary currents and are never retained as tokens.
    """
    present,space=frame[...,2*H:2*H+2].unbind(-1)
    previous=F.pad(present[:,:-1],(1,0))
    head=present*(1.-previous*(1.-space))
    tail=present-head
    # A continuation not preceded by a word on this trace begins a new word.
    run=F.pad(tail,(0,P)).unfold(1,P,1)[:,1:]
    length=1+run.cumprod(-1).sum(-1).long()
    start=head.bool()&(length<P)
    code=frame[...,LIGHT:]
    span=F.pad(code,(0,0,0,P-1)).unfold(1,P,1).transpose(-1,-2)
    age=torch.arange(P,device=code.device)
    inside=age[None,None,:]<length[:,:,None]
    end=age[None,None,:]==length[:,:,None]
    waves=span*inside[...,None]+end[...,None]*stop
    return start,length,waves.flatten(2)


def aim(raw,start,feedback):
    # A shunt preserves the old row. Each proposed contact competes for each
    # row. The recurrent lateral path discourages the same proposal winning
    # every row. Four equal operations in the zero-feedback arm.
    original=raw.masked_fill(~start[:,None],-1.e4)
    delayed=torch.zeros_like(original)
    for _ in range(4):
        score=original+float(feedback)*1.6*delayed
        g=F.pad(score,(0,1)).softmax(-1)
        vote=g[:,:,:-1]
        delayed=2.*vote-vote.sum(dim=1,keepdim=True)
    return vote,g[:,:,-1:]


def integrate(old,vote,keep,patterns):
    # Convex update. Constant memory load even when all words are unknown.
    return old*keep+torch.bmm(vote,patterns)


class Binder(nn.Module):
    """There is no row reserved for a particular attribute."""
    def __init__(self,kind):
        super().__init__()
        assert kind in TYPES
        self.kind=kind
        self.cut=False
        self.light=nn.Linear(LIGHT,48)
        self.place=nn.Linear(8*48,80)
        self.write=nn.Linear(80,WORDS)
        self.question=nn.Linear(2*48+H,80)
        self.read=nn.Linear(80,WORDS+1)
        nn.init.constant_(self.write.bias,-2.)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)

    def proposal(self,frame,final,features):
        start,length,pattern=features
        # Nothing beyond the currently finished turn enters this computation.
        x=frame[...,:LIGHT]
        valid=x[...,-1:]
        light=torch.tanh(self.light(x))*valid
        mean=light.sum(1)/valid.sum(1).clamp_min(1.)
        padded=F.pad(light,(0,0,3,P+2))
        ids=torch.arange(N,device=x.device)[None,:]
        batch=torch.arange(len(x),device=x.device)[:,None]
        first=padded[:,3:3+N]
        end=(ids+3+length).clamp_max(padded.size(1)-3)
        parts=(padded[:,:N],padded[:,1:1+N],padded[:,2:2+N],first,
               padded[batch,end],padded[batch,end+1],padded[batch,end+2],
               mean[:,None].expand_as(first))
        local=F.silu(self.place(torch.cat(parts,-1)))
        drive=self.write(local).transpose(1,2)
        v,k=aim(drive,start,self.kind in ("settle","paired") and not self.cut)
        last=light[:,-1]
        address=self.read(F.silu(self.question(torch.cat((mean,last,final),-1))))
        return v,k,address.softmax(-1)

    def commit(self,frame,final,old,stop):
        data=patches(frame,stop)
        vote,keep,read=self.proposal(frame,final,data)
        return integrate(old,vote,keep,data[-1]),read

    @staticmethod
    def outlet(read,store):
        # Conductances below threshold cannot override the older response.
        # No special treatment for name, job or object. No content whitelist.
        association=torch.bmm(read[:,:WORDS,None].transpose(1,2),store).reshape(-1,P,C)
        level=(read[:,:WORDS].amax(-1)>=LIMIT).float()
        return association*level[:,None,None]


class Weft(nn.Module):
    def __init__(self,body,binder,codec):
        super().__init__()
        self.body=body
        self.binder=binder
        self.d=body.d
        self.off=False
        shape,code=alphabet_taps(codec)
        self.register_buffer("shape",shape,persistent=False)
        self.register_buffer("code",code,persistent=False)

    def initial(self,n):
        z=self.body.embedding.weight.new_zeros
        return self.body.initial(n)+((z(n,N*WIDTH),z(n,STATE),z(n,WORDS+1),z(n,1),z(n,1)),)

    def forward(self,tokens,previous=None,current=None):
        assert current is None and tokens.ndim==2
        n,t=tokens.shape
        if previous is None:
            previous=self.initial(n)
        v,tail=last_voltage(self.body,tokens,previous[:-1])
        base=F.linear(v,self.body.embedding.weight)
        contact=sensory(self.body,self.shape,self.code,tokens,v)
        hot,bank,read,who,age=previous[-1]
        bank=bank.reshape(n,WORDS,P*C)
        hot=hot.reshape(n,N,WIDTH)
        changes=[]
        for j in range(t):
            mark=tokens[:,j:j+1]
            first=mark==0
            user=mark==1
            begin=mark==2
            boundary=mark==3
            dep=(who==1)&(mark>=8)
            end=(who==1)&boundary
            # Reset, ordinary user, assistant, end and other sensory contacts.
            bank=bank.masked_fill(first[:,:,None],0.)
            read=read.masked_fill(first|user,0.)
            hot=hot.masked_fill((first|user)[:,:,None],0.)
            pushed=torch.cat((hot[:,1:],contact[:,j:j+1]),1)
            hot=torch.where(dep[:,:,None],pushed,hot)
            if bool(end.any()):
                altered,key=self.binder.commit(hot,norm(v[:,j])[:,:H],bank,self.code[3])
                bank=torch.where(end[:,:,None],altered,bank)
                read=torch.where(end,key,read)
                hot=hot.masked_fill(end[:,:,None],0.)
            who=torch.where(mark<=3,user.float()+begin.float()*2.,who)
            age=torch.where((who!=2)|begin,0.,age+1.).clamp_max(P)
            emit=(who==2)&(age<P)
            extra=base.new_zeros(n,C)
            if bool(emit.any()) and not self.off:
                selected=self.binder.outlet(read,bank)
                extra=selected[torch.arange(n,device=age.device),age.long().clamp_max(P-1).flatten()]
                extra=extra*emit.float()
            changes.append(extra)
        extra=F.linear(torch.stack(changes,1),self.code)*(POWER/C)
        ending=(hot.flatten(1),bank.flatten(1),read,who,age)
        return base+extra,tail+(ending,)
