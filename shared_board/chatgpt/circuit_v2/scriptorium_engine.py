"""SCRIPTORIUM. Cache a transition, never a reply. CPU controls the same sampling and stopping."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midstream_run import fingerprint
from scriptorium_cases import N

ENGINES=("graph","eager","cpu")
SAMPLE=18


def encode(tail):
    return torch.cat([z for u in tail for z in u],dim=1)


def layout(tail):
    assert all(z.ndim==2 and z.dtype==torch.float32 and len(z)==N for u in tail for z in u)
    return tuple(tuple(z.size(1) for z in u) for u in tail)


def expand(all_,widths):
    out=[]
    offset=0
    for part in widths:
        group=[]
        for w in part:
            group.append(all_[:,offset:offset+w].contiguous())
            offset+=w
        out.append(tuple(group))
    assert all_.size(1)==offset
    return tuple(out)


class Transition:
    """Replace a book_reply.Reader's net call in one isolated test process.

    The reader and sampling see full precision host tensors. Only a single
    transition is captured. Each tick loads ALL input, masks and live state
    afresh. No stateful cache can carry information between exam branches.
    """
    def __init__(self,net,engine,monitor):
        assert engine in ENGINES
        self.monitor=monitor
        self.calls=0
        self.engine=engine
        self.device="cpu" if engine=="cpu" else "cuda"
        self.net=net.eval().requires_grad_(False).to(self.device)
        self.initial=self.net.initial(N)
        self.widths=layout(self.initial)
        self.buf=encode(self.initial)
        self.word=torch.zeros(N,1,dtype=torch.long,device=self.device)
        self.graph=None
        if engine=="graph":
            self.capture()
        self.test=self.parity()

    def tick(self):
        x=self.word
        live=expand(self.buf,self.widths)
        y,after=self.net(x,live)
        return torch.cat((y[:,0],encode(after)),dim=1)

    def capture(self):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.tick()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.next=self.tick()

    def parity(self):
        # Arbitrary legal pieces, independent of any tests or answers.
        old=self.initial
        previous=encode(old)
        g=torch.Generator().manual_seed(459873)
        x=torch.randint(8,4096,(SAMPLE,N),generator=g)
        for ix,contact in ((0,0),(1,1),(5,3),(6,2),(10,3),(11,1),(14,3),(15,2)):
            x[ix].fill_(contact)
        x[9,::3]=0
        responses=[]
        for token in x:
            self.word.copy_(token[:,None])
            self.buf.copy_(previous)
            y,old=self.net(self.word,old)
            if self.graph is not None:
                self.graph.replay()
                out=self.next
            else:
                out=self.tick()
            reference=torch.cat((y[:,0],encode(old)),dim=1)
            assert torch.isfinite(reference).all() and torch.equal(out,reference)
            previous=out[:,4096:].clone()
            responses.append(out[:,:4096].argmax(1).cpu())
        return dict(exact=SAMPLE*N,active=int(previous.ne(0.).sum()),width=self.buf.shape[1],
              actions=fingerprint(((torch.stack(responses),),)),final=fingerprint(((previous.cpu(),),)))

    def __call__(self,tokens,previous=None):
        assert tokens.device.type=="cpu" and tokens.shape[0]==N and tokens.dtype==torch.long
        if previous is None:
            self.buf.copy_(encode(self.initial))
        else:
            assert self.widths==layout(previous)
            self.buf.copy_(encode(previous))
        scores=[]
        for t in tokens.unbind(1):
            self.calls+=1
            if self.calls%16==1:
                self.monitor(self.calls)
            self.word.copy_(t[:,None])
            if self.graph is None:
                out=self.tick()
            else:
                self.graph.replay()
                out=self.next
            scores.append(out[:,:4096].clone())
            self.buf.copy_(out[:,4096:])
        host=self.buf.cpu()
        if self.device=="cpu":
            host=host.clone()
        return torch.stack(scores,dim=1).cpu(),expand(host,self.widths)
