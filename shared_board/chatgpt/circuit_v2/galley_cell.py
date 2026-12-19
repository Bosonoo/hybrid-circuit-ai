"""One stateful, image-driven reply transition. No evaluator or simulator."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_cell import make
from book_train import assign,digest,setup
from keyway_cell import line,colour,lattice,symbols,Pen
from keywayr_cell import Surface


class GlyphPort:
    """Compile printable ASCII from the existing byte-pair alphabet once."""
    def __init__(self,file):
        data=json.loads(file.read_bytes())
        c=data["model"]
        assert c["type"]=="BPE" and not c["ignore_merges"] and len(c["vocab"])==4088
        assert data["pre_tokenizer"]==dict(type="ByteLevel",add_prefix_space=False,
                                             use_regex=True,trim_offsets=True)
        assert not data["normalizer"] and not data["added_tokens"]
        v=c["vocab"]
        visible={chr(i) if i!=32 else chr(288):i-32 for i in range(32,127)}
        self.single=np.array([v[ch]+8 for ch in visible],np.int32)
        self.links={(v[a]+8,v[b]+8):(i,v[a+b]+8) for i,(a,b) in enumerate(c["merges"])}
        self.output=[None]*4096
        for piece,j in v.items():
            if piece and all(ch in visible for ch in piece):
                self.output[8+j]=np.array([visible[ch] for ch in piece],np.int16)

    def encode(self,current):
        assert (current>=0).all() and (current<95).all()
        # ASC byte-level boundaries for the trained vocabulary. No rule
        # recognises requests, grammar, special names or expected answers.
        stream=bytes((current+32).astype(np.uint8))
        groups=re.findall(rb"'s|'t|'re|'ve|'m|'ll|'d| ?[a-zA-Z]+| ?[0-9]+| ?[^a-zA-Z0-9\s]+|\s+(?!\S)|\s+",stream)
        assert b"".join(groups)==stream
        encoded=[]
        for g in groups:
            ids=[int(self.single[j-32]) for j in g]
            while len(ids)>1:
                found=[(self.links[(i,j)][0],p,self.links[(i,j)][1]) for p,(i,j) in
                       enumerate(zip(ids,ids[1:])) if (i,j) in self.links]
                if not found:
                    break
                _,pos,k=min(found)
                ids[pos:pos+2]=[k]
            encoded.extend(ids)
        return encoded


class Live(NamedTuple):
    language:tuple
    pen:Pen
    settled:int
    opened:int
    pieces:int
    token:int
    prompt:np.ndarray
    issue:int


class Galley(Surface):
    def __init__(self,root,name):
        paths=list(root.glob("v2workspace*/"+name+".f32"))
        file,=paths
        meta=json.loads(file.with_suffix(".json").read_bytes())
        cfg=meta["plan"]["config"]
        last=meta["progress"][-1]
        assert last["kind"]=="finished" and digest(file)==last["sha256"]
        seed=cfg["seed"]
        assert name.endswith(str(seed))
        setup("cpu",seed)
        body="gru" if cfg["kind"]=="resgru" else "rc"
        super().__init__(root,body,seed,False,48)
        alphabet=root/"v2books"/"edition1"/"alphabet.json"
        assert digest(alphabet)==cfg["alphabet"]
        self.port=GlyphPort(alphabet)
        self.net=make(cfg["kind"],cfg["size"],False)
        assign(file,self.net)
        self.net.eval().requires_grad_(False)
        count=sum(x.numel() for x in self.net.parameters())
        assert count==cfg["count"]
        self.proof=dict(**self.proof,speech=last["sha256"],alphabet=cfg["alphabet"],
                        trained=count,update=last["through"],width=cfg["size"],kind=cfg["kind"],
                        joint=sha256((self.proof["net"]+last["sha256"]).encode()).hexdigest())

    def birth(self):
        return Live((),self.initial(),0,0,0,-1,np.empty(0,np.int16),0)

    def quiet(self,live,why):
        return np.zeros(3,np.float32),live._replace(issue=int(why))

    def receive(self,rgb,state):
        visible=line(self.w,rgb,68)
        places=lattice(rgb)
        if places is None or visible is None or len(visible)==0:
            return None
        caps=symbols(self.w,rgb,places)
        if caps is None:
            return None
        words=self.port.encode(visible)
        beginning=not state.language
        prompt=([0] if beginning else [])+[1,*words,3,2]
        if beginning:
            vals,s=self.net(torch.tensor([prompt]))
        else:
            s=state.language
            for code in prompt:
                vals,s=self.net(torch.tensor([[code]]),s)
        pen=self.initial()._replace(memory=state.pen.memory,place=places,keys=caps,phase=1)
        return Live(s,pen,0,1,0,int(vals[0,-1].argmax()),visible,0)

    def piece(self,state):
        k=state.token
        if state.pieces>=48:
            return state._replace(issue=21)
        if k==3:
            _,s=self.net(torch.tensor([[k]]),state.language)
            return state._replace(language=s,token=-1,issue=0 if len(state.pen.expected) else 22)
        ink=self.port.output[k] if 8<=k<=4095 else None
        if ink is None:
            return state._replace(issue=23)
        if len(ink)+len(state.pen.expected)>72:
            return state._replace(issue=24)
        code=np.concatenate((state.pen.expected,ink))
        pen=state.pen._replace(expected=code)
        return state._replace(pen=pen,pieces=state.pieces+1)

    def emit_next(self,state):
        # Consume the proposed word only after the physical echo.
        z,s=self.net(torch.tensor([[state.token]]),state.language)
        return self.piece(state._replace(language=s,token=int(z[0,-1].argmax())))

    @torch.inference_mode()
    def act(self,rgb,st):
        focus=colour(rgb)
        if st.issue:
            return self.quiet(st,st.issue)
        if focus<0:
            # Dark header and clear input surface separate visits. Terminal
            # withdrawal never becomes evidence for a new language contact.
            return self.quiet(st._replace(settled=1),0)
        if st.settled or not st.opened:
            if focus!=0:
                return self.quiet(st,25)
            now=self.receive(rgb,st)
            if now is None:
                return self.quiet(st,26)
            st=self.piece(now)
        else:
            p=st.pen
            last=p.index+1==len(p.expected)
            if st.token>=8 and last and (p.clock or (p.held and 0<=p.next_key<95)):
                echo=line(self.w,rgb,143)
                if echo is not None and np.array_equal(echo,p.expected):
                    st=self.emit_next(st)
        if st.issue:
            return self.quiet(st,st.issue)
        cmd,nxt=super().tick(rgb,st.pen)
        return cmd,st._replace(pen=nxt,issue=nxt.reject)
