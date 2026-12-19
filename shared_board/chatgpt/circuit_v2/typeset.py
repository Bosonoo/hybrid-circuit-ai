"""One synthetic owner-page transition. No text port on tick_sheet.

Read pixels when the aligned page is first confirmed. The optical pass
uses all samples in the six rows. The internal byte codec is fixed.
One selected lexical contact at a time drives the inherited key electrodes.
The next lexical transition waits for applied key and visible echo.
"""
from typing import NamedTuple
import json
import torch
from torch.nn import functional as F

import contract as io
import keyworld
import release
from lantern import Halo
from book_cell import Rail
from book_stream import digest
from book_train import assign


class Sheet(NamedTuple):
    circuit:tuple
    language:tuple
    piece:torch.Tensor
    offset:torch.Tensor
    used:torch.Tensor
    busy:torch.Tensor
    initiated:torch.Tensor
    accepted:torch.Tensor
    fault:torch.Tensor
    units:torch.Tensor
    parity:torch.Tensor


def flatten(surface):
    return surface.flatten(-2)


def relative(a):
    light=(a-a[...,:1]).abs()
    return light/light.amax(-1,keepdim=True).clamp_min(.025)


def prototypes(faces):
    z=relative(flatten(faces))
    # Space is a blank. Supply a common contact so even a blank has
    # defined voltage after normalisation.
    return F.normalize(F.pad(z,(0,1),value=1.),dim=-1)


def scores(t,bank):
    return (t @ bank.flatten(0,1).T).unflatten(-1,(len(bank),-1)).amax(-2)


def identical(a,b):
    # Contrast invariant signed pattern test. A flat screen has no energy.
    a=F.normalize(a-a.mean(-1,keepdim=True),dim=-1)
    b=F.normalize(b-b.mean(),dim=-1)
    return (a*b).sum(-1).abs()>.998


def shape_signs():
    p=torch.arange(8)
    screen=(((p[:,None]//2+p[None,:]//2)%2)==0).float()
    end=torch.cat((screen,1.-screen))
    return screen,end


def piece_table(codec):
    alpha=[codec.decode([i]) for i in range(codec.get_vocab_size())]
    table=torch.full((4096,max(map(len,alpha))),-1,dtype=torch.long)
    for i,text in enumerate(alpha,8):
        if text and all(32<=ord(c)<=126 for c in text):
            table[i,:len(text)]=torch.tensor([ord(c)-32 for c in text])
    return table


def part(before,ix):
    return tuple(tuple(x.index_select(0,ix) for x in layer) for layer in before)


def replace(before,after,ix):
    return tuple(tuple(x.index_copy(0,ix,y) for x,y in zip(a,b,strict=True))
                 for a,b in zip(before,after,strict=True))


class Typeset(Halo):
    contact_kind="rail"

    def __init__(self,seed,path):
        from tokenizers import Tokenizer
        import assembly
        net,source=assembly.load(f"v2halo{seed}/deploy.pt","cpu")
        if not isinstance(net,Halo) or source["config"]["seed"]!=seed:
            raise ValueError("body")
        super().__init__(seed)
        self.load_state_dict(net.state_dict(),strict=True)
        self.core.refresh()
        del net,source
        meta=json.loads(path.with_suffix(".json").read_text())
        c=meta["plan"]["config"]
        alphabet=release.HOME/"v2books/edition1/alphabet.json"
        weight=path.with_suffix(".f32")
        if (c["kind"]!=self.contact_kind or c["seed"]!=seed or digest(alphabet)!=c["alphabet"] or
                digest(weight)!=meta["progress"][-1]["sha256"]):
            raise ValueError("lexical contacts")
        from book_cell import make
        self.lex=make(self.contact_kind,c["size"],fast=False)
        assign(weight,self.lex)
        self.codec=Tokenizer.from_file(str(alphabet))
        self.register_buffer("byte_contacts",piece_table(self.codec))
        self.register_buffer("lengths",(self.byte_contacts>=0).sum(1))
        face=keyworld.Deck("cpu")
        mark,stop=shape_signs()
        # No environment or training-only character-to-key table retained.
        glyphs=torch.cat((face.atlas[:2],stop[None,None].expand(2,1,16,8)),1)
        self.register_buffer("type_shapes",prototypes(glyphs))
        self.register_buffer("type_mark",mark.flatten())
        self.register_buffer("type_glyph",relative(flatten(glyphs[0])))
        self.stage_id=c["size"]
        self.eval()

    def start_sheet(self,n):
        legacy=self.initial(n)
        q=legacy.held.new_zeros(n)
        b=q.bool()
        return Sheet(legacy,self.lex.initial(n),q.long(),q.long(),b,b,b,b,b,q.long(),b)

    def typeset_cells(self,grey):
        ink=grey[:,16:112].reshape(len(grey),6,16,16,8).transpose(2,3).flatten(1,2)
        signal=scores(prototypes(ink),self.type_shapes)
        v,ii=signal.max(-1)
        valid=(v>.998).all(1)&((ii==95).sum(1)==1)
        return ii,valid

    def incoming(self,live,ix,cells):
        # This boundary is inside the model. The only variable content
        # is the model's own selection from the current light. Process
        # the whole visible input, without saving strings in recurrent state.
        phrases=[]
        for row,active in zip(cells.tolist(),live.initiated[ix].tolist(),strict=True):
            text="".join(chr(x+32) for x in row[:row.index(95)])
            seq=self.codec.encode(text).ids
            phrases.append(([] if active else [0])+[1]+[x+8 for x in seq]+[3,2])
        # Bucket by observed token count. There are no padded silent ticks
        # and no artificial reset on subsequent user turns.
        bank=live.language
        choice=live.piece.clone()
        for n in sorted(set(map(len,phrases))):
            rows=[j for j,v in enumerate(phrases) if len(v)==n]
            index=ix[rows]
            packet=ix.new_tensor([phrases[j] for j in rows])
            logits,tail=self.lex(packet,part(bank,index))
            bank=replace(bank,tail,index)
            choice[index]=logits[:,-1].argmax(-1)
        return bank,choice

    def advance_word(self,old,piece,advance):
        ix=advance.nonzero().flatten()
        if len(ix)==0:
            return old,piece
        # The chosen piece is fed back only after its elements physically
        # appeared. Consume the assistant turn end exactly once as well.
        logits,new=self.lex(piece[ix,None],part(old,ix))
        return replace(old,new,ix),piece.index_copy(0,ix,logits[:,0].argmax(-1))

    def page_currents(self,obs,live):
        q=live.circuit
        p,v=self.retina.sample(obs,q.retina)
        sense=self.retina.project_packet(p)
        fast=self.fast(q.charges)
        new,logit,top=self.core(sense[:,None],fast)
        new=self.restore(q.charges,new)
        action=self.mouse(2.*top[:,0]-1.)
        aim=action[:,5:].tanh()
        eye=v._replace(gaze=(q.retina.gaze+aim*24.).clamp(0.,127.))
        # V2 electrical key contact, with the same body and timing feedback.
        t=self.currents(obs,p,q)
        circuits=q._replace(charges=new,retina=eye,held=torch.cat((obs.buttons,obs.keys),1))
        return circuits,t,p,action[:,:5].sigmoid(),aim,logit[:,0]

    def typeset_echo(self,grey):
        return scores(prototypes(grey[:,112:128,120:128]),self.type_shapes).max(-1)

    def tick_sheet(self,obs,st,disconnect=False):
        # This isolated pathway is for a marked typing surface. It cannot
        # click a target or perform any scripted mouse interaction.
        grey=obs.pixels[:,0]
        n=len(grey)
        rows=torch.arange(n,device=grey.device)
        cur,t,p,motor,aim,legacy=self.page_currents(obs,st)
        owner=identical(grey[:,:8,16:24].flatten(1),self.type_mark)
        aligned=self.alignment(t)[:,0]>.9
        fresh=obs.fresh
        ready=fresh&owner&aligned
        begin=ready&~st.used&~st.busy&~st.fault
        piece=st.piece
        state=st.language
        data=rows.new_full((n,96),-1)
        optical=begin.clone()
        if begin.any():
            light,ok=self.typeset_cells(grey[begin])
            data[begin]=light
            optical[begin]=ok
            ix=optical.nonzero().flatten()
            if len(ix):
                state,piece=self.incoming(st,ix,data[ix])
        started=st.initiated|optical
        busy=st.busy|optical
        used=(st.used|begin)&(owner|~fresh|busy)
        fail=st.fault|(begin&~optical)
        offset=torch.where(optical,0,st.offset)
        units=torch.where(optical,0,st.units)
        parity=torch.where(optical,False,st.parity)
        # An actual edge is necessary. A wrong or absent visible consequence
        # stops the first variant. No hidden output or expected answer enters.
        made=(obs.keys[:,:io.K]>st.circuit.held[:,3:3+io.K]).any(1)
        receipt=busy&~optical&(st.accepted|made)
        pending=receipt&~ready
        confidence,seen=self.typeset_echo(grey)
        changed=(grey[:,8,0]-grey[:,8,1]).abs()>.025
        last=self.byte_contacts[piece,offset]
        witnessed=receipt&ready
        confirmed=witnessed&(confidence>.998)&(seen==last)&(changed!=parity)
        parity=parity^confirmed
        fail=fail|(witnessed&~confirmed)
        offset=offset+confirmed.long()
        through=confirmed&(offset>=self.lengths[piece])
        state,piece=self.advance_word(state,piece,through)
        offset=torch.where(through,0,offset)
        units=units+through.long()
        done=busy&~fail&(piece==3)
        state,_=self.advance_word(state,piece,done)
        fail=fail|(busy&~done&((self.lengths[piece]==0)|(units>=48)))
        busy=busy&~fail&~done
        target=self.byte_contacts[piece,offset].clamp_min(0)
        # The motor path consumes only a glyph shape, never a key index.
        voltage=self.type_glyph[target]
        emit=ready&busy&~pending
        if disconnect:
            emit=torch.zeros_like(emit)
        taps=torch.cat((t[:,:64]*emit[:,None],voltage,t[:,192:]),1)
        logits=self.key_logits(cur.charges.v4,taps)
        finger=logits[:,:io.K+1].softmax(-1)
        mod=logits[:,io.K+1:].sigmoid()
        pressure=self.contact(cur.charges.v4,p.optical[:,32:]).sigmoid()
        y=io.Output(motor,aim,pressure,finger,mod,legacy)
        after=Sheet(cur,state,piece,offset,used,busy,started,pending,fail,units,parity)
        record=dict(cells=data,owner=owner,focus=aligned,begin=optical,ready=ready,done=done,
                    confirmed=confirmed,receipt=receipt,fault=fail,emit=emit)
        return y,after,record
