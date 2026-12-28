"""STREETCAR. One numerical author state and the calibrated simulator hand. No OS I/O."""
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import townhall_cell as core
from townhall_cell import torch,verified,routed
from reed_cell import Actor as Sender,RCHand,Speech,Live
from galley_cell import GlyphPort
from brocade_chat import DesktopFree
from tailgate_fit import Gate
import bookcloth_cell as cell
from sparekey_live import Talk
from workorder_train import fingerprint

FORMAT="STREETCAR1"
WORDS=52733417
OPTICS=24510
HAND=8532
COUNT=WORDS+OPTICS+HAND


class Console(Talk):
    """Direct control. Never called during the pixel visit."""
    reply=DesktopFree.reply


class Actor(Sender):
    def hear(self,w,text):
        old=w.speech
        net=self.author.net
        prefix=([0]if old is None else [])+[1,*self.author.lex.ids(text),3]
        self.clock.current.zero_()
        features=self.author.surface.lines([text])
        raw,body=self.clock.advance([prefix],None if old is None else old.body)
        bank=net.floor.initial(1)if old is None else old.bank
        prior=cell.empty(bank)if old is None else old.subject
        new,(signal,mode),_,kept,prime,_,_,details=self.author.signals(
            net,net.threader,bank,features,prior)
        assert kept.shape==(1,224)and kept.isfinite().all()and new.abs().max()<=1.0001
        assert torch.isfinite(mode).all()
        drive=self.author.drive(signal,features,details)
        a=self.advance(Speech(body,new,signal,mode,drive,raw,self.clock.v,body.new_zeros(1,15),kept,3),2)
        pen=self.hand.initial()._replace(memory=w.pen.memory,phase=1)
        return self.preview(Live(w.impression,a,pen,-1,0,0,0,0,0,0),prime)


@torch.no_grad()
def unpack(doc):
    assert set(doc)=={"format","writer","lens","hand","identity"}and doc["format"]==FORMAT
    header=doc["identity"]
    reader=doc["writer"]
    assert reader["seed"]==header["seed"]
    net,lex,surface=core.unpack(reader)
    net.threader.vote.arm="guide"
    gate=Gate("last")
    gate.load_state_dict(net.switchplate.state_dict(),strict=True)
    net["switchplate"]=gate.eval().requires_grad_(False)
    assert not any(x.requires_grad for x in net.parameters())
    assert fingerprint(net.state_dict())==header["model"]
    assert fingerprint(doc["hand"])==header["hand"]and fingerprint(doc["lens"])==header["lens"]
    assert sum(u.numel()for u in net.parameters())==WORDS and doc["lens"].numel()==OPTICS
    assert header["count"]==COUNT and header["motor"]==HAND
    port=GlyphPort(SimpleNamespace(read_bytes=lambda:reader["alphabet"].encode("utf8")))
    speaker=Console(core.speaker((net,lex,surface)),"both")
    assert speaker.clock.buf.shape==(1,28357)
    return Actor(speaker,RCHand(doc["hand"],doc["lens"]),port)


def load(path,reference):
    return unpack(verified(path,reference,256*2**20))
