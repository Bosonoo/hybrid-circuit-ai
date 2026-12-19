"""Diagnostic for fresh but unchanged optical feedback in a simulation only.

It's impossible to infer from an unchanged surface whether a late
application will still appear. Always test beyond the assumed bound.
"""
from collections import namedtuple
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from typeset import Sheet,Typeset
from typeset_trial import Device

Delayed=namedtuple("Delayed",Sheet._fields+("duration","retried"))
MODES=("clean","delay","drop","wrong","missing","swap","cut",
       "lag2","lag8","persistent","wrongletter","lag16")


class Retry(Typeset):
    silence=12

    def start_sheet(self,n):
        s=super().start_sheet(n)
        return Delayed(*s,s.offset.float()*0.,s.busy.clone())

    def tick_sheet(self,obs,st,disconnect=False):
        out,after,detail=super().tick_sheet(obs,st,disconnect)
        light=obs.pixels[:,0]
        phase=(light[:,8,0]-light[:,8,1]).abs()>.025
        # Neither a physical edge on its own nor a repeated frame can
        # advance the word. Release while waiting to re-observe the field.
        blank=(detail["ready"]&detail["receipt"]&~detail["confirmed"]&
               (phase==st.parity)&st.busy&~st.fault)
        evidence=torch.where(blank,st.duration+1.,st.duration)
        clear=detail["confirmed"]|detail["begin"]
        again=blank&(evidence>=self.silence)&~st.retried
        waiting=blank&(evidence<self.silence)
        tolerate=waiting|again
        # The earlier transition already had no key drive on this fault.
        # Resume the very same contact, never a substituted or corrective key.
        after=after._replace(busy=after.busy|tolerate,
                             accepted=after.accepted|waiting,
                             fault=after.fault&~tolerate)
        value=torch.where(clear|again,0.,evidence)
        tried=(st.retried|again)&~clear
        detail.update(fault=after.fault,retry=again)
        return out,Delayed(*after,value,tried),detail


class Late(Device):
    def observe(self,panel,st,mode):
        obs,frame,permit=super().observe(panel,st,mode)
        if mode.startswith("lag"):
            if mode not in MODES:
                raise ValueError("unknown delay")
            # The application holds the first printable effect internally.
            # The camera is current. Do not mark this frame as stale.
            waiting=st.old>0
            frame[:,112:]=torch.where(waiting[:,None,None],st.last[:,112:],frame[:,112:])
            frame[:,8,0]=torch.where(waiting,st.last[:,8,0],frame[:,8,0])
            obs=obs._replace(pixels=frame[:,None].expand(-1,3,-1,-1))
        return obs,frame,permit

    def tick(self,net,panel,st,mode):
        after,d=super().tick(net,panel,st,mode)
        if mode.startswith("lag"):
            next_delay=torch.where((st.attempted==0)&d["applied"],int(mode[3:]),
                                   (st.old.long()-1).clamp_min(0))
            after=after._replace(old=next_delay)
        elif mode=="persistent":
            d.update(visible=torch.zeros_like(d["visible"]),missing=d["applied"])
            after=after._replace(echoes=st.echoes,total=st.total)
        elif mode=="wrongletter":
            wrong=d["applied"]&(st.attempted==0)
            glyph=torch.where(wrong,(d["char"]+1)%95,d["char"])
            echo=after.echoes.clone()
            echo[:,-1]=torch.where(wrong,glyph,echo[:,-1])
            after=after._replace(echoes=echo)
            d.update(char=glyph)
        return after,d
