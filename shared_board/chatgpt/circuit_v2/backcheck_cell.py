"""BACKCHECK. Examiner interventions. No word or location target enters any contact."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from marginalia_cell import levels
from flyleaf_cell import signature,rc
from flydesk_cell import preview,BANK

ARMS=("natural","sham","faint","erase","exchange","soft","sharp","align","oppose")
TEMP={"sharp":.5,"soft":2.}


def lens(x,logits,mask,arm):
    # Recompute the five instrument currents. The generator and private
    # candidate both keep the original logits.
    assert arm in ARMS
    assert torch.equal(x[:,2:],levels(logits,mask))
    if arm not in TEMP:
        return x
    return torch.cat((x[:,:2],levels(logits/TEMP[arm],mask)),1)


@contextmanager
def instrument(writer,arm):
    prior=writer.proposed
    def propose(body,messages):
        x,stage=prior(body,messages)
        return lens(x,stage[0],writer.port.mask,arm),stage
    with patch.object(writer,"proposed",propose):
        yield


def forecast(actor,page,message):
    author=actor.net.writer
    x,stage=author.proposed(page.language[:-2],[message])
    assert x.shape==(1,7)
    text,n=preview(author,stage)
    z=signature(actor.net.ions,[text])[0]
    assert np.linalg.norm(z) in (0.,8.)
    return x,stage[0],z,n


def affect(page,other,arm,z):
    assert arm in ARMS
    if arm=="natural":
        return page
    code=page.language[-1][0].clone()
    trace=code[BANK][:-1]
    rate=float(code[BANK][-1])
    if arm=="faint":
        trace.div_(16)
    if arm=="erase":
        trace.zero_()
    if arm=="exchange":
        trace.copy_(other.language[-1][0][BANK][:-1])
    if arm in ("align","oppose") and z.any():
        size=trace.norm()
        vector=torch.from_numpy(z)
        trace.copy_(vector*(size/vector.norm())*(1. if arm=="align" else -1.))
        assert torch.isclose(trace.norm(),size)
    assert rate==float(code[BANK][-1])
    return page._replace(language=page.language[:-1]+((code,),))


def readout(state,arm,x,raw,mask,z,n):
    t=state.light.tolist()
    assert len(t) in (22,26) and ((state.choice==3)==(len(t)==26))
    y=lens(x,raw,mask,arm)[0].tolist()
    attempt=int(t[9]>0)
    assert n==int(t[9]) or not attempt
    return dict(arm=arm,peak=y[2],gap=y[3],stop=y[4],collision=y[5],entropy=y[6],
       steps=int(t[9]),candidate=int(bool(z.any() and attempt)),similar=t[7],drive=t[3],
       positive=int(attempt and t[3]>0.),after_revision=int(t[11]),after_overlap=int(t[10]),
       stale=int(t[19]),in_request=int(attempt and t[12]>=.875),overlap=t[12],charge=t[8],
       requested=int(t[20]),choice=state.choice,looks=int(state.choice==3),normal=int(np.argmax(t[:3])))
