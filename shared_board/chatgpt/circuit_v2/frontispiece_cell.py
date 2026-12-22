"""FRONTISPIECE. A one-look transition after a free draft.

Inputs up to the decision are the prior state, a question and an early trace
of emitted letters only. Simulated display access happens inside respond().
"""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreleaf_run import relay,base
from inset_cell import sheets
from inkstop_cell import deliver


def consider(writer,state,questions,author,coeff):
    x,stage=writer.proposed(state,questions)
    forecast,effort=relay.preview(writer,stage)
    z=relay.signature(relay.rc.alphabet(),[r["text"] for r in forecast])
    drive,match=relay.current(x.numpy(),author,z,coeff)
    assert np.isfinite(drive).all()
    return stage,drive,match,forecast,effort


def respond(writer,stage,permit,observe):
    mask=torch.as_tensor(permit,dtype=torch.bool)
    seen=[observe(j) if on else np.empty(0,dtype=np.int16) for j,on in enumerate(permit)]
    surface=sheets([writer.pins.encode(x) for x in seen])
    bank=writer.field.deposit(*surface)
    assert not bank[~mask].ne(0.).any()
    reading=writer.field.read(bank,stage[2])
    first=deliver(writer.field,stage,(bank,reading,mask),"elect")
    answer,live=base.decode_batch(writer,first,writer.port.mask,None,12,True)
    return answer,live,reading,surface,seen
