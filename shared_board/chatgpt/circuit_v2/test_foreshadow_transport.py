"""Local structural and adversarial checks for the fixed numeric return format.

Purely synthetic values in memory. No network or machine actions. This
is a unit test and cannot produce author performance evidence.
"""
from pathlib import Path
from hashlib import sha256
import io
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreshadow_receive as rv
from foreshadow_receive import wire


def negative(callback,*args):
    try:callback(*args)
    except (ValueError,AssertionError):return
    raise AssertionError("expected a rejection")


def toy(arm,poison=False):
    out=io.BytesIO()
    out.write(wire.header(arm))
    for label,size in wire.schema(arm).items():
        s=(b"\x00\x00\xc0\x7f"*(size//4) if poison else bytes(size))if label.endswith(".f32")else b"{}"
        out.write(len(s).to_bytes(4,"big"))
        out.write(sha256(s).digest())
        out.write(s)
    return out.getvalue()


def check():
    masks=[False]*4096
    masks[3]=masks[78]=True
    code="e"*64
    tape=dict(start=code,end=code,ids=[[78,3]]*12,bad=[0]*12)
    block=dict(**{k:tape for k in ("story","copy","swap","zero","job","tool","effect")},
               forecast=[[0]*12]*4,lead=code,donor=code,account=code,voltage=code)
    far=("far",1,0)
    rv.tapes(json.dumps(block).encode(),far,masks,"renew")
    for corrupt in ([[3,78]]*12,[[78,-1]]*12,[[78,99]]*12,[[78,3]]*11):
        wrong=dict(block,job=dict(tape,ids=corrupt))
        negative(rv.tapes,json.dumps(wrong).encode(),far,masks,"forecast")
    wrong=dict(block,swap=dict(tape,bad=[1]*12))
    negative(rv.tapes,json.dumps(wrong).encode(),far,masks,"renew")
    rv.tapes(json.dumps(wrong).encode(),far,masks,"forecast")
    assert len(wire.PANELS)==38 and len(set(wire.PANELS))==38
    assert len(wire.ROUTE)==len(set(wire.ROUTE.values()))==4
    for arm in wire.ROUTE.values():
        body=toy(arm)
        data=rv.packet(arm,body)
        assert len(data)==(40 if arm=="original"else 43)
        negative(rv.packet,arm,body+b"x")
        negative(rv.packet,arm,body[:-1])
        negative(rv.packet,arm,body[:-1]+b"y")
        negative(rv.packet,"original"if arm!="original"else"renew",body)
        del data,body
    negative(rv.packet,"persist",toy("persist",True))
    print("FORESHADOW transport, four types and 22 malformed packets or observations rejected")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
