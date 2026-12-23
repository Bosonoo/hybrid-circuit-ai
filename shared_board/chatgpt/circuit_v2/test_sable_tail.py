"""Offline transport test. Fabricated bytes exercise routing, never policy scores."""
from pathlib import Path
import hashlib
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sable_tail as transport


def check(folder):
    if not sys.flags.isolated or sys.flags.optimize:raise RuntimeError("isolated checks only")
    src=folder/"v2sablesource2"
    lesson=src/"lesson.tar"
    receipt=src/"receipt.json"
    seal=transport.receive.link.digest(folder/"v2seafoldcourse2.tar")
    mark=transport.sig(receipt.read_bytes())
    old=transport.prefix(folder,5,folder/"v2seafoldcourse2",receipt,mark)
    assert len(old)==2 and set(old)=={"original","recent"}
    wire=Path(transport.wire.__file__).read_bytes()
    data={k[1]:hashlib.sha256(k[1].encode("ascii")).digest()*3001 for k in transport.REMAINING}
    posted=[]
    names=[]
    def test_call(cmd,payload,limit,name,maximum):
        if name=="data":
            assert payload==lesson.read_bytes()
            return (transport.sig(payload)+"  extra.tar\n").encode("ascii"),0.
        if name=="lessons":return b"",0.
        if name.startswith("pack_"):
            arm=name[5:]
            assert payload==wire
            raw=data[arm]
            return ("%d\n%s  returned_course_%s\n"%(len(raw),transport.sig(raw),arm)).encode("ascii"),0.
        if name.startswith("get_"):
            arm=name.split("_")[1]
            m=re.fullmatch("dd if=returned_course_"+arm+" bs=([0-9]+) skip=([0-9]+) count=1 status=none",cmd)
            assert m is not None
            i,j=map(int,m.groups())
            return data[arm][i*j:i*(j+1)],0.
        assert name.startswith("event_")
        names.append(name[6:])
        return b"mock receipt",0.
    def save(route,body):
        assert data[route[1]]==body
        posted.append(route)
        return transport.sig(body)
    times=[]
    rec=transport.teach(wire,lesson,receipt,seal,mark,2,test_call,lambda *_:None,times.append,save)
    assert tuple(posted)==transport.REMAINING
    assert names==[a+"_"+b for a in ("flexible","taught")for b in ("pre","fit","exam","replay")]
    assert times==names[:4]+["return"]+names[4:]+["return"]
    assert set(rec["checks"])=={"flexible","taught"}
    print("SABLE local partial return checked, simulated command order and transport",len(names),len(posted))


if __name__=="__main__":
    check(Path(sys.argv[1]).resolve())
