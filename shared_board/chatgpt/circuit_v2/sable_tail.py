"""SABLE continuation, seed two only. Local transport, never sent to the worker.

The first two sealed routes stay on the host. A fresh worker gets only the
original source and practice data and recomputes the two missing arms.
Caller still enforces the budget, independent deadline and confirmed release.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sable_receive as receive
from sable_receive import sig,check,wire
import seafold_ferry as ferry


EARLIER=tuple(wire.ROUTE)[:2]
REMAINING=tuple(wire.ROUTE)[2:]


def teach(sample,archive,receipt,seal,plan,actor,call,progress,probe,secure):
    check(actor==2 and tuple(wire.ROUTE[k]for k in REMAINING)==("flexible","taught"),"remaining arms")
    cfg=receive.extra(archive,receipt,plan,seal,actor)
    check(sig(sample)==cfg["return_program"],"transfer code")
    raw=archive.read_bytes()
    check(sig(raw)==cfg["addon"],"appendix changed")
    digest,delay=call("set -C && cat > extra.tar && sha256sum extra.tar",raw,320,"data",130)
    check(digest==cfg["addon"].encode("ascii")+b"  extra.tar\n","appendix verification")
    out,unpack=call("tar -xf extra.tar",b"",90,"lessons",100)
    check(out==b"","extract")
    records={}
    transfers={}
    results={}
    total=0
    for route in REMAINING:
        arm=wire.ROUTE[route]
        steps=("exam","replay")if arm=="original"else ("pre","fit","exam","replay")
        for step in steps:
            tag=arm+"_"+step
            probe(tag)
            training=step in ("pre","fit")
            part="train"if training else "read"
            cmd="python -I -B -u sable_"+part+".py . . cuda "+arm+" "+step
            if training:cmd+=" course"
            duration=dict(pre=270,fit=850,exam=750,replay=750)[step]
            line,elapsed=call(cmd,b"",duration,"event_"+tag,48000)
            check(len(line)>0,"worker receipt")
            records[tag]=dict(seconds=elapsed,proof=sig(line))
            print("finished",tag,round(elapsed,3),flush=True)
        probe("return")
        body,t=ferry.pull(*route,cfg["return_program"],sample,call,progress)
        code=secure(route,body)
        transfers[arm]=dict(seconds=t,length=len(body),value=sig(body))
        results[arm]=code
        total+=len(body)
        print("verified",arm,len(body),code[:12],flush=True)
        del body
    check(len(records)==8 and len(results)==2,"incomplete study")
    return dict(bytes=total,phases=records,returning=transfers,additional=len(raw),duration=delay,
                unpack=unpack,checks=results,proof=receive.stamp(results))

def prefix(root,original,source,receipt,identity):
    """Confirm closed seed-2 receipts byte for byte before a continuation."""
    import json
    folder=root/("v2workspacesable"+str(original))
    check(root.resolve()==root and folder.resolve()==folder,"root")
    def read(name):
        p=folder/(name+".json")
        check(p.resolve()==p and p.is_file(),"marker")
        return json.loads(p.read_bytes())
    header=read("order")["header"]
    check(header["series"]=="sable"and header["seed"]==2 and header["study"]==identity,"original seed")
    check(read("closed")["confirmed"]and not(folder/"result.json").exists(),"closure")
    marks={}
    for route in EARLIER:
        arm=wire.ROUTE[route]
        data=receive.reopen(receive.name(folder,*route))
        files,seals=receive.verify(source,receipt,arm,data)
        check(read("checked_"+arm)["proof"]==seals["replay.json"],"prior seal")
        marks[arm]=seals["replay.json"]
    for route in REMAINING:
        check(not (folder/("checked_"+wire.ROUTE[route]+".json")).exists(),"prior arm present")
        blank=receive.name(folder,*route)
        receive.inspect(blank)
        check(blank.read_bytes()==bytes(receive.SIZE),"unexpected partial bytes")
    return marks
