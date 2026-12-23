"""FORESHADOW. Data and fixed commands on an already authorised temporary GPU.

The caller retains responsibility for budgeting, the deadline and teardown.
No remote text, file names, private examples or arbitrary commands are inputs.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreshadow_receive as receive
from foreshadow_receive import sig,check,wire
import seafold_ferry as ferry


def teach(sample,archive,receipt,seal,plan,actor,call,progress,probe,secure):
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
    for route,arm in wire.ROUTE.items():
        steps=("exam","replay")if arm=="original"else ("pre","fit","exam","replay")
        for step in steps:
            tag=arm+"_"+step
            probe(tag)
            training=step in ("pre","fit")
            part="train"if training else "read"
            cmd="python -I -B -u foreshadow_"+part+".py . . cuda "+arm+" "+step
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
    check(len(records)==14 and len(results)==4,"incomplete study")
    return dict(bytes=total,phases=records,returning=transfers,additional=len(raw),duration=delay,
                unpack=unpack,checks=results,proof=receive.stamp(results))
