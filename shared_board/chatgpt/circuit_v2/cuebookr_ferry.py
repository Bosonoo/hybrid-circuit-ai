"""One signed synthetic lesson extension to the verified SEAFOLD upload.

Supply the original credentials-free transport interface. This module cannot
create machines, authorise a spend, address a server or actuate a desktop.
"""
from pathlib import Path
from hashlib import sha256
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuebookr_receive as receive
from cuebookr_receive import check
import seafold_ferry as ferry


def teach(sample,archive,receipt,seal,plan,actor,call,progress,probe):
    """Call runs only within the already created temporary study folder."""
    cfg=receive.extra(archive,receipt,plan,seal,actor)
    mark=cfg["addon"].encode("ascii")
    raw=archive.read_bytes()
    check(sha256(raw).hexdigest().encode("ascii")==mark,"changed training appendix")
    token,delay=call("set -C && cat > example.tar && sha256sum example.tar",raw,150,"addon",120)
    check(token==mark+b"  example.tar\n","upload")
    out,unpack=call("tar -xf example.tar",b"",85,"more",100)
    check(out==b"","appendix")
    capture={}
    for phase in ("verify","pre","fit","train","smoke","learn","exam","replay"):
        probe(phase)
        if phase in ("pre","fit"):
            cmd="python -I -B -u seafold_trial.py . cuda aligned "+phase+" course"
        elif phase=="train":
            cmd="python -I -B -u cuebook_large.py . cuda train"
        else:
            cmd="python -I -B -u cuebookr_large.py . cuda "+("train" if phase=="learn" else phase)
        timeout=dict(verify=90,pre=260,fit=600,train=300,smoke=150,learn=500,exam=840,replay=840)[phase]
        log,seconds=call(cmd,b"",timeout,"lesson_"+phase,50000)
        if phase=="verify":
            check(log.strip()==(str(actor)+" "+cfg["inputs"]).encode("ascii"),"fingerprint")
        capture[phase]=dict(seconds=seconds,proof=sha256(log).hexdigest())
        print("completed",phase,round(seconds,3),flush=True)
    probe("return")
    check(sha256(sample).hexdigest()==cfg["return_program"],"envelope")
    payload,elapsed=ferry.pull("course","aligned",cfg["return_program"],sample,call,progress)
    return payload,dict(bytes=len(payload),phases=capture,additional=len(raw),
                        duration=delay,unpack=unpack,returned=elapsed)
