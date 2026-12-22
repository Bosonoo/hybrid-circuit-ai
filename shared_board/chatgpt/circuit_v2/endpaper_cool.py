"""Paced local ENDPAPER runner. Same model, controls, assertions and stopping limit.

Preserve the first guarded stop. During future continuation (outside kernel capture)
wait between blocks and inspect temperature earlier. No changes to graph inputs.
"""
from pathlib import Path
import argparse
import json
import time
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from endpaper_run import (torch,src,digest,store,read,original,folder,restore,make_panel,finish,
            spec,PARENTS,PANEL,COURSES)
from hinge_home import Monitor,mains,decide,measurement


def pause(temp,cooling):
    return temp>=76 or (cooling and temp>73)


class Paced(Monitor):
    def __call__(self,step,force=False):
        # The engine calls at steps 1, 17, 33... . These wall waits add no ticks.
        if step and not force:
            t=time.monotonic()
            time.sleep(.085)
            self.seconds+=time.monotonic()-t
        if not force and time.monotonic()<self.check:
            return
        cooling=False
        while True:
            q=measurement()
            now=time.monotonic()
            elapsed=now-self.start
            q.update(step=step,ac=mains(),since=elapsed,
                     disk=shutil.disk_usage(self.path.parent).free//2**20)
            self.n+=1
            with self.path.open("a",encoding="ascii") as f:
                f.write(json.dumps(q,allow_nan=False,sort_keys=True)+"\n")
            if elapsed>=self.limit:
                raise RuntimeError("Local time limit")
            action=decide(q,cooling,not step)
            cooling=pause(q["celsius"],cooling)
            if action=="run" and not cooling:
                break
            time.sleep(3)
            self.seconds+=time.monotonic()-now
        self.check=time.monotonic()+2.
        self.step=step


@torch.inference_mode()
def run(h,a,i,k,restart=False,attempt=1):
    assert sys.flags.isolated and not sys.flags.optimize and attempt>0
    p,q=original(h,a,i,k),folder(h,a,i,k)
    q.mkdir(exist_ok=True)
    path=q/"settings.json"
    label=("restart" if restart else "main")+str(attempt)
    stage=q/label
    stage.mkdir(exist_ok=False)
    start=time.monotonic()
    watch=Paced(stage,"test")
    store(stage/"begin.json",dict(actor=a,seed=i,course=k,phase=label,entry=digest(Path(__file__))))
    try:
        watch(0,True)
        settings=spec(h,a,i,k)
        r,mask,config=src.load(h,a,i,k,"graph",watch)
        assert config==read(p/"settings.json")
        if not path.exists():
            assert not restart
            store(path,settings)
        assert read(path)==settings
        if restart:
            doc=restore(r,mask,i,p,q)
        else:
            rows=[]
            for panel in PANEL:
                extra=make_panel(r,mask,i,p,q,panel)
                rows+=extra
                print(a,i,k,panel,len(extra),r.net.calls,flush=True)
            doc=finish(q,rows)
            if not (q/"result.json").exists():
                store(q/"result.json",doc)
            assert read(q/"result.json")==doc
        watch(r.net.calls+1,True)
        store(stage/"finished.json",dict(setup=digest(path),result=digest(q/"result.json"),
              elapsed=time.monotonic()-start,calls=r.net.calls,samples=digest(stage/"samples.jsonl")))
        print(a,i,k,label,doc["decision"],flush=True)
    except BaseException as exc:
        if not (stage/"finished.json").exists():
            store(stage/"stopped.json",dict(seconds=time.monotonic()-start,reason=type(exc).__name__))
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=COURSES)
    cli.add_argument("--restart",action="store_true")
    cli.add_argument("--attempt",type=int,default=1)
    run(**vars(cli.parse_args()))
