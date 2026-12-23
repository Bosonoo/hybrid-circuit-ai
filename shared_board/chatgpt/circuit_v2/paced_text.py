"""Pace local CUDA replays without advancing the experiment clock.

Use the original program and all numerical checks. Run a single exam or
replay per process. Never change system settings or interfere with other jobs.
"""
from pathlib import Path
from time import monotonic,sleep
import os
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))


def temperature():
    rows=subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu",
                   "--format=csv,noheader,nounits"],text=True,timeout=8).splitlines()
    assert len(rows)==1 and 10<=int(rows[0])<=100
    return int(rows[0])


class Pace:
    def __init__(self):
        self.at=0.
        self.high=0
        self.ticks=0
        self.events=0
        self.wait=0.
        self.value=0

    def poll(self,start=False):
        if not start:
            self.ticks+=1
            if self.ticks%24:return
            if self.value>=76:
                pause=monotonic()
                sleep(.055 if self.value<=77 else .12)
                self.wait+=monotonic()-pause
            if monotonic()-self.at<2.:return
        begin=monotonic()
        while True:
            t=self.value=temperature()
            self.high=max(self.high,t)
            if not start and t>=82:raise RuntimeError("warm GPU, stop before next replay")
            if start or t>=79:
                if t<=75:break
                self.events+=1
                start=True
                if monotonic()-begin>=900:raise RuntimeError("cooling wait")
                sleep(6)
            else:break
        self.at=monotonic()
        self.wait+=self.at-begin


def main(h,name,i,a,stage):
    assert sys.flags.isolated and not sys.flags.optimize
    assert i in (1,2,3)and stage in ("exam","replay")
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    air=Pace()
    air.poll(True)
    if name=="whetstone":
        import whetstone_exam as runner
        assert a in ("old","live","hold","mixed")
    else:
        assert name=="rattan"and a in ("linked","pooled","shuffled")
        import rattan_exam as runner
    original=runner.r.Clock
    class Paced(original):
        def one(self):
            air.poll()
            return super().one()
    runner.r.Clock=Paced
    try:
        runner.run(h,i,"cpu","cuda",a,"full",stage)
    finally:
        runner.r.Clock=original
        print("paced",name,i,a,stage,air.high,air.ticks,air.events,round(air.wait,2),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),*sys.argv[4:])
