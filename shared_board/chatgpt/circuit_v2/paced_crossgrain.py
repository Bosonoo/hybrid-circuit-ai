"""Same CROSSGRAIN trajectories. Pauses change wall time only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paced_text import Pace
import crossgrain_run as runner


def main(h,i,a,stage):
    air=Pace()
    air.poll(True)
    original=runner.r.Clock
    class Paced(original):
        def one(self):
            air.poll()
            return super().one()
    runner.r.Clock=Paced
    try:
        runner.run(h,i,a,"cuda",stage)
    finally:
        runner.r.Clock=original
        print("paced",i,a,stage,air.high,air.ticks,air.events,round(air.wait,2),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
