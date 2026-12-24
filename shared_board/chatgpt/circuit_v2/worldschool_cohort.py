"""Run cohorts in one interpreter, rebuilding each writer from its pinned source.

Use separate invocations for the linked pre/fit and exam/repeat phases.
"""
from pathlib import Path
import sys, gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worldschool_train as f


def main(root,phase,groups):
    assert sys.flags.isolated and not sys.flags.optimize and groups
    for spec in groups:
        i,arm,marker=spec.split("/")
        i=int(i)
        if phase in ("pre","fit"):
            assert marker=="learn"
            f.run(root,i,arm,phase)
        else:
            assert phase in ("exam","repeat")
            import worldschool_read as checks
            points=dict(first=(0,),all=f.CHECKS,end=(1000,),early=(100,300))[marker]
            for n in (points[::-1]if phase=="repeat"else points):
                checks.run(root,i,arm,n,phase)
                gc.collect()
        f.torch.cuda.synchronize()
        gc.collect()
        f.torch.cuda.empty_cache()


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
