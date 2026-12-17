"""One local entry point. No network, screen capture or OS actuation."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
sys.path.insert(0,str(Path(__file__).resolve().parent))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    for verb in ("check","train","resume","evaluate","ghost"):
        c=sub.add_parser(verb)
        c.add_argument("--seed",type=int,default=1,choices=(1,2,3))
        c.add_argument("--device",choices=("cpu","cuda"),default="cuda")
        if verb=="check":
            c.add_argument("--ticks",type=int,default=10000)
        else:
            c.add_argument("--name",required=True)
            c.add_argument("--checkpoint",required=verb=="resume")
        if verb in ("train","resume"):
            c.add_argument("--until",type=int)
            c.add_argument("--stage",choices=("small","smoke","pilot"),default="smoke")
            c.add_argument("--warm")
            c.add_argument("--compare")
            c.add_argument("--eager",action="store_true")
        if verb=="evaluate":
            c.add_argument("--stress",action="store_true")
            c.add_argument("--fresh",action="store_true")
        if verb=="ghost":
            c.add_argument("--ticks",type=int,default=128)
    args=cli.parse_args()
    if args.action=="check":
        import checks
        if not checks.checks(args.seed,args.ticks)["passed"]:
            raise SystemExit(1)
    elif args.action in ("train","resume"):
        if args.action=="train" and args.checkpoint:
            cli.error("Use resume for continuation or --warm to start a new phase")
        if args.action=="resume" and args.warm:
            cli.error("Use one checkpoint")
        if args.action=="resume":
            import checkpoint as ck
            stage=ck.read(args.checkpoint)["config"]["stage"]
            if stage=="move":
                import move_fit
                move_fit.learn(args)
                return
        import trainer
        trainer.train(args)
    else:
        import evaluate
        evaluate.entry(args)


if __name__=="__main__":
    main()
