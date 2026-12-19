"""Local only. The model sees questions and its own answers, never the paired key."""
from pathlib import Path
import argparse
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from scope_run import measure,torch,release
from north_scores import PACKET


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run")
    name=cli.parse_args().run
    if not re.fullmatch("[a-z]+(?:wide|base|large)[123]",name):
        cli.error("invalid run")
    paths=list(release.HOME.glob("v2workspace*/"+name+".f32"))
    assert len(paths)==1
    torch.set_num_threads(1)
    measure(paths[0].parent,name,release.HOME/"v2books/north.json",PACKET,"north",640)
