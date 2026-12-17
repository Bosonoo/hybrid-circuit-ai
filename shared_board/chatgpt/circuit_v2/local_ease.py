"""The one predeclared V2EASE revision. Only the input to align changes."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from ease import Ease
from fit_ease import fit


class Local(Ease):
    width=10

    def pattern(self,st,p):
        return p.optical[:,:self.width]


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    fit(cli.parse_args(),Local,"rehearse_local_ease")
