"""CA1R. Same initial networks, lesson count, teaching and optimizer."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from linger_data import VERSIONS,sample
from cascade_fit import ORDER,fit


def train(name,tag,device):
    assert tag in VERSIONS and name in ORDER
    fit(name,device,tag=tag,sampler=lambda s,i:sample(s,i,tag))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("version",choices=VERSIONS)
    p.add_argument("names",nargs="+",choices=ORDER)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    for n in a.names:
        train(n,a.version,a.device)
