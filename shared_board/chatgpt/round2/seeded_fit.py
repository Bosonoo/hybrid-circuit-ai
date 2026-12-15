"""Fit all four predeclared CA1 practice conditions from the exact first draw."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_starts import WORK,load_json,restore,make,bundle
from linger_data import VERSIONS,sample
from cascade_fit import ORDER,fit


def create(k,seed):
    n = k+str(seed)
    hashes = load_json(WORK/"CA1_hashes.json")
    return restore(make(k,seed),n,bundle("CA1"),hashes[n])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag",choices=("check",)+VERSIONS)
    p.add_argument("names",nargs="*")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    for n in a.names or ORDER:
        assert n in ORDER
        if a.tag=="check":
            create(n[0],int(n[1]))
        else:
            fit(n,a.device,factory=create,tag=a.tag,sampler=lambda s,i:sample(s,i,a.tag))
    print("Exact starts checked.")
