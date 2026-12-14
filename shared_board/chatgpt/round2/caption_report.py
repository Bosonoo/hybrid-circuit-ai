"""Recompute both M1R panels and compare the paired panel to M1 exactly."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from picture_report import verify,MAIN
from lessons import HERE,load_json


def audit(export=False):
    for fresh in (False,True):
        exp = {a:dict(I=not fresh,P=not fresh,N=not fresh,Q=True,R=True) for a in "CG"}
        exp["C"]["L"] = True
        prefix = "M1Rf" if fresh else "M1R"
        verify(export,prefix,exp,"M1R" if fresh else None)
    folder = HERE/"results"
    for s in "123":
        for a in "CG":
            name = a+s
            def read(key):
                return load_json(folder/key/f"{key}_{name}_pictures_result.json")
            old,new,fresh = map(read,("M1","M1R","M1Rf"))
            assert old["panels"]==new["panels"]!=fresh["panels"]
            assert old["meta"]["practice"]!=new["meta"]["practice"]
            for k in ("total","trainable","state","draw","earlier","updates","calibration"):
                assert new["meta"][k]==old["meta"][k]
            assert all(len(new[k]["by_scene"])==n for k,n in zip(MAIN,(48,16,16)))
    print("Matched requests and starts, unchanged parameter counts and practice size, independent panel checked.")


if __name__=="__main__":
    audit("--export" in sys.argv)
