"""R3PORTR and R3PORTB. Same pre-registered marks as R3PORT."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from permit_exam import CODE,SALTS,BLIND_CODE,BLIND_SALTS,Blind
from port_report import grade,parts,read,OUT


def verify(tag):
    doc=read(OUT/"R3FORK"/(tag[0]+"IC"+tag[-1]+"_fit.json"))
    return dict(**parts(tag),policy=doc["model"])


if __name__=="__main__":
    grade(code=CODE,salts=SALTS,verify=verify)
    grade(code=BLIND_CODE,salts=BLIND_SALTS,design=Blind,verify=verify)
