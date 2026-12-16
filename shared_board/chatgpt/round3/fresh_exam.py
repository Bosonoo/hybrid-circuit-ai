"""R3FRESH. Match R3MEP, including its controls, timing and whole-quartet bootstrap."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fresh_fit import CODE,N,TAGS,SALTS
from mep_exam import main
from mep_report import grade


if __name__=="__main__":
    if sys.argv[1:]==["--grade"]:
        grade(code=CODE,tags=TAGS,salts=SALTS,examples=N)
    else:
        main(tags=TAGS,code=CODE,salts=SALTS)
