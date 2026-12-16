"""R3FRESH. Five untouched initialisations and double the independently drawn worlds."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from mep_fit import main
from mep_model import ARMS

CODE="R3FRESH"
N=8192
TAGS=tuple(f+a+i for i in "45678" for f in "CG" for a in ARMS)
SALTS=(412503,998237)


if __name__=="__main__":
    main(code=CODE,tags=TAGS,n=N)
