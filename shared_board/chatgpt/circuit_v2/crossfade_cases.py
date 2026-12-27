"""Same assignments, wording, labels and generators as FOOTLIGHTSR."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from footlightsr_cases import (old,word,KINDS,BATCH,pin,contact,deck,block,audit,HELD,LENGTHS,STEPS)
COURSES=("sum","product")
ARMS=tuple(k+"_"+v for k in KINDS for v in COURSES)
