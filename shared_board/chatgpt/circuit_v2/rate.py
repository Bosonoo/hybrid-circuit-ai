"""V2BL. Only the learning rate changes from BP0/BP1."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import rehearse

if __name__=="__main__":
    rehearse.go(lr=.003)
