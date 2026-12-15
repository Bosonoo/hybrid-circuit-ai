"""A separate local preview of DW1R. Never overwrite its predecessor's state."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_desk import main
from world_revision import TAG,make

if __name__=="__main__":
    main(TAG,make)
