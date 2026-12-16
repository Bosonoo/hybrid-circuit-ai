"""R3XR. Verify matched lessons and report all three wording groups."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from overlap_report import report,read,RESULTS
from overlap_challenge import CODE,SALTS,FORMS,cues
from overlap_train import TAGS

if __name__=="__main__":
    assert cues()==read(RESULTS/CODE/"cue_overlap.json")
    for tag in TAGS:
        a,b=[read(RESULTS/c/(tag+"_fit.json")) for c in ("R3X",CODE)]
        assert a["practice"]==b["practice"] and a["body"]==b["body"]
    report(CODE,SALTS,groups=len(FORMS))
