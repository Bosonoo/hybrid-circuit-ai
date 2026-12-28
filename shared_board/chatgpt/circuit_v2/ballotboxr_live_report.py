"""BALLOTBOXRLIVE. Reuse the original checker on both balanced Guide and Focus."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotboxr_live as live
from ballotbox_live_report import report,output
from ballotboxr_live_counts import PREFIX,transition,check


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]),live,PREFIX,"ballotboxr","guide")
    output(PREFIX+"_transition_001.csv",transition())
    check()
