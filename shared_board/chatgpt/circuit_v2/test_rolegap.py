"""ROLEGAP. Synthetic mask scoring, paired wins and independent case effects."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rolegap_run as r


def test_masks():
    suite=r.t.suites()
    for v in suite.values():
        lower=r.lower(v)
        assert all(x["name"]!=y["name"] and x["job"]==y["job"] and x["object"]==y["object"]
                for x,y in zip(v,lower,strict=True))
    block=[dict(form=key,index=k,j=j,copied=63 if key=="practice" else 49 if key=="lower" else 51,
               on_top=63,person=48,seen=63) for key,k in r.CASES for j in range(24)]
    results,s=r.table(block)
    assert s["original"]==48 and s["familiar"]==96 and s["upper"]==48
    assert s["case"]==24 and s["gain"]==48 and s["over_case"]==72 and s["better"]==1
    assert results[1]["spoiled"]==24 and results[1]["gained"]==0
    assert results[2]["paired_names"]==24 and results[2]["all_four"]==24
    assert len(r.CASES)==23


if __name__=="__main__":
    test_masks()
    print("ROLEGAP",r.signature([r.t.lock(),r.KEYS,r.GROUPS,r.CASES,r.N]))
