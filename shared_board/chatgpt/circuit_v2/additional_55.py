"""Issue a supplemental receipt for concurrently completed tables at snapshot 55.

These records also enter the next ordinary refresh. A shared reference has
one digest. Do not add these input counts to the private census totals.
"""
from pathlib import Path
import sys
import json
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def main():
    root=report.HERE/"metrics"
    primary={}
    for k,v in json.loads((root/"measurement_index.json").read_bytes()).items():
        data=(root/k).read_bytes().replace(b"\r\n",b"\n")
        assert hashlib.sha256(data).hexdigest()==v["sha256"]
        part=json.loads(data)
        assert len(part)==v["count"] and primary.keys().isdisjoint(part)
        primary.update(part)
    name="additional_55.json"
    if "--build" in sys.argv:
        import sightline_scores,midstream_scores,moment_scores,tollgate_scores,countersign_scores,dye_scores,trestle_edition_scores,trestle_exam_scores,readin_scores,unspool_scores,proofword_scores,proofword_read_scores,scriptorium_scores,scriptorium_roll_scores,scriptorium_hold_scores,concordance_scores
        report.FILES.clear()
        for m in (sightline_scores,midstream_scores,moment_scores,tollgate_scores,countersign_scores,dye_scores,trestle_edition_scores,trestle_exam_scores,readin_scores,unspool_scores,proofword_scores,proofword_read_scores,scriptorium_scores,scriptorium_roll_scores,scriptorium_hold_scores,concordance_scores):
            m.emit()
        assert all(primary.get(p,v)==v for p,v in report.FILES.items())
        report.output(name,dict(sorted(report.FILES.items())))
    doc=json.loads((root/name).read_bytes())
    extra=set(doc)-primary.keys()
    for path,v in doc.items():
        assert primary.get(path,v)==v
        assert hashlib.sha256((report.DATA/path).read_bytes()).hexdigest()==v
    print("Checked",len(doc),"supplementary inputs outside primary",len(extra))


if __name__=="__main__":
    main()
