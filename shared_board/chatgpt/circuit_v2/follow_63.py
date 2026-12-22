"""Issue a fourth supplemental receipt for concurrently completed tables at snapshot 63.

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
    name="follow_63.json"
    if "--build" in sys.argv:
        import liveinkr_scores,turnphrase_scores,pastpage_scores,pastpage_audit,storyglassr_scores,storyglass_scores,joinliner_scores
        report.FILES.clear()
        for m in (liveinkr_scores,turnphrase_scores,pastpage_scores,pastpage_audit,storyglassr_scores,storyglass_scores,joinliner_scores,):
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
