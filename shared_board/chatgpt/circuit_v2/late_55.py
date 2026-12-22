"""Issue a second supplemental receipt for concurrently completed tables at snapshot 55.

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
    name="late_55.json"
    if "--build" in sys.argv:
        import exemplar_scores,credit_scores,credit_roll_scores,credit_hold_scores,hesitate_stop_scores,sidetrack_scores,calling_scores,captioner_course_scores,captioner_scores,letterbox_scores,letterboxr_scores,jobcue_course_scores,jobcue_scores,countermand_scores,facet_scores,facet_read_scores,byheart_scores,faultline_scores,byheartr_scores,pagebreak_scores,wordend_scores,countermandr_scores,resonance_scores,resonancer_scores,turnpage_scores
        report.FILES.clear()
        for m in (exemplar_scores,credit_scores,credit_roll_scores,credit_hold_scores,hesitate_stop_scores,sidetrack_scores,calling_scores,captioner_course_scores,captioner_scores,letterbox_scores,letterboxr_scores,jobcue_course_scores,jobcue_scores,countermand_scores,facet_scores,facet_read_scores,byheart_scores,faultline_scores,byheartr_scores,pagebreak_scores,wordend_scores,countermandr_scores,resonance_scores,resonancer_scores,turnpage_scores):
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
