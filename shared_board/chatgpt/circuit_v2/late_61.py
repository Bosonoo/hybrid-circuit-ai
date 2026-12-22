"""Issue a second supplemental receipt for concurrently completed tables at snapshot 61.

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
    name="late_61.json"
    if "--build" in sys.argv:
        import scriptorium_scores,scriptorium_roll_scores,scriptorium_hold_scores,trestle_scores,trestle_exam_scores,credit_scores,credit_roll_scores,credit_hold_scores,facet_scores,facet_read_scores,flyleaf_scores,flyleafr_scores,foreleaf_scores,flydesk_scores,leafwords_scores,bookend_scores,closeread_scores,bookendr_scores,doubtpage_scores,inkling_scores,inklingr_scores,recto_scores,verso_scores,versor_scores,bookrack_scores,bookrackr_scores,bookrackr_play_scores,wordlens_scores,inkstop_scores,motif_scores,motifr_scores,flydeskr_scores,novelline_scores,backdrop_scores,limelight_scores,frontispiece_scores,playbill_scores,placemark_scores,limelightr_scores,placemarkr_scores,carryon_scores,wicklive_scores,selfdoubt_scores,postlude_scores,carryonr_scores
        report.FILES.clear()
        for m in (scriptorium_scores,scriptorium_roll_scores,scriptorium_hold_scores,trestle_scores,trestle_exam_scores,credit_scores,credit_roll_scores,credit_hold_scores,facet_scores,facet_read_scores,flyleaf_scores,flyleafr_scores,foreleaf_scores,flydesk_scores,leafwords_scores,bookend_scores,closeread_scores,bookendr_scores,doubtpage_scores,inkling_scores,inklingr_scores,recto_scores,verso_scores,versor_scores,bookrack_scores,bookrackr_scores,bookrackr_play_scores,wordlens_scores,inkstop_scores,motif_scores,motifr_scores,flydeskr_scores,novelline_scores,backdrop_scores,limelight_scores,frontispiece_scores,playbill_scores,placemark_scores,limelightr_scores,placemarkr_scores,carryon_scores,wicklive_scores,selfdoubt_scores,postlude_scores,carryonr_scores):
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
