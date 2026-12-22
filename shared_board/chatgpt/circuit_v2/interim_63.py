"""Issue a third supplemental receipt for concurrently completed tables at snapshot 63.

These records also enter the next ordinary refresh. A shared reference has
one digest. Do not add these input counts to the private census totals.
"""
from pathlib import Path
import sys
import json
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def write_parts(data):
    rows=sorted(data.items())
    cut=(len(rows)+1)//2
    report.output("interim_63.json",dict(rows[:cut]))
    report.output("interim_63_2.json",dict(rows[cut:]))


def read_parts(root):
    out={}
    for name in ("interim_63.json","interim_63_2.json"):
        path=root/name
        data=json.loads(path.read_bytes())
        assert path.stat().st_size<=1000000 and out.keys().isdisjoint(data)
        out.update(data)
    return out


def main():
    root=report.HERE/"metrics"
    primary={}
    for k,v in json.loads((root/"measurement_index.json").read_bytes()).items():
        data=(root/k).read_bytes().replace(b"\r\n",b"\n")
        assert hashlib.sha256(data).hexdigest()==v["sha256"]
        part=json.loads(data)
        assert len(part)==v["count"] and primary.keys().isdisjoint(part)
        primary.update(part)
    if "--build" in sys.argv:
        import backcheck_view_scores,pagecall_scores,paperkey_scores,folioedge_scores,nearline_scores,paperkeyr_scores,nearliner_scores,storyglass_scores,liveink_scores,liveinkr_scores,storyglassr_scores,wordwatch_scores,editdesk_scores,selfdoubt_scores,carryonr_scores,placemarkr_scores,authorsdesk_scores,deskprint_scores,duplex_scores,duplexr_scores,deskbrief_scores,underline_scores,loupe_scores,glanceback_scores,underliner_scores,midclause_scores,serialdesk_scores,turnvote_scores,midclauser_scores,spotread_scores,turnvoter_scores,wickliver_scores,sequel_scores,inquiry_scores,tracequery_scores,checkwhy_scores,protagonist_scores,pageflip_scores,inquiryr_scores,typefocus_scores,pageflipr_scores,timecopy_scores,crossleaf_scores,wicklive_scores,sourcebook_scores,lexshift_scores,sourcebookr_scores,seating_scores,joinline_scores,joinliner_scores,widecourse_scores,backcheck_scores
        report.FILES.clear()
        for m in (backcheck_view_scores,pagecall_scores,paperkey_scores,folioedge_scores,nearline_scores,paperkeyr_scores,nearliner_scores,storyglass_scores,liveink_scores,liveinkr_scores,storyglassr_scores,wordwatch_scores,editdesk_scores,selfdoubt_scores,carryonr_scores,placemarkr_scores,authorsdesk_scores,deskprint_scores,duplex_scores,duplexr_scores,deskbrief_scores,underline_scores,loupe_scores,glanceback_scores,underliner_scores,midclause_scores,serialdesk_scores,turnvote_scores,midclauser_scores,spotread_scores,turnvoter_scores,wickliver_scores,sequel_scores,inquiry_scores,tracequery_scores,checkwhy_scores,protagonist_scores,pageflip_scores,inquiryr_scores,typefocus_scores,pageflipr_scores,timecopy_scores,crossleaf_scores,wicklive_scores,sourcebook_scores,lexshift_scores,sourcebookr_scores,seating_scores,joinline_scores,joinliner_scores,widecourse_scores,backcheck_scores):
            m.emit()
        assert all(primary.get(p,v)==v for p,v in report.FILES.items())
        write_parts(report.FILES)
    doc=read_parts(root)
    extra=set(doc)-primary.keys()
    for path,v in doc.items():
        assert primary.get(path,v)==v
        assert hashlib.sha256((report.DATA/path).read_bytes()).hexdigest()==v
    print("Checked",len(doc),"supplementary inputs outside primary",len(extra))


if __name__=="__main__":
    main()
