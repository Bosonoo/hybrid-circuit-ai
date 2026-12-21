"""Small submitted action tests for HAVENDESK."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from haven_desk import lock,document,ASK,sig,PLACES,COUNT
from haven_desk_measure import study_name
from hashlib import sha256


class Layout(unittest.TestCase):
    def test_fixed(self):
        assert lock()=="5a8295557c571650b014368d7075f2ed8135aafe566a5c58cd7331d6df9b9a96"
        assert len(set(PLACES))==4 and all(0<=j<COUNT for j in PLACES)

    def test_one_thing_changes(self):
        r=dict(hero="Zam",changed="Val")
        text="Zam found the key."
        assert document(r,"aside",text,1)=="Zam found the map."
        assert all(document(r,k,text,1)=="Val found the key." for k in ASK)
        assert all(document(r,k,"typo",1)=="typo" for k in ASK)

    def test_name_needs_the_correct_source(self):
        r=dict(hero="Zam",changed="Val")
        def answer(word):
            return dict(first=3,choice=1,opened=1,page_calls=1,submitted=1,typed=3,owner=1,
                   complete=1,wrong=0,down=0,double=0,early=0,light=1,view=1,delivery=dict(clean=1),
                   output=sha256(word.encode()).hexdigest())
        empty=dict(answer(""),choice=2,submitted=0,typed=0,opened=-1,quiet=32)
        e=dict(paper_own=answer("Zam"),paper_exchange=answer("Val"),paper_blank=empty,
               request_own=answer("Zam"),request_exchange=answer("Zam"),request_blank=answer("Zam"))
        assert all(study_name(r,1,e,{},k)["strict"] for k in ASK)
        e["request_exchange"]=answer("Val")
        assert not study_name(r,1,e,{},"request")["strict"]
        e["paper_exchange"]=answer("Zam")
        assert not study_name(r,1,e,{},"paper")["strict"]
        assert not study_name(r,0,e,{},"paper")["strict"]


if __name__=="__main__":
    unittest.main()
