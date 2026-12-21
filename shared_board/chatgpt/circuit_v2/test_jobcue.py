"""Check pairing, control identity, thresholds and rejection of unfinished answers."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import jobcue_cases as c
import jobcue_run as run


def examples(d):
    obs={}
    for code in c.prompts("return"):
        fact=int(code[1]) if code.isdigit() else int(code[-1])+2
        answer={2:"Anne",3:"ladder"}.get(fact,"detective" if code.endswith("1") else "Anne")
        obs[code]=[dict(text=answer,reason="end",blocked=0) for j in range(c.N)]
    return dict(start="z"+str(d),active=[1]*c.N,answers=obs)


def grade():
    books=[[dict(opening={"text":""}) for j in range(c.N)] for _ in range(2)]
    from unittest.mock import patch
    with patch.object(c.site,"terms",return_value=[[("Anne","ladder","detective")]*c.N]*2):
        rows=[]
        for d in (0,1):
            rows.extend(c.grade("return",books,d,examples(d)))
        return rows


class Test(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(run.SEAL,c.seal())
        self.assertEqual(len(c.grid()),20)
        self.assertEqual(len({q for pane in c.PANELS for q in c.prompts(pane).values()}),26)
        self.assertEqual(c.cue(1,1,1),"Which occupation did I mention? One word.")
        self.assertEqual(c.cue(0,0,3),"What job did I give that character? Just the job title.")

    def test_pair(self):
        stats=c.collect(grade())
        self.assertEqual(len(stats["totals"]),72)
        self.assertEqual(len(stats["contrast"]),15)
        for effect in stats["contrast"]:
            if effect["effect"]=="ending":
                self.assertEqual(effect["n"],effect["net"])
                self.assertEqual(effect["name_delta"],-effect["n"])
            if effect["effect"] in ("noun","stem"):
                self.assertEqual(effect["net"],0)
        both={k:stats for k in c.PANELS}
        self.assertEqual(c.decision(both),dict(ending=1,noun=0,stem=0,joint=1))
        stats["triples"][0]["complete"]=7
        self.assertEqual(c.decision(both)["joint"],0)

    def test_duplicate(self):
        y=grade()
        with self.assertRaises(AssertionError):
            c.collect(y[:-1]+y[:1])

    def test_replay(self):
        z=examples(0)
        old=dict(start=z["start"],active=z["active"],views={"direct":{"forks":{
          s:{k:z["answers"][u if j==2 else s+str(j)] for j,k in enumerate(c.MARKS)}
          for s,u in (("original","003"),("practice","111"))}}})
        run.repeat(old,z)
        z["answers"]["003"]=examples(1)["answers"]["111"]
        with self.assertRaises(AssertionError):
            run.repeat(old,z)

    def test_end(self):
        from unittest.mock import patch
        raw=examples(0)
        raw["answers"]["111"][0].update(reason="limit")
        with patch.object(c.site,"terms",return_value=[[("Anne","ladder","detective")]*c.N]*2):
            t=c.grade("return",[],0,raw)
        row=next(r for r in t if r["q"]=="111" and r["j"]==0)
        self.assertEqual((row["said"],row["correct"]),(5,0))


if __name__=="__main__":
    unittest.main()
