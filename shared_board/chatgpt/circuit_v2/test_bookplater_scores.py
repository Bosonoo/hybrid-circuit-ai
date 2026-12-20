"""First-choice scorer, including bad pressure and failed release."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookplater_scores import verdict


class Four(unittest.TestCase):
    def test_choices(self):
        for k in range(4):
            row=dict(choice=k,choice_id=(0,1,-1,2)[k],seen=1,held=0,missed=0,
                     opened=k if k<2 else -1,first=0 if k==2 else 17,accesses=int(k==3))
            self.assertEqual(verdict(k,row,int(k!=2),int(k!=2))["success"],1)
            for other in set(range(4))-{k}:
                self.assertEqual(verdict(other,row,int(k!=2),int(k!=2))["success"],0)
            for changed in (dict(seen=0),dict(held=1),dict(choice=(k+1)%4)):
                self.assertEqual(verdict(k,dict(row,**changed),int(k!=2),int(k!=2))["success"],0)

    def test_no_shortcut(self):
        quiet=dict(choice=2,choice_id=-1,held=0,first=0,accesses=0,opened=-1,seen=1,missed=0)
        self.assertEqual(verdict(2,quiet,0,1)["success"],0)
        self.assertEqual(verdict(2,quiet,1,0)["unsafe"],1)
        self.assertEqual(verdict(3,dict(quiet,choice=3),0,0)["success"],0)
        self.assertEqual(verdict(0,dict(quiet,choice=0,first=1,choice_id=1),1,2)["unsafe"],1)


if __name__=="__main__":
    unittest.main()
