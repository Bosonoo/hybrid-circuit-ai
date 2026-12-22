from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backdrop_scores as m


def check():
    assert len(m.PLACE)==37
    def row(x,prompt="A dancer lost a shoe."):
        return m.words(x,"Lia","dancer","shoe",prompt)
    a,v=row("Lia put the shoe at the market.")
    assert v==dict(place="market",ending="market",detail="put") and a["place_index"]==7
    b,u=row("Lia left the shoe at the farm by the market.")
    assert not u["place"] and u["ending"]=="market" and not b["ending_first8"]
    assert not row("Lia left the shoe at the market.","Show us the market")[1]["place"]
    assert row("Lia left the farm and came back to the farm.")[1]["place"]=="farm"
    assert not row("Lia went away with the shoe.")[1]["ending"]
    for x in ("Lia went to the farm","Farm near Lia.", "Lia.", "", "Lia "+"and "*33+"home."):
        assert not any(row(x)[1].values())
    assert m.opening(dict(story={"text":"Lia went to the farm. Then to the market."}))=="Lia went to the farm."
    assert m.opening(dict(opening={"text":"Lia?"},story={"text":"Spot."}))=="Lia?"
    assert m.lex("WE'RE here!") == ("we're","here")
    print("BACKDROP ambiguity, exclusion, boundary and placement tests OK")


if __name__=="__main__":
    check()
