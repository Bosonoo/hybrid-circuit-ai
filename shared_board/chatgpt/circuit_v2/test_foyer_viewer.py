"""FOYER. Verify all actual replies and exercise the reader with a DOM stand-in."""
from pathlib import Path
import sys,subprocess,json,hashlib,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foyer_viewer as viewer
from test_three_problems import PRE

TEST="""
if (reveal||el("answers").items.length!==2)throw Error("start")
el("prev").onclick()
if (el("case").value!=="23")throw Error("wrap")
el("next").onclick()
if (el("case").value!=="0")throw Error("next")
let checks=0
for (const r of catalog){
 for(const [j,group]of modes.entries()){
  el("seed").value=String(r.seed);el("arm").value=r.version;el("case").value=String(r.j);el("form").value=String(j);
  el("form").onchange()
  if (el("intro").textContent!==r.intro||el("score").textContent)throw Error("mismatch")
  const cards=el("answers").items
  if(cards.length!==group.length)throw Error("trials")
  for(const [ix,k]of group.entries()){
   const z=cards[ix].items,s=r.turns[k]
   if(z.length!==4||z[1].textContent!==s.ask||z[2].textContent!==(s.text||"Silence"))throw Error("output")
   if(!z[3].textContent.endsWith(s.check||"Silence"))throw Error("reply")
   checks++
  }
  el("reveal").onclick()
  if(!el("score").textContent)throw Error("missing")
  for(const [ix,k]of group.entries()){
   if(el("answers").items[ix].items[4].textContent.endsWith("Passed")!==Boolean(r.turns[k].whole))throw Error("score")
  }
  el("reveal").onclick()
 }
}
console.log("Checked",catalog.length,"versions and conversations,",checks,"reply pairs")
"""


def test(home,name):
    tag=re.fullmatch(r"foyer-([123]+)-([a-f0-9]{12})\.html",name)
    assert tag
    path=home/viewer.FOLDER/name
    assert path.resolve()==path
    text=path.read_bytes()
    assert hashlib.sha256(text).hexdigest()[:12]==tag[2]
    packets=viewer.cases(home,[int(i)for i in tag[1]])
    assert viewer.render(packets).encode()==text
    head,script=text.decode().split("<script>")
    js,tail=script.split("</script>")
    assert tail=="</body></html>"and "http"not in js.lower()and "innerHTML"not in js
    assert "default-src 'none'"in head and "fetch("not in js
    ids=re.findall(' id="([a-z0-9]+)"',head)
    assert len(ids)==len(set(ids))
    subprocess.run(["node","-"],input=(PRE.replace("IDS",json.dumps(ids))+js+TEST).encode(),check=True,timeout=90)


if __name__=="__main__":test(Path(sys.argv[1]),sys.argv[2])
