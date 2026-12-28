"""Check real synthetic UI content and navigation without desktop activity."""
from pathlib import Path
import sys,hashlib,re,json,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import settype_reader as book
from test_three_problems import PRE

TEST="""
function requireOk(condition,why){if(!condition)throw Error(why)}
let visited=0,scored=0
for(const seed of data.seeds){
 el('seed').value=String(seed);el('seed').onchange()
 for(const deck of ['fresh','earlier']){
  el('deck').value=deck;el('deck').onchange()
  for(const mode of ['story','plus','minus','new','fail','all']){
   el('filter').value=mode;el('filter').onchange()
   requireOk(el('pick').items.length===list.length,'count')
   if(!list.length){requireOk(!el('turns').items.length&&el('next').disabled,'empty');continue}
   requireOk(!el('next').disabled,'locked')
   el('prev').onclick();requireOk(at===list.length-1,'previous')
   el('next').onclick();requireOk(at===0,'next')
   if(mode==='story')requireOk(list.length===(deck==='fresh'?12:4),'stories')
   if(mode!=='all')continue
   requireOk(list.length===(deck==='fresh'?48:16),'visits')
   for(const option of el('pick').items){
    el('pick').value=option.value;el('pick').onchange()
    const v=list[at]
    requireOk(v.seed===seed&&v.deck===deck&&v.j===Number(option.value),'visit')
    const elements=el('turns').items
    requireOk(elements.length===v.tasks.length,'all turns')
    for(const [k,q]of v.tasks.entries()){
     const group=elements[k]
     requireOk(group.items[1].textContent===q.request,'prompt')
     const panels=group.items[3].items
     for(const [a,name]of modes.entries()){
      const r=v[name].turns[k],card=panels[a]
      if(!r){requireOk(card.items.length===1,'unreached');continue}
      const reply=r.submit?r.message:'No submission'
      requireOk(card.items[1].textContent===reply,'text')
      requireOk(card.className===(r.ok?'good':'miss'),'colour')
      if(q.kind==='story'){
       requireOk(card.items[3].textContent.startsWith('Second assessment '+(v[name].rating.review?'passed':'missed')),'grade')
       scored++
      }
      requireOk(card.items.at(-1).items[1].textContent.endsWith(r.action),'receipt')
     }
    }
    el('opposite').onclick();requireOk(list[at].j===(v.j^1),'opposite')
    visited++
   }
  }
 }
}
requireOk(visited===64*data.seeds.length,'total')
console.log('Verified',visited,'visits including',scored,'story turns')
"""


def test(home,name):
    m=re.fullmatch("visits-([123]{1,3})-([0-9a-f]{12})[.]html",name)
    assert m
    path=home/book.FOLDER/name
    assert path==path.resolve()
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:12]==m[2]
    page=book.encode(book.record(home,[int(t)for t in m[1]]))
    assert page.encode()==raw
    first,script=page.split("<script>")
    body,end=script.split("</script>")
    assert "innerHTML"not in body and "http"in first.lower()and end=="</body></html>"
    assert "default-src 'none'"in first and "http:"not in page and "https:"not in page
    ids=re.findall(' id="([a-z0-9]+)"',first)
    assert len(ids)==len(set(ids))
    pre=PRE.replace("IDS",json.dumps(ids))
    subprocess.run(["node","-"],input=(pre+body+TEST).encode(),check=True,timeout=70)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test(Path(sys.argv[1]),sys.argv[2])
