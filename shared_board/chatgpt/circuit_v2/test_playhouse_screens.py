"""Read-only controls, exact displayed strings and paths for the offline PLAYHOUSE comparison."""
from pathlib import Path
import sys,hashlib,re,subprocess,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playhouse_screens as book
from test_three_problems import PRE

TEST="""
let n=0;
if(reveal||pick().j!==0)throw Error('start')
el('prev').onclick();if(pick().j!==15)throw Error('wrap')
el('next').onclick();if(pick().j!==0)throw Error('next')
for(const [i,d] of data.entries()){
 el('seed').value=String(i);el('seed').onchange();
 for(const v of d.visits){
  el('visit').value=String(v.j);el('visit').onchange();
  el('other').onclick();if(pick().j!==(v.j^1))throw Error('pair');
  el('other').onclick();if(pick()!==v)throw Error('selection');
  for(const show of [false,true]){
   if(reveal!==show)throw Error('mode')
   const parts=el('turns').items;
   if(parts.length!==v.owner.length)throw Error('length');
   for(const [k,part] of parts.entries()){
    if(part.items.length!==3+Number(show)||part.items[1].textContent!==v.owner[k].prompt)throw Error('message');
    if(show&&part.items[2].textContent!=='Expected  ·  '+v.owner[k].goal)throw Error('expectation');
    const cells=part.items.at(-1).items;
    if(cells.length!==3)throw Error('arm count');
    for(const [z,card] of cells.entries()){
     const r=v.arms[keys[z]].turns[k];
     if(card.items[0].textContent!==names[z])throw Error('heading');
     if(!show&&card.items.length!==2)throw Error('leak');
     if(show&&card.items[2].textContent!==verdict[r?r.failure:'skip'])throw Error('score');
     if(!show&&r)n++;
     if(!r)continue;
     if(card.items[1].textContent!==(r.submit?r.sent:r.draft?'Draft only':'No submission'))throw Error('content');
    }
   }
   el('show').onclick()
  }
 }
}
console.log('PLAYHOUSE reader passed',data.length*16,'visits,',n,'observed turns, all paired switches');
"""


def test(home,name):
    m=re.fullmatch("playhouse-visits-([123]{1,3})-([0-9a-f]{12})[.]html",name)
    assert m
    path=home/book.FOLDER/name
    assert path==path.resolve()
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:12]==m[2]
    reference=book.encode(book.matches(home,[int(t)for t in m[1]]))
    assert reference.encode()==raw
    first,script=reference.split("<script>")
    body,end=script.split("</script>")
    assert "http"not in body.lower()and "innerHTML"not in body and end=="</body></html>"
    ids=re.findall(' id="([a-z0-9]+)"',first)
    assert len(ids)==len(set(ids))
    subprocess.run(["node","-"],input=(PRE.replace('names','testNodes').replace("IDS",json.dumps(ids))+body+TEST).encode(),check=True,timeout=60)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test(Path(sys.argv[1]),sys.argv[2])
