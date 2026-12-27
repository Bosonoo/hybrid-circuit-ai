"""Verify the offline masked reader against the free responses and every judgement."""
from pathlib import Path
import sys,hashlib,json,re,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playhouse_reader as book
from test_three_problems import PRE

TEST="""
if(show||n!==0||el('details').textContent)throw Error('start')
el('prev').onclick();if(n!==cards.length-1)throw Error('wrap')
el('next').onclick();if(n!==0)throw Error('next')
for(const [j,row] of cards.entries()){
 el('pick').value=String(j);el('pick').onchange()
 if(n!==j||show||el('details').textContent)throw Error('hidden')
 if((row.story||'No reply')!==el('story').textContent||row.need!==el('cue').textContent)throw Error('source')
 if(el('list').items.length!==5)throw Error('count')
 for(let y=0;y<5;y++){
  const get=()=>el('list').items[y].items[1].items
  const b=(j+y)%2
  get()[b].onclick()
  if(marks[j][y]!==1-b||get()[b].attributes['aria-pressed']!=='true')throw Error('review')
 }
 el('see').onclick()
 if(!show||!el('details').textContent)throw Error('show')
 el('unfinished').onclick()
 if(j+1<cards.length&&(n!==j+1||show))throw Error('next')
}
if(!marks.every(complete))throw Error('complete')
el('list').items[2].items[1].items[(n+2)%2].onclick()
if(complete(marks[n]))throw Error('remove')
console.log('Validated',cards.length,'review items, all responses and marks')
"""


def test(home,name):
    m=re.fullmatch("playhouse-([123]{1,3})-([0-9a-f]{12})[.]html",name)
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
