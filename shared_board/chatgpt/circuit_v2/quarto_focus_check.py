"""Verify the local long visit and all sampled RGB frames in offline Chromium."""
import argparse
from pathlib import Path
import json
import os
import shutil
import subprocess

TEST=r"""
const {chromium}=require('playwright'),fs=require("fs"),ok=require("node:assert/strict");
(async()=>{
const b=await chromium.launch({executablePath:process.env.TEST_BIN,headless:true,args:['--disable-background-networking','--disable-extensions','--disable-sync','--disable-translate','--disable-component-update','--disable-default-apps','--disable-domain-reliability']})
try{
 const p=await b.newPage({viewport:{width:1360,height:850},offline:true,serviceWorkers:'block'});
 const errors=[],requests=[];
 p.on('pageerror',err=>errors.push(err.message));p.on('request',r=>requests.push(r.url()));
 await p.route('**/*',q=>q.abort());
 await p.setContent(fs.readFileSync(process.env.LOCAL_RESULT,'utf8'),{waitUntil:'domcontentloaded'});
 p.setDefaultTimeout(9000);
 await p.waitForFunction(()=>!!document.getElementById('prompt').textContent||!document.getElementById('error').hidden);
if(errors.length||await p.locator("#error").isVisible()){console.log(errors);throw Error('load error')}
const {inflateSync}=require("node:zlib"),{createHash}=require("node:crypto");
const checked=await p.evaluate(async()=>{
 const frames=[];
 for(let j=0;j<all.length;j++){
  if(!all[j])continue
  await choose(j);
  if(loaded!==true||t!==all[j]||film.length!==4*(t.n+1))throw Error('load');
  for(let [k,s] of Object.entries(t.checks)){
   seek(+k);
   const rgba=ctx.getImageData(0,0,800,450).data,rgb=new Uint8Array(800*450*3);
   for(let i=0,n=0;i<rgba.length;i+=4){rgb[n++]=rgba[i];rgb[n++]=rgba[i+1];rgb[n++]=rgba[i+2]}
   const packed=new Uint8Array(await new Response(new Blob([rgb]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer());
   let raw='';for(let n=0;n<packed.length;n+=8192)raw+=String.fromCharCode(...packed.slice(n,n+8192));
   frames.push([j,k,s,btoa(raw)]);
  }
  seek(t.n);
  if(t.text&&document.getElementById('output').textContent!==t.text)throw Error('bad echo');
 }
 await choose(0);
 return frames
});
for(let [j,k,s,frame]of checked)ok.equal(createHash('sha256').update(inflateSync(Buffer.from(frame,'base64'))).digest('hex'),s,'turn '+j+' at '+k);
console.log(checked.length,'exact reference frames')
await p.locator('#play').click();
await p.waitForFunction(()=>Number(document.querySelector('#seek').value)>1);
await p.locator('#play').click();
await p.locator('#retryNext').click();
ok.equal(await p.locator('#status').innerText(),'Key did not register');
await p.locator('#end').click();
ok.equal(await p.locator('#status').innerText(),'Submitted');
for(let w of [1280,890,670,390,327]){
 await p.setViewportSize({width:w,height:856})
 for(let n of [0,1,2]){
  await p.locator('#panel'+n).click();
  let wide=await p.evaluate(()=>document.documentElement.scrollWidth);
  ok.ok(wide<=w+1,'side scroll '+wide+' / '+w+' '+n);
 }
}
await p.locator('#panel1').click();
ok.equal(await p.locator('#story .source').count(),await p.evaluate(()=>report.match8));
ok.equal(await p.locator('#story em').count(),await p.evaluate(()=>data.through.mentions));
await p.locator('#highlight').click();
ok.equal(await p.locator('#highlight').getAttribute('aria-pressed'),'false');
console.log(await p.locator('#reuse').textContent());
console.log('All sizes fit')

 ok.deepEqual(errors,[]);ok.equal(requests.length,0);
 console.log('Verified offline, no requests');
}finally{await b.close()}
})().catch(e=>{console.error(String(e).slice(0,620));process.exitCode=1});
"""


def check(root,name,node,chrome):
    assert name.isascii() and name.replace("_","").isalnum()
    file=root/"private_readings"/(name+".html")
    a,b=Path(__file__).with_name("quarto_focus.html").read_text(encoding="utf8").split("__DATA__")
    page=file.read_text(encoding="utf8")
    assert page.startswith(a) and page.endswith(b)
    raw=page[len(a):-len(b)]
    assert not any(ch in raw for ch in ("<",">","&"))
    d=json.loads(raw)
    assert d["scenes"][0]["submitted"] and d["scenes"][0]["lost"]
    assert sum(len(r["checks"]) for r in d["scenes"] if r)==d["info"]["frames"]
    env=dict(os.environ,LOCAL_RESULT=str(file.resolve()),TEST_BIN=str(chrome))
    subprocess.run([node,"-"],env=env,input=TEST.encode(),check=True,timeout=160)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--node",default=shutil.which("node"))
    cli.add_argument("--chrome",type=Path,required=True)
    check(**vars(cli.parse_args()))
