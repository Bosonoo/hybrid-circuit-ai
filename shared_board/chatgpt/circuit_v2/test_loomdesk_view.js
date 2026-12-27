/* Offline verification against the original synthetic RGB arrays. No browser required. */
"use strict";
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const sha=value=>require("node:crypto").createHash("sha256").update(value).digest("hex");
const js=fs.readFileSync(path.join(__dirname,"loomdesk_render.js"),"utf8");
const template=fs.readFileSync(path.join(__dirname,"loomdesk_view.html"),"utf8");
const visual=template.split('<script id="viewer">')[1].split("</script>")[0];
new vm.Script(js);new vm.Script(visual);
const raster=vm.runInNewContext(js+"\nmarkedDesk",{atob});
const toRgb=frame=>{
  const x=Buffer.alloc(800*450*3);
  for(let i=0,j=0;i<x.length;){
    x[i++]=frame[j++];x[i++]=frame[j++];x[i++]=frame[j++];
    assert.equal(frame[j++],255);
  }
  return x;
};
function verify(file){
  const html=fs.readFileSync(file,"utf8");
  assert.equal(path.basename(file).split("-").at(-1),sha(html).slice(0,12)+".html");
  const trace=html.split('<script type="application/json" id="data">')[1].split("</script>")[0];
  assert.ok(!trace.includes("<"));
  assert.equal(html,template.replace("<!--TRACE-->",()=>trace).replace("/*RENDER*/",()=>js));
  const data=JSON.parse(trace);
  const {pages,frame}=raster(data);
  let checks=0;
  for(const [id,page]of pages.entries()){
    for(const [j,signature] of page.evidence){
      const fine=frame(id,j);
      assert.equal(sha(toRgb(fine.pixels)),signature,"page "+id+" tick "+j);
      checks++;
    }
    const end=frame(id,page.ticks-1);
    assert.equal(end.n,page.answer.length);
    assert.equal(end.attempts,page.press);
  }
  const elements={};
  const field=id=>elements[id]??={children:[],setAttribute(k,v){this[k]=v},appendChild(child){this.children.push(child)}};
  const document={getElementById:field,createElement:()=>field(Symbol())};
  field("data").textContent=trace;
  field("display").getContext=()=>({putImageData(x){assert.equal(x.buffer.length,800*450*4)}});
  let callback=null;
  const box={document,atob,performance:{now:()=>0},requestAnimationFrame:f=>(callback=f,1),
             cancelAnimationFrame:()=>{callback=null},ImageData:class{constructor(a){this.buffer=a}}};
  vm.runInNewContext(js+"\n"+visual,box);
  assert.equal(field("chapters").children.length,pages.length);
  for(const [k,b]of field("chapters").children.entries()){
    b.onclick();
    assert.equal(field("request").textContent,pages[k].message);
    field("end").onclick();
    assert.equal(field("response").textContent,pages[k].answer);
    assert.ok(field("decision").textContent);
  }
  field("start").onclick();
  field("rate").value="60";
  field("toggle").onclick();
  assert.equal(typeof callback,"function");
  let t=0;
  while(callback && ++t<2000) callback(80*t);
  assert.equal(callback,null);
  assert.equal(field("response").textContent,pages.at(-1).answer);
  console.log(path.basename(file),checks,"exact sampled RGB frames,",pages.length,"turns, controls and end checked");
}
for(const file of process.argv.slice(2)) verify(file);
if(process.argv.length===2) console.log("LOOMDESK raster and viewer syntax checked.");
