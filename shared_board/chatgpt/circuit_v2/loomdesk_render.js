/* LOOMDESK replay, private synthetic data only. The SVG-free rasterizer is shared with the verifier. */
const markedDesk = data => {
  "use strict";
  const glyphs = Uint8Array.from(atob(data.glyphs), x => x.charCodeAt(0));
  const pages = data.display.map(p => {
    const bytes = Uint8Array.from(atob(p.stream), x => x.charCodeAt(0));
    if (bytes.length !== 10 * p.ticks) throw new Error("Changed stream length");
    return {...p, trace: new DataView(bytes.buffer)};
  });
  const W=800, H=450, screen=new Uint8ClampedArray(W*H*4);
  const layer=new Uint8ClampedArray(screen.length);
  const pixels=new Uint32Array(layer.buffer);
  const rgb=(r,g,b)=>(r | (g<<8) | (b<<16) | (255<<24))>>>0;
  const paper=rgb(255,255,255), ink=rgb(18,34,55), back=rgb(228,235,240);
  const edge=rgb(46,100,126), ok=rgb(10,117,86), flag=rgb(193,87,12);
  const here=rgb(186,65,14), blue=rgb(24,80,160), red=rgb(187,50,90);
  const white=rgb(231,231,231), message=rgb(96,65,126), mark=rgb(43,125,179);
  const levels=Array.from({length:256},(_,j)=>rgb(255-j,255-j,255-j));
  const box=(x,y,w,h,c)=>{
    for (let i=y; i<y+h; i++) pixels.fill(c,i*W+x,i*W+x+w);
  };
  let key="";
  const background=(page,flags,n)=>{
    const fill=(x,y,letter)=>{
      const index=(page.face*95+letter.charCodeAt(0)-32)*128;
      for(let i=0;i<16;i++) for(let j=0;j<8;j++)
        pixels[(y+i)*W+x+j]=levels[glyphs[index+8*i+j]];
    };
    const line=(y,text)=>{
      const row=text.slice(-72);
      for(let j=0;j<row.length;j++) fill(80+8*j,y,row[j]);
      box(80+8*row.length,y+17,4,3,here);
    };
    pixels.fill(back);
    if(flags&32) {pixels.fill(white); return;}
    if(flags&24) {box(0,0,800,52,(flags&16)?flag:ok); return;}
    const focus=flags&2, shift=flags&4;
    box(0,0,800,52,focus?ink:message);
    box(60,60,650,41,paper);
    box(60,127,650,58,focus?ok:edge);
    box(63,130,644,52,paper);
    line(143,page.answer.slice(0,n));
    if(!focus){
      box(60,218,650,81,paper);
      [68,224,248,272].forEach((y,j)=>line(y,page.message.slice(64*j,64*(j+1))));
      box(61,90,2,4,mark); box(708,90,2,4,mark);
      return;
    }
    line(68,"");
    page.positions.forEach(([x,y],i)=>{
      const k=page.keyboard[i];
      box(x-12,y-12,25,25,edge); box(x-11,y-11,23,23,paper);
      if(k===49){
        box(x-9,y-9,19,19,ok); box(x-6,y-2,12,4,paper); box(x+3,y-6,3,12,paper);
      } else if(k===48){
        box(x-9,y-9,19,19,shift?flag:ink);
        box(x-1,y-6,3,12,paper); box(x-4,y-6,9,3,paper);
      } else fill(x-4,y-8,(shift?page.upper:page.normal)[k]);
    });
  };
  const frame=(pageId,j)=>{
    const p=pages[pageId];
    if(!p||j<0||j>=p.ticks||!Number.isInteger(j)) throw new Error("Bad frame");
    const get=k=>p.trace.getUint16(j*10+2*k,true);
    const x=get(0),y=get(1),flags=get(2),n=get(3),attempts=get(4);
    if(x<4||x>=796||y<4||y>=446||n>p.answer.length) throw new Error("Invalid record");
    const next=[pageId,flags&62,n].join("/");
    if(next!==key) {background(p,flags,n); key=next;}
    screen.set(layer);
    const top=new Uint32Array(screen.buffer);
    for(let i=y-4;i<=y+4;i++) top.fill(flags&1?red:blue,i*W+x-4,i*W+x+5);
    return {pixels:screen,x,y,flags,n,attempts};
  };
  return {pages,frame};
};
