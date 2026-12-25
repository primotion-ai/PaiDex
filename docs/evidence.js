"use strict";
(()=>{
 const by=id=>document.getElementById(id);
 const still=matchMedia("(prefers-reduced-motion: reduce)");
 const rates=by("caption-results");
 let format="dense";
 rates.innerHTML=["Hand selection","Target selection"].map(title=>
   '<div class="mini-bars"><div class="measure">'+title+'<b></b></div>'+
   ['Task-level training','Dense training'].map(name=>'<div class="track"><span></span><strong aria-label="'+name+'"></strong></div>').join("")+'</div>').join("");
 function bars(reset=false){
   const targets=passRates[format];
   Array.from(rates.children).forEach((card,i)=>{
     const [a,b]=targets[i];
     const label=card.querySelector("b");
     label.textContent="+"+(b-a).toFixed(2)+" pp";
     card.querySelectorAll(".track").forEach((row,j)=>{
       const value=targets[i][j],bar=row.firstElementChild;
       if(reset&&!still.matches){bar.style.transition="none";bar.style.width="0%";void bar.offsetWidth;bar.style.transition="";}
       bar.style.width=(value/60*100)+"%";
       row.lastElementChild.textContent=value.toFixed(2)+"%";
       row.lastElementChild.setAttribute("aria-label",(j?"Dense":"Task-level")+" training "+value.toFixed(2)+"%");
     });
     if(!still.matches)label.animate([{opacity:.15,transform:"translateY(4px)"},{opacity:1,transform:"none"}],{duration:520,delay:260,fill:"backwards"});
   });
 }
 bars();
 by("gain-replay").onclick=()=>bars(true);
 for(const b of by("prompt-toggle").children)b.onclick=()=>{
   pressed(by("prompt-toggle"),b);
   const again=format===b.dataset.format;
   format=b.dataset.format;bars(again);
 };
 const key=by("curve-key"), grid=by("curve-grid"), slider=by("epoch-range"), play=by("scale-play");
 const before=by("plot-copy").textContent.trim();
 const labels=[["20,000 h","50,000 h","100,000 h","200,000 h"],["Paidex-2B","Paidex-4B","Paidex-9B"]];
 const x=u=>43+u*.0338,y=v=>12+v*.0182;
 const line=(path,cls)=>'<path class="'+cls+'" d="'+path+'"/>';
 const text=(a,b,t,anchor="middle")=>'<text x="'+a+'" y="'+b+'" text-anchor="'+anchor+'">'+t+'</text>';
 let mode=0,highlight=-1,epoch=1,playing=false,raf=0,last=0,visible=false,touched=false;
 const min=2/15;
 function chart(side){
   const heading=side?"Mean selection pass rate ↑":"Mean trajectory error ↓";
   const ticks=side?[15,20,25,30,35,40,45,50]:mode?[4.5,5,5.5,6,6.5,7]:[4,4.5,5,5.5,6,6.5,7];
   const bounds=side?[15,50]:mode?[4.1,7.4]:[3.75,7.4];
   const id="plot-mask-"+side;
   let svg='<defs><clipPath id="'+id+'"><rect class="reveal" width="390" height="205"/></clipPath></defs>';
   for(const t of ticks){
     const h=y(10000*(bounds[1]-t)/(bounds[1]-bounds[0]));
     svg+=line("M43 "+h+"H381","rule")+text(36,h+4,side?t+"%":t.toFixed(1),"end");
   }
   for(const t of [.2,.4,.6,.8,1])svg+=text(x((t-.1)/.9*10000),214,t.toFixed(1));
   svg+=line("M43 12V194H381","axis");
   const paths=scalingCurves[mode].map(row=>{
     const pts=row[1+side].map(([u,v])=>x(u).toFixed(2)+","+y(v).toFixed(2)).join(" ");
     return '<polyline points="'+pts+'" stroke="'+row[0]+'"/>';
   }).join("");
   svg+='<g opacity=".12">'+paths+'</g><g clip-path="url(#'+id+')">'+paths+'</g><path class="hair" d="M0 12V194"/>';
   svg+=scalingCurves[mode].map(row=>'<circle r="3.8" fill="'+row[0]+'"/>').join("");
   return '<div><strong>'+heading+'</strong><small>'+(side?"Hand and target selection · %":"Mean of minADE@20 and minFDE@20 · cm")+'</small><svg role="img" aria-label="'+heading+' across one epoch" viewBox="0 0 394 224">'+svg+'</svg></div>';
 }
 function point(path,u){
   let lo=0,hi=path.length-1;
   while(hi-lo>1){const m=(hi+lo)>>1;if(path[m][0]<u)lo=m;else hi=m;}
   const [a,b]=path[lo],[c,d]=path[hi];
   return b+(d-b)*Math.min(1,Math.max(0,(u-a)/(c-a)));
 }
 let plots=[];
 function draw(value){
   epoch=Math.min(1,Math.max(min,value));
   slider.value=epoch;
   by("epoch-now").textContent="Epoch "+epoch.toFixed(2);
   const u=(epoch-.1)/.9*10000;
   plots.forEach(({clip,hair,dots},i)=>{
     clip.setAttribute("width",x(u)+.1);
     hair.setAttribute("transform","translate("+x(u)+" 0)");
     dots.forEach((dot,k)=>{
       dot.setAttribute("cx",x(u));dot.setAttribute("cy",y(point(scalingCurves[mode][k][1+i],u)));
     });
   });
 }
 function focusCurve(idx){
   highlight=idx;
   Array.from(key.children).forEach((b,k)=>b.setAttribute("aria-pressed",String(k===idx)));
   plots.forEach(({lines,dots})=>lines.forEach((p,k)=>{
     const alpha=idx<0||k===idx?1:.15;
     p.style.opacity=alpha;dots[k].style.opacity=alpha;p.style.strokeWidth=idx===k?3.8:2.5;
   }));
 }
 function render(){
   key.replaceChildren();
   labels[mode].forEach((label,k)=>{
     const b=document.createElement("button");b.type="button";b.textContent=label;
     b.style.setProperty("--series",scalingCurves[mode][k][0]);
     b.title="Highlight "+label+" in both charts";
     b.onclick=()=>focusCurve(k===highlight?-1:k);key.append(b);
   });
   grid.innerHTML=chart(0)+chart(1);
   plots=Array.from(grid.querySelectorAll("svg"),svg=>({
     clip:svg.querySelector("rect"),hair:svg.querySelector(".hair"),
     dots:svg.querySelectorAll("circle"),lines:svg.querySelectorAll("g[clip-path] polyline")
   }));
   focusCurve(-1);draw(1);
   by("plot-copy").textContent=mode?"At the final checkpoint, Paidex-9B follows paired instructions more reliably than Paidex-4B despite similar trajectory errors. All three models use the same data volume.":before;
   by("scale-ref").href="Paidex.pdf?v=1a3a69e56b8e#page="+(8+mode);
   by("scale-ref").textContent="Fig. "+(mode+7)+" ↗";
 }
 function tick(t){
   if(last)draw(epoch+(1-min)*Math.min(90,t-last)/6200);
   last=t;
   if(epoch>=1){playing=false;sync();return;}
   raf=requestAnimationFrame(tick);
 }
 function sync(){
   cancelAnimationFrame(raf);last=0;
   if(playing&&visible&&!document.hidden&&!document.querySelector("dialog[open]"))raf=requestAnimationFrame(tick);
   play.querySelector("use").setAttribute("href",playing?"#pause":"#play");
   play.setAttribute("aria-label",(playing?"Pause":epoch===1?"Replay":"Play")+" scaling curves");
 }
 function start(){touched=true;draw(min);playing=true;sync();}
 play.onclick=()=>{touched=true;if(epoch===1)return start();playing=!playing;sync();};
 slider.oninput=()=>{touched=true;playing=false;draw(+slider.value);sync();};
 slider.onkeydown=e=>{
   if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();playing=false;touched=true;draw(epoch+(e.key==="ArrowLeft"?-.01:.01));sync();}
 };
 for(const b of by("scale-tabs").children)b.onclick=()=>{
   pressed(by("scale-tabs"),b);mode=Number(b.dataset.plot==="model-scale");
   render();if(!still.matches)start();else {playing=false;sync();}
 };
 render();
 new IntersectionObserver(([e])=>{
   visible=e.isIntersecting&&e.intersectionRatio>=.18;
   if(visible&&!touched&&!still.matches)start();else sync();
 },{threshold:[0,.18]}).observe(grid);
 new IntersectionObserver(([e],obs)=>{
   if(e.isIntersecting){bars(true);obs.disconnect();}
 },{threshold:.35}).observe(rates);
 document.addEventListener("visibilitychange",sync);
 new MutationObserver(sync).observe(document.body,{subtree:true,attributes:true,attributeFilter:["open"]});
 still.addEventListener("change",()=>{if(still.matches){playing=false;draw(1);sync();}});
})();
