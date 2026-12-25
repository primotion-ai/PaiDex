"use strict";
(()=>{
 const by=id=>document.getElementById(id);
 const section=by("yuheng"),play=by("yu-play"),focus=by("yu-focus"),dot=by("yu-dot");
 // Original vertices of the adjusted progress path in Figure 4.
 const curve=[[155.905, 543.574], [175.734, 543.574], [195.464, 535.143], [215.759, 523.901], [235.674, 516.875], [255.224, 511.254], [276.102, 514.767], [295.803, 509.849], [315.518, 511.254], [334.812, 509.849], [354.522, 508.444], [374.24, 507.039], [395.432, 508.444], [415.042, 502.121], [435.198, 488.771], [454.963, 492.987], [476.425, 489.474], [496.537, 483.15], [516.33, 482.448], [537.062, 485.258], [556.944, 484.555], [576.655, 479.637], [597.99, 467.693], [617.685, 466.99], [637.589, 467.693], [660.022, 469.801], [678.602, 468.396], [697.826, 467.693], [717.53, 467.693], [738.157, 469.801], [757.807, 449.425], [777.52, 466.288], [797.685, 470.503], [817.321, 486.663]];
 const steps=[
 ["Select a rollout","R(τ) = 1","Keep successful trials. Here the robot reaches for the tube, lifts it, grips the cap and removes it.",4800],
 ["Compare keyframes","0% → 100%","Yuheng compares each observation with ordered reference frames. It averages their progress values using the predicted probabilities.",4800],
 ["Measure progress","Φ = P − 0.5σ","Subtract the uncertainty penalty, shown by the shading. Compare the adjusted scores at the two ends of each segment.",5200],
 ["Assign credit","−0.030 → Reject","This segment loses progress. Its gain is below the 0.008 threshold, so it contributes no training loss.",3200],
 ["Weight the gain","+0.145 → 1.58×","This segment advances the task. Its weight is 1 + 4 × 0.145 = 1.58. We cap weights at 1.7.",3500],
 ["Update the policy","Weighted flow matching","Train on the selected segments with their assigned weights. The updated policy collects the next round of trials.",4100]];
 const reduced=matchMedia("(prefers-reduced-motion: reduce)");
 let current=0,elapsed=0,last=0,playing=true,visible=false,raf=0,done=false;
 const tabs=steps.map(([name],i)=>{
   const b=document.createElement("button");b.type="button";
   b.innerHTML="<small>0"+(i+1)+"</small>"+name;
   b.onclick=()=>{done=false;playing=false;choose(i);elapsed=steps[i][3];paint();sync();};
   by("yu-stages").append(b);return b;
 });
 function choose(i){
   current=i;elapsed=0;
   tabs.forEach((b,k)=>{b.setAttribute("aria-pressed",String(i===k));b.style.setProperty("--amount",k<i?"100%":"0%");});
   by("yu-count").textContent="0"+(i+1)+" / 06";
   by("yu-stat").textContent=steps[i][1];
   by("yu-explain").textContent=steps[i][2];
   section.querySelectorAll("[data-region]").forEach(el=>el.style.opacity=Number(el.dataset.region)>i?.88:0);
   paint();
 }
 function paint(){
   const t=Math.min(1,elapsed/steps[current][3]);
   const n=Math.min(3,Math.floor(t*4)), k=Math.min(4,Math.floor(t*5));
   const rect=[[55+n*196.4,85,192,119],[242+k*116.3,271,115,73],null,[433,553,23,35],[736,553,23,35],null][current];
   focus.style.opacity=rect?1:0;
   if(rect) ["x","y","width","height"].forEach((a,j)=>focus.setAttribute(a,rect[j]));
   const p=(curve.length-1)*t,j=Math.min(curve.length-2,Math.floor(p));
   const [x,y]=curve[j].map((a,i)=>a+(p-j)*(curve[j+1][i]-a));
   dot.style.opacity=current===2?1:0;
   dot.setAttribute("cx",x);dot.setAttribute("cy",y);
   by("yu-cover").setAttribute("x",x);by("yu-cover").setAttribute("width",Math.max(0,819-x));
   by("yu-cover").style.opacity=current===2?.89:0;
   by("yu-loop").style.opacity=current===5&&!done?1:0;
   tabs[current].style.setProperty("--amount",100*t+"%");
 }
 function animate(time){
   if(last)elapsed+=Math.min(100,time-last);
   last=time;
   if(elapsed>=steps[current][3]){
     if(current===5){playing=false;done=true;paint();sync();return;}
     choose(current+1);
   }
   paint();raf=requestAnimationFrame(animate);
 }
 function sync(){
   cancelAnimationFrame(raf);last=0;
   const running=playing&&visible&&section.open&&!document.hidden&&!document.querySelector("dialog[open]");
   by("yu-loop").style.animationPlayState=running?"running":"paused";
   play.setAttribute("aria-label",(playing?"Pause":done?"Replay":"Play")+" policy update");
   play.querySelector("use").setAttribute("href",playing?"#pause":"#play");
   if(running)raf=requestAnimationFrame(animate);
 }
 play.onclick=()=>{if(done){done=false;choose(0);}else if(!playing && elapsed>=steps[current][3]){choose(current);}playing=!playing;sync();};
 section.ontoggle=sync;
 new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;sync();},{threshold:0}).observe(section.querySelector(".yu-art"));
 document.addEventListener("visibilitychange",sync);
 new MutationObserver(sync).observe(document.body,{subtree:true,attributes:true,attributeFilter:["open"]});
 if(reduced.matches){playing=false;done=true;choose(5);elapsed=steps[5][3];paint();}else choose(0);
 function link(){if(location.hash==="#yuheng") section.open=true;}
 window.addEventListener("hashchange",link);link();sync();
})();
