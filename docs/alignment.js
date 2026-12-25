"use strict";
(() => {
  const board = document.getElementById("alignment");
  const id = suffix => document.getElementById("align-" + suffix);
  const movie = id("film"), select = id("start"), scrub = id("step");
  const groups = captionCollection.find(c => c.slug === "packaging").segments;
  const chain = Array.from(board.querySelectorAll("[data-window-start]"));
  const tabs = Array.from(board.querySelectorAll("[data-align]"));
  const A = groups[0], B = groups[1], end = B.end_us, span = end - A.start_us;
  const cursor = board.querySelector(".align-active-window");
  const count = A.frames+B.frames;
  const fps = 30;
  // Every frame in this continuous pair has a verified 30 Hz exposure timestamp.
  const firstTick = Math.round(A.start_us*fps/1e6);
  const tick = frame => Math.round((firstTick+frame)*1e6/fps);
  const time = frame => (tick(frame)/1e6).toFixed(3) + " s";
  const part = frame => tick(frame) < B.start_us ? 0 : 1;
  const letter = frame => "AB"[part(frame)];
  const percent = x => 100*x/span + "%";
  const starts = Array.from({length:count-32}, (_, j) => j)
    .filter(j => tick(j)%200000 === 0);
  const factors = [0.25, 0.5, 1];
  let start = starts[Number(select.value)], step = 0, field = "left_hand", speed = 0;
  let ready = false, running = false, visible = false, active = false, tickId = 0;
  const visibleMarks = Array.from({length:32}, () => {
    const cell = document.createElement("i");
    board.querySelector(".align-split").appendChild(cell);
    return cell;
  });
  board.style.setProperty("--split", percent(B.start_us-A.start_us));
  function showField(){
    const caption = groups[part(start)];
    for(const tab of tabs) tab.setAttribute("aria-pressed", String(tab.dataset.align===field));
    id("exact").textContent = caption[field];
  }
  function prompt() {
    const index = part(start), caption = groups[index];
    const words = [caption.scene, caption.left_hand, caption.right_hand].join(" ").trim().split(/\s+/).length;
    id("source").textContent = "Input caption " + letter(start);
    id("source").dataset.part = letter(start);
    id("at").textContent = time(start);
    id("title").textContent = caption.title;
    id("caption").dataset.at = String(index);
    id("caption").textContent = "Read all " + words + " words ↗";
    showField();
    select.setAttribute("aria-valuetext", time(start));
    chain.forEach(b=>b.setAttribute("aria-pressed", String(tick(start)===Math.round(Number(b.dataset.windowStart)*1e6))));
    cursor.style.left = percent(tick(start)-A.start_us);
    cursor.style.width = percent(tick(start+32)-tick(start));
    visibleMarks.forEach((cell,j) => { cell.dataset.part = letter(start+j+1); });
    const numA = visibleMarks.filter(c=>c.dataset.part==="A").length;
    const text = board.querySelector(".align-summary");
    const bold = document.createElement("strong");
    bold.textContent = "Caption " + letter(start) + " supplies the prompt.";
    text.replaceChildren(bold, numA===0 || numA===32 ?
      " The observation and all 32 future frames lie in " + letter(start) + "." :
      " Of the next 32 frames, " + numA + " fall in A and " + (32-numA) + " in B. Coverage stays continuous.");
  }
  function display(n) {
    step = n;
    id("tag").textContent = letter(start+n) + " · " + (n ? "Action " + n : "Observation");
    id("tag").dataset.part = letter(start+n);
    id("seconds").textContent = time(start+n);
    id("counter").textContent = String(n).padStart(2,"0") + " / 32";
    scrub.value = n;
    scrub.setAttribute("aria-valuetext", (n?"Action "+n:"Observation")+" at "+time(start+n));
    cursor.firstElementChild.style.left = n*100/32 + "%";
    visibleMarks.forEach((cell,j) => { cell.dataset.active = String(j===n-1); });
  }
  function button() {
    id("play").querySelector("use").setAttribute("href",running?"#pause":"#play");
    id("play").setAttribute("aria-label",(running?"Pause":"Play")+" the action window");
  }
  function at(n) {
    display(n);
    if(ready) movie.currentTime = (tick(start+n)-tick(0))/1e6 + .002;
    else movie.preload="auto";
  }
  function pause(){
    running=false;
    movie.pause();
    cancelAnimationFrame(tickId);
    button();
  }
  function setObservation(idx, play=false) {
    active=true;
    pause();
    select.value = idx;
    start = starts[Number(idx)];
    prompt();
    at(0);
    if(play && ready) begin();
  }
  function begin() {
    active=true;
    if(!ready){movie.preload="auto"; running=true;button();return;}
    if(step===32) at(0);
    movie.playbackRate=factors[speed];
    running=true;
    button();
    movie.play().catch(pause);
    function sync() {
      if(!running)return;
      if(!movie.seeking){
        const n = Math.min(32,Math.max(0,Math.floor(movie.currentTime*fps+.00005)-start));
        if(n===32){pause();at(32);return;}
        if(n!==step)display(n);
      }
      tickId=requestAnimationFrame(sync);
    }
    tickId=requestAnimationFrame(sync);
  }
  movie.onloadedmetadata=()=>{
    ready=true;
    at(step);
    if(running)begin();
  };
  movie.onended=()=>{pause();at(32);};
  movie.onerror=()=>{pause();id("tag").textContent="Video unavailable";};
  id("play").onclick=()=>{if(running){pause();at(step);}else begin();};
  id("rate").onclick=()=>{
    speed=(speed+1)%factors.length;
    movie.playbackRate=factors[speed];
    id("rate").textContent=factors[speed]+"×";
  };
  select.oninput=()=>setObservation(Number(select.value));
  let drag = null;
  function dragStart(e) {
    const box = select.getBoundingClientRect();
    const scale = (e.clientX-box.left)/box.width;
    return A.start_us + scale * span;
  }
  function nudge(t) {
    const pos=Math.max(0,Math.min(starts.length-1,Math.round((t-tick(starts[0]))/200000)));
    if(starts[pos]!==start)setObservation(pos);
  }
  select.addEventListener("pointerdown",e=>{
    if(!e.isPrimary || e.button!==0)return;
    e.preventDefault();
    const t=dragStart(e);
    drag={id:e.pointerId, offset:t>=tick(start) && t<=tick(start+32) ? t-tick(start):0};
    select.focus({preventScroll:true});
    select.setPointerCapture(e.pointerId);
    nudge(t-drag.offset);
  });
  select.addEventListener("pointermove",e=>{
    if(drag && drag.id===e.pointerId)nudge(dragStart(e)-drag.offset);
  });
  select.addEventListener("lostpointercapture",()=>{drag=null;});
  scrub.oninput=()=>{active=true;pause();at(Number(scrub.value));};
  chain.forEach(b=>b.onclick=()=>{
    const i=starts.findIndex(s=>tick(s)===Math.round(Number(b.dataset.windowStart)*1e6));
    setObservation(i,!matchMedia("(prefers-reduced-motion: reduce)").matches);
  });
  tabs.forEach(b=>b.onclick=()=>{field=b.dataset.align;showField();});
  id("caption").addEventListener("click",pause);
  new IntersectionObserver(([e],obj)=>{
    if(!e.isIntersecting)return;
    movie.preload="auto";
    obj.disconnect();
  },{rootMargin:"540px"}).observe(movie);
  new IntersectionObserver(([e])=>{
    visible=e.isIntersecting;
    if(!visible)pause();
    if(visible && !active && !document.hidden && !document.querySelector("dialog[open]") &&
      !matchMedia("(prefers-reduced-motion: reduce)").matches)begin();
  },{threshold:.55}).observe(movie);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
  new MutationObserver(()=>{if(document.querySelector("dialog[open]"))pause();})
    .observe(document.body,{subtree:true,attributes:true,attributeFilter:["open"]});
  movie.muted=true;
  prompt();display(0);button();
})();
