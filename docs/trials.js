"use strict";

// Values are editorial cue points on two independently recorded camera clocks.
// Stages share a duration. Playback never stretches one movement to match the other.
(() => {
  const chapters = {
    hang: [
      ["Grasp", 12.2, 7.7, 8, "The fingers grasp the mug by its body, leaving the handle free."],
      ["Lift", 23.3, 15.9, 8, "Watch the gap between the lower peg and the mug as the wrist raises the handle."],
      ["Release", 42.25, 28.8, 7, "Watch the handle settle on the peg as the fingers let go."]
    ],
    cap: [
      ["Barrel", 25.6, 24.5, 9, "The hand on the right of each image lifts the barrel and holds it in the air."],
      ["Cap", 60.7, 59.3, 9, "The free hand lifts the cap and turns it toward the barrel."],
      ["Fit", 100.1, 96.4, 11, "The wrists line up the two parts. The cap stays on as the fingers open."]
    ],
    place: [
      ["Approach", 1.1, 0.15, 7, "The hand lowers the pipette toward the transparent tube."],
      ["Withdraw", 15.5, 13.1, 6, "The tip clears the tube before the wrist moves sideways."],
      ["Position", 20.7, 18.2, 8, "Follow the tip as the wrist lowers it toward the paper cup."]
    ]
  };
  const modal = $("#trials");
  const choose = $$(".duet-tabs button",modal);
  const panels = $$("figure",modal);
  const players = panels.map(el => $("video",el));
  const button = $("#duet-toggle");
  const range = $("#duet-seek");
  const state = $("#duet-loading");
  const speed = $("#duet-speed");
  const zoom = $("#duet-zoom");
  const phases = $("#duet-phases");
  let task = "hang", stage = 2, magnified = true;
  let films = [], starts = [], duration = 0;
  let playing = false, resume = false, dragging = false, autostart = false, hold = false;
  let token = 0, raf = 0, loading = false, failed = false;
  let backing = null;
  const clock = seconds => {
    const deci = Math.floor((seconds + .00001) * 10);
    return time(deci / 10) + "." + deci % 10;
  };

  function status(active, text) {
    state.textContent = text || "Loading recordings…";
    state.hidden = !active;
  }
  function ui() {
    $("use",button).setAttribute("href",playing ? "#pause" : "#play");
    const ended = +range.value >= duration - .04;
    button.setAttribute("aria-label",playing ? "Pause both trials" :
      failed ? "Retry both trials" : ended ? "Replay both trials" : "Play both trials");
  }
  function paint(at) {
    const progress = Math.min(duration, Math.max(0, at));
    range.value = progress;
    range.setAttribute("aria-valuetext",progress.toFixed(1) + " of " + duration + " seconds");
    $("#duet-clock").textContent = progress.toFixed(1) + " / " + duration + " s";
    players.forEach((v,i) => {
      const point = loading || dragging ? starts[i] + progress : v.currentTime;
      $("output",panels[i]).textContent = clock(point);
      v.style.transform = magnified ? window.trialFraming(films[i].key, point) : "none";
    });
  }
  function pause() {
    playing = autostart = false;
    token++;
    cancelAnimationFrame(raf);
    players.forEach(v => v.pause());
    ui();
  }
  function fail() {
    if (!modal.open) return;
    failed = true;
    pause();
    status(true,"Playback paused. Press play to retry.");
  }
  function advance() {
    if (!playing || !modal.open) return;
    if (document.hidden) return pause();
    const offsets = players.map((v,i) => v.currentTime - starts[i]);
    const earlier = Math.min(...offsets);
    paint(earlier);
    if (earlier >= duration - .015 || players.some(v=>v.ended)) {
      pause();
      paint(duration);
      ui();
      return;
    }
    if (Math.abs(offsets[0]-offsets[1]) > .16 || players.some(v=>v.readyState < 2)) {
      seek(Math.max(0,earlier),true);
      return;
    }
    raf = requestAnimationFrame(advance);
  }
  function play() {
    if (!modal.open || playing || dragging) return;
    if (failed) return change(task,stage,true);
    if (loading) { autostart = true; return; }
    if (+range.value > duration - .04) return seek(0,true);
    const current = ++token;
    playing = true;
    autostart = false;
    ui();
    players.forEach(v => { v.playbackRate = +speed.value; });
    Promise.all(players.map(v => v.play())).then(() => {
      if (current === token && playing) raf = requestAnimationFrame(advance);
    }).catch(() => {
      if(current === token && modal.open) {
        pause();
        status(true, "Press play to watch both trials.");
      }
    });
  }
  function ready() {
    if (!modal.open || !loading || failed) return;
    if (players.some((v,i) => v.readyState < 2 || v.seeking ||
        Math.abs(v.currentTime - starts[i] - +range.value) > .085)) return;
    loading = false;
    status(false);
    paint(+range.value);
    ui();
    if (autostart) play();
  }
  function seek(offset,run) {
    pause();
    loading = true;
    autostart = run;
    const current = token;
    const point = Math.max(0,Math.min(duration,offset));
    players.forEach((v,i) => { v.currentTime = starts[i]+point; });
    paint(point);
    ui();
    if (!dragging) {
      window.setTimeout(() => {
        if (current === token && modal.open && loading && !failed) status(true);
      }, 380);
    }
    ready();
  }
  function change(key,index,force=false) {
    pause();
    dragging = hold = failed = false;
    const reload = force || key !== task || !players[0].hasAttribute("src");
    task = key;
    stage = index;
    films = [key, key+"-alt"].map(k => footage.find(f => f.key===k));
    const [,a,b,span,note] = chapters[key][stage];
    starts=[a,b];
    duration=span;
    range.max=span;
    $("#duet-caption").textContent=note;
    choose.forEach(el => el.setAttribute("aria-pressed",String(el.dataset.trials===key)));
    $$("button",phases).forEach((el,i) => {
      el.setAttribute("aria-pressed",String(i===stage));
      el.textContent=chapters[key][i][0];
    });
    status(false);
    if (reload) {
      players.forEach((v,i)=>{
        v.poster=films[i].poster;
        v.preload="auto";
        v.src=films[i].src;
        v.muted=true;
        v.setAttribute("aria-label",films[i].description+" Trial "+(i+1)+".");
      });
    }
    seek(0,!motion.matches);
  }
  function open(key,startStage) {
    dropPreview();
    backing=viewer.open && viewVideo ? viewVideo : movie;
    resume=!backing.paused;
    backing.pause();
    modal.showModal();
    modal.scrollTop=0;
    speed.value=1;
    change(key,startStage ?? (key==="place"?1:2),true);
  }
  $("#compare-trials").onclick=e=>open(e.currentTarget.dataset.startTask||"hang");
  $("#duet-open").onclick=()=>{
    const f=footage[currentModal];
    const key=scoreSource(f.key);
    const t=viewVideo.currentTime;
    const i=f.key===key?1:2;
    const distances=chapters[key].map(c=>Math.abs(t-c[i]-c[3]/2));
    open(key,distances.indexOf(Math.min(...distances)));
  };
  for (let n=0;n<3;n++) {
    const b=document.createElement("button");
    b.type="button";
    b.onclick=()=>change(task,n);
    phases.append(b);
  }
  choose.forEach(el=>el.onclick=()=>change(el.dataset.trials,el.dataset.trials==="place"?1:2));
  const togglePlayback=()=>{
    if (!loading) status(false);
    if(playing || autostart && loading) pause();
    else play();
  };
  button.onclick=togglePlayback;
  speed.onchange=()=>players.forEach(v=>v.playbackRate=+speed.value);
  zoom.onclick=()=>{
    magnified=!magnified;
    zoom.setAttribute("aria-pressed",String(magnified));
    $("span",zoom).textContent=magnified?"Full view":"Close-up";
    paint(+range.value);
  };
  range.onpointerdown=()=>{
    dragging=true;
    hold=playing;
    pause();
  };
  range.oninput=()=>seek(+range.value,false);
  function release() {
    if(!dragging) return;
    dragging=false;
    seek(+range.value, hold);
    hold=false;
  }
  range.addEventListener("pointerup",release);
  range.addEventListener("pointercancel",release);
  range.addEventListener("change",release);
  range.addEventListener("blur",release);
  players.forEach((v,i) => {
    v.addEventListener("loadedmetadata",()=>{
      if (loading && modal.open) {
        v.currentTime=starts[i]+ +range.value;
        ready();
      }
    });
    for (const ev of ["canplay","seeked","loadeddata"]) v.addEventListener(ev,ready);
    v.addEventListener("error",fail);
    v.onclick=togglePlayback;
    $("[data-open-trial]",panels[i]).onclick=()=>{
      const target=films[i];
      const start=starts[i]+ +range.value;
      resume=false;
      pause();
      modal.close();
      showFilm(footage.indexOf(target),false,start);
      playlist=footage;
    };
  });
  $("#trials-close").onclick=()=>modal.close();
  modal.onclick=e=>{if(e.target===modal)modal.close();};
  modal.addEventListener("keydown",e=>{
    if(e.target.matches("select,input,button"))return;
    if(e.code==="Space") {e.preventDefault();togglePlayback();}
  });
  modal.addEventListener("close",()=>{
    pause();
    players.forEach(v=>{v.removeAttribute("src");v.load();});
    loading = dragging = failed = false;
    if(resume && !document.hidden) {
      if(!viewer.open) playIfVisible();
      else if (backing && backing===viewVideo) tryPlay(backing);
    }
    backing=null;
  });
  document.addEventListener("visibilitychange",()=>{if (document.hidden && modal.open) pause();});
})();
