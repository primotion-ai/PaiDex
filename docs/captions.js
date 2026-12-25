"use strict";
const PaidexTracks = new Map();
(() => {
  const clips = captionCollection;
  const id = (n) => document.getElementById(n),
    many = (s) => Array.from(document.querySelectorAll(s));
  const video = id("cap-film"),
    seek = id("cap-seek"),
    rail = id("roll"),
    list = id("cap-scenes");
  const library = id("cap-library"),
    room = id("film-dialog"),
    frame = video.parentElement;
  const play = id("cap-play"),
    rate = id("cap-rate"),
    loop = id("cap-loop");
  const pad = (x) => String(x).padStart(2, "0");
  const seconds = (us) => us / 1000000;
  const stamp = (us) => seconds(us).toFixed(2);
  const art = (clip, n = 0) => "assets/egostand/" + clip.segments[n].stem + ".jpg";
  const glyph = (n) => '<svg aria-hidden="true"><use href="#' + n + '"/></svg>';
  const fields = ["scene", "left_hand", "right_hand"];
  const labels = ["Scene", "Left hand", "Right hand"];
  const records = clips.flatMap((c, i) => c.segments.map((s, j) => ({ c, i, j, s })));
  const prefersStill = window.matchMedia("(prefers-reduced-motion: reduce)");
  let recording = -1,
    chapter = -1,
    wanted = !prefersStill.matches,
    repeated = true,
    visible = false,
    speed = 1;
  let origin = 0,
    span = 0,
    jump = null,
    timer,
    tickHandle,
    copyHandle;
  const clip = () => clips[recording],
    segment = () => clip().segments[chapter];
  const content = (s) => fields.map((k) => s[k]);
  const count = (s) => content(s).join(" ").trim().split(/\s+/).length;
  const trackToggle = id("cap-track");
  const chart = id("wrist-panel");
  const traceSeek = id("trace-seek");
  const poseCanvas = id("cap-pose");
  const context = poseCanvas.getContext("2d");
  const palette = ["#ffcf69", "#ff715a"];
  const handBones = [
    [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16], [0, 17, 18, 19, 20], [5, 9, 13, 17],
  ];
  let overlay = false;
  let track = null;
  let whichFrame = -1;
  let chartLimit = 0;
  let sourceVersion = 0;
  let lastVideoFrame;
  // Offsets into the verbatim hand fields, in the order of the three observed bookmarks.
  const excerpts = {"spray-bottle-1":[["R",15,31],["R",234,47],["R",303,52]],"spray-bottle-2":[["L",94,36],["R",216,32],["R",314,54]],"onion-1":[["L",114,27],["R",251,50],["R",106,46]],"onion-2":[["L",74,35],["R",53,31],["R",88,39]],"packing-tape-1":[["R",15,47],["L",109,40],["R",182,49]],"dropper-1":[["R",71,51],["R",138,42],["R",182,55]],"dropper-2":[["L",27,51],["R",128,26],["R",307,44]],"grid-fold-1":[["L",17,38],["R",97,26],["L",198,35]],"packaging-1":[["R",153,41],["L",218,40],["L",342,44]],"packaging-2":[["L",14,43],["L",96,47],["R",203,47]],"blue-cloth-1":[["L",17,49],["L",76,48],["L",164,44]],"gift-wrap-1":[["L",62,34],["R",59,49],["R",179,41]],"screwdriver-1":[["L",75,51],["R",153,34],["R",290,44]],"eggshell-1":[["R",86,35],["R",190,38],["R",414,58]],"bag-opening-1":[["L",91,28],["R",166,33],["R",203,18]],"woven-mat-1":[["L",147,29],["R",80,48],["R",305,42]],"woven-mat-2":[["R",15,43],["L",127,20],["R",243,40]],"folded-tissue-1":[["L",14,62],["R",141,54],["R",15,36]],"grid-paper-1":[["L",87,52],["R",131,43],["R",230,33]],"gear-housing-1":[["R",15,43],["R",157,41],["R",230,32]],"drawstring-1":[["L",116,44],["R",237,37],["R",160,35]],"dish-soap-1":[["L",69,29],["R",70,47],["R",150,37]],"cable-tie-1":[["L",25,37],["R",71,29],["R",102,39]],"green-cloth-1":[["L",89,47],["R",123,34],["R",258,34]],"green-cloth-2":[["R",18,46],["L",160,24],["L",249,37]],"cardboard-box-1":[["L",27,63],["R",141,39],["L",231,33]],"steel-bowls-1":[["L",27,48],["L",109,40],["R",186,39]],"tea-leaves-1":[["R",81,34],["L",181,71],["L",405,44]],"white-scoop-1":[["L",172,35],["R",146,41],["R",285,31]],"sorting-cloths-1":[["L",14,39],["L",197,31],["R",312,39]],"packing-a-cap-1":[["R",15,32],["L",105,27],["L",217,37]]};
  let activePhrase = -1;
  const phraseBar = id("phrase-seek");
  function preparePhrases(){
    activePhrase=-1;
    const s=segment(), stops=interactionFrames[s.stem];
    phraseBar.replaceChildren();
    stops.forEach(([k,name],n)=>{
      const button=document.createElement("button");
      button.type="button";
      button.setAttribute("aria-label","Inspect "+name+" at frame "+(k+1));
      button.title=name;
      button.onclick=()=>goFrame(k);
      const edge=n===2?s.frames:(k+stops[n+1][0]+1)>>1;
      const prev=n===0?0:(stops[n-1][0]+k+1)>>1;
      button.style.flex=String(edge-prev);
      phraseBar.append(button);
    });
    displayPhrase(0);
  }
  function displayPhrase(k) {
    const s=segment(), stops=interactionFrames[s.stem];
    const n=stops.reduce((a,b,i)=>Math.abs(k-b[0])<=Math.abs(k-stops[a][0])?i:a,0);
    if(n===activePhrase)return;
    activePhrase=n;
    const [side,start,len]=excerpts[s.stem][n];
    const left=side==="L", value=left?s.left_hand:s.right_hand;
    const text=value.slice(start,start+len);
    id("phrase-side").textContent=left?"Left hand":"Right hand";
    id("phrase-side").parentElement.parentElement.dataset.side=side;
    id("phrase-stage").textContent=stops[n][1];
    id("phrase-num").textContent="0"+(n+1)+" / 03";
    id("phrase-text").textContent="“"+text+"”";
    for(const [isLeft,field] of [[true,"field-left"],[false,"field-right"]]){
      const el=id(field);
      if(isLeft!==left){el.textContent=isLeft?s.left_hand:s.right_hand;continue;}
      const mark=document.createElement("mark");
      mark.textContent=text;
      el.replaceChildren(value.slice(0,start),mark,value.slice(start+len));
    }
    Array.from(phraseBar.children).forEach((b,j)=>{
      b.setAttribute("aria-pressed",String(j===n));
      guide.children[j]?.classList.toggle("now",j===n);
    });
  }
  const guide = id("frame-guide");
  const stepBack = id("step-back"), stepNext = id("step-next");
  const framePosition = id("frame-position");
  function goFrame(index) {
    if (!track) return;
    wanted = false;
    schedule();
    const k = Math.max(0, Math.min(index, track.t.length - 1));
    // Keep the actual image in sight when the frame guide sits below the fold.
    const top = document.querySelector("header").getBoundingClientRect().bottom;
    const anchor = frame.getBoundingClientRect();
    if (anchor.top < top - 2 && !room.open && getComputedStyle(frame).position !== "sticky") {
      const guideBottom = guide.getBoundingClientRect().bottom - anchor.top;
      if (guideBottom <= innerHeight - top - 12) {
        window.scrollBy({top:anchor.top - top - 10, behavior:"instant"});
      }
    }
    // Seek inside the presentation interval. Some decoders round exact frame boundaries down.
    const start = k ? track.t[k] : 0;
    const end = track.t[k + 1] ?? (span * 1e6);
    const t = (start + Math.min(1500, (end - start) / 4)) / 1e6;
    seekTo(t);
    drawFrame(t, true);
  }
  stepBack.onclick = () => goFrame(whichFrame - 1);
  stepNext.onclick = () => goFrame(whichFrame + 1);
  function writeGuide() {
    const stem = segment().stem;
    guide.replaceChildren();
    interactionFrames[stem].forEach(([k, label], n) => {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.frame = k;
      const slice = document.createElement("span");
      slice.style.backgroundImage = "url(assets/moments-ego/" + stem + ".jpg)";
      slice.style.backgroundPosition = n * 50 + "% 50%";
      slice.setAttribute("aria-hidden", "true");
      b.title = "Pause on frame " + (k + 1);
      b.setAttribute("aria-label", label + ", frame " + (k + 1));
      b.append(slice, label);
      b.onclick = () => goFrame(k);
      guide.append(b);
    });
  }
  function paintHands(p) {
    context.clearRect(0, 0, 960, 728);
    if (!p || !overlay) return;
    for (const hand of [0, 1]) {
      const color = palette[hand];
      const point = (j) => p.slice(hand * 42 + j * 2, hand * 42 + j * 2 + 2);
      context.lineJoin = context.lineCap = "round";
      context.beginPath();
      handBones.forEach(([base, ...joints]) => {
        context.moveTo(...point(base));
        joints.forEach((j) => context.lineTo(...point(j)));
      });
      for (const [colorStroke, width] of [["#221b16b3", 6], [color, 3.2]]) {
        context.strokeStyle = colorStroke;
        context.lineWidth = width;
        context.stroke();
      }
      for (let j = 0; j < 21; ++j) {
        const [x, y] = point(j);
        context.beginPath();
        context.arc(x, y, j % 4 === 0 ? 6.2 : 4.2, 0, 2 * Math.PI);
        context.fillStyle = j % 4 === 0 ? "#fff9eb" : color;
        context.strokeStyle = "#241408be";
        context.lineWidth = 1.6;
        context.fill();
        context.stroke();
      }
    }
  }
  function atFrame(t) {
    let lo = 0;
    let hi = track.t.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (track.t[mid] <= t + 1) lo = mid + 1;
      else hi = mid;
    }
    return Math.max(0, lo - 1);
  }
  const chartX = (k) => 420 * (k === 0 ? 0 : track.t[k]) / (span * 1e6);
  const chartY = (k, h) => 85 - 80 * track.d[k][h] / chartLimit;
  const cm = (mm) => (mm / 10).toFixed(1) + " cm";
  function drawFrame(t, force = false) {
    if (!track) return;
    const k = atFrame(t * 1e6);
    if (!force && k === whichFrame) return;
    whichFrame = k;
    displayPhrase(k);
    framePosition.textContent = (k + 1) + " / " + track.t.length;
    stepBack.setAttribute("aria-disabled", k === 0);
    stepNext.setAttribute("aria-disabled", k === track.t.length - 1);
    if (video.paused || guide.hasAttribute("data-selected")) {
      for (const b of guide.children) {
        if (video.paused && +b.dataset.frame === k) b.setAttribute("aria-current","true");
        else b.removeAttribute("aria-current");
      }
      guide.toggleAttribute("data-selected", video.paused);
    }
    const x = chartX(k);
    traceSeek.value = k;
    const [l, r] = track.d[k].map(cm);
    id("trace-left").textContent = l;
    id("trace-right").textContent = r;
    traceSeek.setAttribute("aria-valuetext", "Frame " + (k + 1) + " of " + track.t.length + ", left " + l + ", right " + r);
    id("trace-hair").setAttribute("transform", "translate(" + x + ",0)");
    for (const [h, side] of ["l", "r"].entries()) {
      const dot = id("trace-" + side);
      dot.setAttribute("cx", x);
      dot.setAttribute("cy", chartY(k, h));
    }
    paintHands(track.p[k]);
    if (room.open) handView.watch(track, k);
  }
  function presentTrack(data) {
    track = data;
    chartLimit = Math.max(10, Math.ceil(Math.max(...track.d.flat()) / 10) * 10);
    traceSeek.max = track.t.length - 1;
    id("trace-max").textContent = "0–" + chartLimit / 10 + " cm from start";
    id("trace-time").textContent = span.toFixed(2) + " s";
    for (const [h, side] of ["l", "r"].entries()) {
      const points = data.d.map((v, k) => chartX(k).toFixed(2) + "," + chartY(k, h).toFixed(2));
      id("wrist-" + side).setAttribute("d", "M" + points.join(" L") + " H420");
    }
    chart.dataset.ready = "true";
    trackToggle.disabled = false;
    for (const b of guide.children) b.disabled = false;
    stepBack.disabled = stepNext.disabled = false;
    drawFrame(video.currentTime, true);
  }
  function loadTrack(stem) {
    const version = ++sourceVersion;
    if (lastVideoFrame != null) video.cancelVideoFrameCallback?.(lastVideoFrame);
    track = null;
    handView.clear();
    whichFrame = -1;
    paintHands(null);
    chart.dataset.ready = "false";
    trackToggle.disabled = true;
    stepBack.disabled = stepNext.disabled = true;
    framePosition.textContent = "—";
    for (const b of guide.children) b.disabled = true;
    if (PaidexTracks.has(stem)) presentTrack(PaidexTracks.get(stem));
    else {
      const script = document.createElement("script");
      script.src = "assets/egostand/" + stem + ".js";
      script.onload = () => {
        if (version === sourceVersion && PaidexTracks.has(stem)) presentTrack(PaidexTracks.get(stem));
        script.remove();
      };
      script.onerror = () => {
        if (version === sourceVersion) id("cap-status").textContent = "Pose data unavailable";
        script.remove();
      };
      document.head.append(script);
    }
    if (video.requestVideoFrameCallback) {
      function onFrame(_time, frame) {
        if (version !== sourceVersion) return;
        drawFrame(frame.mediaTime);
        lastVideoFrame = video.requestVideoFrameCallback(onFrame);
      }
      lastVideoFrame = video.requestVideoFrameCallback(onFrame);
    }
  }
  trackToggle.onclick = () => {
    overlay = !overlay;
    trackToggle.setAttribute("aria-pressed", String(overlay));
    trackToggle.title = overlay ? "Hide projected hand joints" : "Show projected hand joints";
    drawFrame(video.currentTime, true);
  };
  traceSeek.oninput = () => {
    if (!track) return;
    goFrame(+traceSeek.value);
  };
  traceSeek.addEventListener("pointerdown", () => {
    wanted = false;
    schedule();
  });
  traceSeek.addEventListener("keydown", (event) => {
    if (event.key.startsWith("Arrow") || event.key === "Home" || event.key === "End") {
      wanted = false;
      schedule();
    }
  });
  const syncButtons = () => {
    play.innerHTML = glyph(video.paused ? "play" : "pause");
    play.setAttribute("aria-label", video.paused ? "Play interaction" : "Pause interaction");
  };
  function schedule() {
    if (
      wanted &&
      (visible || room.open) &&
      !document.hidden &&
      !library.open &&
      !document.querySelector("dialog[open]:not(#film-dialog)") &&
      jump === null
    ) {
      if (video.paused) video.play().catch(syncButtons);
    } else if (!video.paused) video.pause();
  }
  function follow() {
    if (jump !== null) return;
    const at = origin + Math.round(video.currentTime * 1e6);
    if (video.paused || !video.requestVideoFrameCallback) drawFrame(video.currentTime);
    const progress = Math.max(0, Math.min(1, video.currentTime / span));
    seek.value = progress;
    id("intervals").style.setProperty("--elapsed", (progress * 100) + "%");

    const time = seconds(Math.min(origin + span * 1e6, at)).toFixed(2);
    id("cap-clock").textContent = time + " s";
    seek.setAttribute("aria-valuetext", time + " seconds in the source recording");
  }
  function tick() {
    follow();
    if (!video.paused) tickHandle = requestAnimationFrame(tick);
  }
  function seekTo(t) {
    if (!video.readyState) {
      jump = t;
      return;
    }
    jump = null;
    video.currentTime = t;
    follow();
  }
  video.onloadedmetadata = () => {
    video.playbackRate = speed;
    seekTo(jump ?? 0);
    schedule();
  };
  video.onplay = () => {
    syncButtons();
    cancelAnimationFrame(tickHandle);
    tickHandle = requestAnimationFrame(tick);
  };
  video.onpause = () => {
    syncButtons();
    cancelAnimationFrame(tickHandle);
  };
  video.onended = () => {
    if (repeated) {
      seekTo(0);
      schedule();
    } else {
      const current = records.findIndex((r) => r.i === recording && r.j === chapter);
      const next = records[(current + 1) % records.length];
      select(next.i, next.j);
    }
  };
  video.onseeked = follow;
  video.onerror = () => {
    id("cap-status").textContent = "Video unavailable";
  };
  video.muted = true;
  video.onclick = play.onclick = () => {
    wanted = video.paused;
    schedule();
  };
  rate.onclick = () => {
    speed = speed === 1 ? 0.5 : speed === 0.5 ? 0.25 : 1;
    video.playbackRate = speed;
    rate.textContent = speed + "×";
  };
  function setRepeat(value) {
    repeated = value;
    loop.setAttribute("aria-pressed", String(value));
    loop.querySelector("span").textContent = value ? "Loop segment" : "Auto advance";
    loop.title = value ? "Play the next example when this clip ends" : "Loop this interaction";
  }
  loop.onclick = () => {
    setRepeat(!repeated);
    wanted = true;
    schedule();
  };
  seek.oninput = () => {
    const t = Math.min(span - 0.015, Number(seek.value) * span);
    seekTo(t);
  };
  const setOn = (el, value) => el.setAttribute("aria-pressed", String(value));
  function write(n) {
    chapter = n;
    const s = segment(),
      c = clip();
    const absolute = records.findIndex((r) => r.i === recording && r.j === n);
    id("cap-id").textContent = "Caption " + pad(absolute + 1) + " / " + pad(records.length);
    id("cap-duration").textContent = stamp(s.start_us) + "–" + stamp(s.end_us) + " s";
    id("cap-words").textContent =
      count(s) + " words · " + seconds(s.end_us - s.start_us).toFixed(2) + " s";
    id("cap-status").textContent = "";
    content(s).forEach((v, i) => {
      const target = id(["field-scene", "field-left", "field-right"][i]);
      const phrase = s.focus?.[i - 1];
      const first = phrase ? v.indexOf(phrase) : -1;
      if (first < 0) {
        target.textContent = v;
        return;
      }
      const mark = document.createElement("mark");
      mark.textContent = phrase;
      target.replaceChildren(v.slice(0, first), mark, v.slice(first + phrase.length));
    });
    many("#cap-scenes button").forEach((b, i) => setOn(b, n === i));

    many("#room-chapters button").forEach((b, i) => setOn(b, n === i));
    id("room-title").textContent = c.title + " · " + s.title;
  }
  const focusToggle = id("cap-focus");
  focusToggle.onclick = () => {
    const hidden = id("transcript").classList.toggle("plain");
    setOn(focusToggle, !hidden);
  };
  function chapterButtons(c) {
    list.replaceChildren();
    id("intervals").innerHTML = '<span class="active" style="flex:1"></span>';
    id("room-chapters").replaceChildren();
    c.segments.forEach((s, j) => {
      const row = document.createElement("button");
      row.innerHTML =
        '<span class="shot-idx">' +
        pad(j + 1) +
        '</span><img width="64" height="49" alt="" src="' +
        art(c, j) +
        '"><span class="shot-name">' +
        s.title +
        '</span><span class="shot-time">' +
        stamp(s.start_us) +
        " s</span>";
      row.setAttribute("aria-label", pad(j + 1) + " " + s.title + " " + stamp(s.start_us) + " s");
      row.onclick = () => select(recording, j, true);
      list.append(row);
      const btn = document.createElement("button");
      btn.textContent = pad(j + 1) + " " + s.title;
      btn.onclick = () => select(recording, j, true);
      id("room-chapters").append(btn);
    });
  }
  function centerClip() {
    const selected = rail.children[recording];
    const x = selected.offsetLeft - (rail.clientWidth - selected.clientWidth) / 2;
    rail.scrollTo({ left: x, behavior: prefersStill.matches ? "instant" : "smooth" });
  }
  function select(i, j, explicit = false) {
    if (explicit) {
      wanted = true;
    }
    const c = clips[i],
      changed = recording !== i;
    const selected = c.segments[j];
    const replaceMedia = changed || chapter !== j;
    recording = i;
    origin = selected.start_us;
    span = seconds(selected.end_us - origin);
    video.pause();
    if (changed) {
      id("clip-id").textContent = pad(i + 1) + " / " + clips.length;
      chapterButtons(c);
      [...rail.children].forEach((b, pos) => setOn(b, pos === i));
      centerClip();
    }
    id("cap-name").textContent = c.segments.length > 1 ? c.title : selected.title;
    video.setAttribute("aria-label", "EgoStand · " + selected.title);
    write(j);
    if (replaceMedia) {
      writeGuide();
      preparePhrases();
      jump = 0;
      video.poster = art(c, j);
      video.src = "assets/egostand/" + selected.stem + ".mp4";
      loadTrack(selected.stem);
      video.load();
    } else {preparePhrases();seekTo(0);}
    schedule();
  }
  function goTo(i, j) {
    select(i, j, true);
    setRepeat(true);
    id("folio").scrollIntoView({ block: "start" });
    (list.children.length > 1 ? list.children[j] : play).focus({ preventScroll: true });
  }
  function move(by) {
    const idx = records.findIndex((r) => r.i === recording && r.j === chapter);
    const r = records[(idx + by + records.length) % records.length];
    select(r.i, r.j, true);
    if (!room.open && id("folio").getBoundingClientRect().top < -80) {
      const first = id("folio").getBoundingClientRect().top + window.scrollY;
      const mobile = getComputedStyle(frame).position === "sticky";
      const top = mobile
        ? id("transcript").getBoundingClientRect().top + window.scrollY - frame.offsetHeight - 132
        : first - 100;
      window.scrollTo({ top: Math.max(first - 100, top) });
    }
  }
  id("read-prev").onclick = () => move(-1);
  id("read-next").onclick = () => move(1);
  id("cap-copy").onclick = async () => {
    const s = segment();
    const data = JSON.stringify(
      {
        start_us: s.start_us,
        end_us: s.end_us,
        scene: s.scene,
        left_hand: s.left_hand,
        right_hand: s.right_hand,
      },
      null,
      2,
    );
    let ok = false;
    try {
      await navigator.clipboard.writeText(data);
      ok = true;
    } catch {
      const node = document.createElement("textarea");
      node.value = data;
      node.style.position = "fixed";
      node.style.left = "-9999px";
      document.body.append(node);
      node.select();
      try {
        ok = document.execCommand("copy");
      } catch {}
      node.remove();
    }
    if (!ok) {
      const range = document.createRange();
      range.selectNodeContents(id("transcript"));
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
    }
    const text = id("cap-copy").querySelector("span");
    text.textContent = ok ? "Copied" : "Selected";
    clearTimeout(copyHandle);
    copyHandle = setTimeout(() => (text.textContent = "Copy"), 1800);
  };
  clips.forEach((c, i) => {
    const b = document.createElement("button");
    b.title = c.title;
    b.innerHTML =
      '<img src="' +
      art(c) +
      '" alt="" loading="lazy" width="160" height="90"><span>' +
      c.short +
      "</span>";
    b.onclick = () => select(i, 0, true);
    rail.append(b);
  });
  function scrollState() {
    id("roll-back").disabled = rail.scrollLeft < 2;
    id("roll-next").disabled = rail.scrollLeft >= rail.scrollWidth - rail.clientWidth - 2;
  }
  rail.onscroll = scrollState;
  const shift = (dir) =>
    rail.scrollBy({
      left: dir * (rail.clientWidth - rail.children[0].offsetWidth),
      behavior: prefersStill.matches ? "instant" : "smooth",
    });
  id("roll-back").onclick = () => shift(-1);
  id("roll-next").onclick = () => shift(1);
  window.addEventListener("resize", scrollState);
  many(".jump-annotation[data-go]").forEach(
    (a) =>
      (a.onclick = () =>
        goTo(
          clips.findIndex((c) => c.slug === a.dataset.go),
          +a.dataset.at,
        )),
  );
  function openRecording(expanded) {
    id("screen-slot").append(frame);
    room.showModal();
    handView.setMode(expanded, track, whichFrame);
    schedule();
  }
  id("cap-expand").onclick = () => openRecording(false);
  id("cap-motion").onclick = () => openRecording(true);
  id("study-switch").onclick = () => handView.setMode(id("hand-study").hidden, track, whichFrame);
  id("compare-grip").onclick = () => {
    select(clips.findIndex((c) => c.slug === "spray-bottle"), 0, true);
    openRecording(true);
  };
  id("exit-room").onclick = () => room.close();
  room.onclose = () => {
    handView.setMode(false, track, whichFrame);
    handView.clear();
    document.querySelector(".phrase-replay").after(frame);
    schedule();
  };
  for (const dlg of [library, room])
    dlg.addEventListener("click", (e) => {
      if (e.target !== dlg) return;
      const r = dlg.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
        dlg.close();
    });
  for (const panel of [id("captions"), room])
    panel.onkeydown = (e) => {
      if (e.target === traceSeek || e.target === seek || e.target.closest("#roll")) return;
      if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
        e.preventDefault();
        move(e.key === "ArrowLeft" ? -1 : 1);
        if (!room.open && document.activeElement === document.body)
          list.children[chapter].focus({ preventScroll: true });
      }
    };
  document.addEventListener("visibilitychange", schedule);
  new IntersectionObserver(
    (entries) => {
      visible = entries.at(-1).isIntersecting;
      schedule();
    },
    { threshold: 0.12 },
  ).observe(video);
  const find = id("find-cap"),
    field = id("find-field"),
    dataset = id("find-clip"),
    results = id("cap-matches");
  clips.forEach((c) => dataset.add(new Option(c.short, c.slug)));
  function marked(el, text, query) {
    if (!query) {
      el.textContent = text;
      return;
    }
    const source = text.toLowerCase();
    let i = 0,
      j;
    while ((j = source.indexOf(query, i)) !== -1) {
      const mark = document.createElement("mark");
      mark.textContent = text.slice(j, j + query.length);
      el.append(text.slice(i, j), mark);
      i = j + query.length;
    }
    el.append(text.slice(i));
  }
  function search() {
    const query = find.value.trim().toLowerCase(),
      cols = field.value === "all" ? fields : [field.value];
    const matches = records.filter(
      ({ c, s }) =>
        (!dataset.value || c.slug === dataset.value) &&
        cols.some((k) => s[k].toLowerCase().includes(query)),
    );
    const n = matches.length;
    id("match-count").textContent = n + " of " + records.length + " segments";
    for (const b of many(".cap-shortcuts button")) {
      b.setAttribute("aria-pressed", query === b.textContent);
    }
    results.replaceChildren();
    if (!n)
      results.textContent = "No matching captions. Try a different word or reset the filters.";
    for (const { i, j, s, c } of matches) {
      const row = document.createElement("article");
      row.className = "hit";
      row.innerHTML =
        '<button class="hit-image" aria-label="Play ' +
        c.short +
        " segment " +
        (j + 1) +
        '"><img src="' +
        art(c, j) +
        '" loading="lazy" width="240" height="182" alt="">' +
        glyph("play") +
        '</button><div class="hit-body"><div class="micro">' +
        c.short +
        " · " +
        stamp(s.start_us) +
        "–" +
        stamp(s.end_us) +
        " s · " +
        count(s) +
        ' words</div><button class="hit-title">' +
        s.title +
        " " +
        glyph("arrow") +
        '</button><p class="hit-summary"></p><details><summary>Read original caption</summary></details></div>';
      const col = query ? cols.find((k) => s[k].toLowerCase().includes(query)) :
        field.value === "all" ? "right_hand" : field.value;
      const matchAt = s[col].toLowerCase().indexOf(query);
      const start = matchAt < 95 ? 0 : s[col].lastIndexOf(" ", matchAt - 55) + 1;
      const line = row.querySelector(".hit-summary");
      const f = document.createElement("b");
      f.textContent = labels[fields.indexOf(col)] + "  ";
      const snippet = document.createElement("span"),
        end =
          s[col].length > start + 175 + query.length
            ? s[col].lastIndexOf(" ", start + 175 + query.length)
            : s[col].length;
      marked(
        snippet,
        (start ? "…" : "") +
          s[col].slice(start, Math.max(end, matchAt + query.length)) +
          (s[col].length > end ? "…" : ""),
        query,
      );
      line.append(f, snippet);
      const more = row.querySelector("details");
      fields.forEach((k, z) => {
        const name = document.createElement("b"),
          p = document.createElement("p");
        name.textContent = labels[z];
        marked(p, s[k], cols.includes(k) ? query : "");
        more.append(name, p);
      });
      row.querySelectorAll("button").forEach(
        (el) =>
          (el.onclick = () => {
            library.close();
            goTo(i, j);
          }),
      );
      results.append(row);
    }
    library.scrollTop = 0;
  }
  for (const b of many(".cap-shortcuts button")) {
    b.onclick = () => {
      clearTimeout(timer);
      find.value = find.value.trim().toLowerCase() === b.textContent ? "" : b.textContent;
      search();
    };
  }
  find.oninput = () => {
    clearTimeout(timer);
    timer = setTimeout(search, 90);
  };
  field.onchange = dataset.onchange = search;
  id("clear-query").onclick = () => {
    find.value = dataset.value = "";
    field.value = "all";
    search();
    find.focus();
  };
  many(".library-open").forEach(
    (b) =>
      (b.onclick = () => {
        library.showModal();
        schedule();
        search();
        if (innerWidth > 760) find.focus({ preventScroll: true });
      }),
  );
  id("close-library").onclick = () => library.close();
  library.onclose = schedule;
  const args = new URLSearchParams(location.search);
  const i = Math.max(
    0,
    clips.findIndex((c) => c.slug === (args.get("clip") || "packaging")),
  );
  const j = Math.max(
    0,
    Math.min(clips[i].segments.length - 1, parseInt(args.get("segment"), 10) - 1 || 0),
  );
  setRepeat(args.has("clip"));
  select(i, j);
  scrollState();
})();
