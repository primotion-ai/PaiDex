"use strict";
const $ = (q, root = document) => root.querySelector(q);
const $$ = (q, root = document) => [...root.querySelectorAll(q)];
const icon = (id, cls = "") =>
  '<svg aria-hidden="true" class="' + cls + '"><use href="#' + id + '"/></svg>';
const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
const footage = [
  [
    "cap",
    "Bimanual pen capping",
    "precision bimanual",
    "One hand steadies the pen barrel while the other aligns and fits the cap.",
  ],
  [
    "pack",
    "Milk tea packing",
    "sequential",
    "The hand guides the sleeved cup through the opening of the paper bag.",
  ],
  [
    "hang",
    "Mug hanging",
    "precision sequential",
    "The hand lifts the mug, threads its handle over the hook, and releases it.",
  ],
  [
    "uncap",
    "Test tube uncapping",
    "bimanual precision",
    "One hand holds the tube while the other grasps and removes the cap.",
  ],
  [
    "lift",
    "Trash bag lifting",
    "bimanual",
    "The hands grasp opposite loops and raise the liner above the rim of the bin.",
  ],
  [
    "plug",
    "Connector insertion",
    "precision sequential",
    "The robot grasps the connector, rotates it, and guides it toward the socket.",
  ],
  [
    "place",
    "Pipette positioning",
    "precision",
    "The hand lowers a pipette tip into a clear tube, then lifts it and guides it toward the paper cup.",
  ],
  [
    "seal",
    "Closing the bag",
    "bimanual sequential",
    "The hands bring the two sides together at the top of the bag.",
  ],
  [
    "cap-alt",
    "Pen capping · Trial 2",
    "precision bimanual",
    "The two hands bring the barrel and cap into alignment in another trial.",
  ],
  [
    "hang-alt",
    "Mug hanging · Trial 2",
    "precision sequential",
    "From a different angle, the mug handle passes over the hook as the fingers release.",
  ],
  [
    "place-alt",
    "Pipette positioning · Trial 2",
    "precision",
    "The robot lifts the pipette from the clear tube and positions its tip over the cup.",
  ],
].map(([key, name, groups, description]) => {
  const recording = recordedTrials[key];
  return {
    key, name, groups, description, recording,
    src: recording.url, poster: recording.poster,
    from: recording.from, to: recording.to,
    duration: time(recording.duration),
  };
});
const executionNotes = {
  cap: {
    tag: "Bimanual alignment",
    stage: "Two grasps, one axis",
    scores: [0, 20, 30],
    cues: [
      [
        0,
        "Barrel",
        "The marker and its blue cap start apart on the table. One hand lowers to pick up the barrel.",
      ],
      [30, "Lift", "The barrel clears the table. The other hand is free to approach the cap."],
      [
        43,
        "Grasp the cap",
        "The free hand closes around the small blue cap and lifts it toward the barrel.",
      ],
      [
        78,
        "Align",
        "The wrists rotate to line up the marker tip with the opening of the cap.",
      ],
      [
        100,
        "Fit",
        "The hands move closer along the marker’s axis, pressing the cap onto the barrel.",
      ],
      [
        109,
        "Release",
        "The hand at the cap opens. The other hand carries the assembled marker back down.",
      ],
    ],
  },
  "cap-alt": {
    tag: "Second trial",
    stage: "A second pen-capping sequence",
    scores: [0, 20, 30],
    cues: [
      [0, "Barrel", "The hand on the right of the image moves down over the marker."],
      [30, "Lift", "The barrel rises and stays aloft as the opposite hand approaches the cap."],
      [46, "Cap", "The second hand grasps the cap near the tabletop."],
      [72, "Approach", "The two ends approach one another in the air."],
      [97, "Fit", "Small wrist adjustments bring cap and barrel into line."],
      [106, "Set down", "The assembled marker descends to the table."],
    ],
  },
  hang: {
    tag: "Hook alignment",
    stage: "Threading the handle onto a peg",
    scores: [30, 80, 90],
    cues: [
      [0, "Approach", "The hand reaches around the wooden stand toward the mug."],
      [14, "Grasp", "The fingers close around the mug while the handle stays clear of the grasp."],
      [
        25,
        "Lift",
        "The mug rises past the lower peg. The wrist turns the handle toward the upper one.",
      ],
      [
        31,
        "Align",
        "The handle moves over the horizontal peg. The hand keeps the mug aloft while making small corrections.",
      ],
      [
        45.2,
        "Release",
        "The fingers open and move away. The mug swings briefly, suspended by its handle.",
      ],
    ],
  },
  "hang-alt": {
    tag: "Second trial",
    stage: "Approaching the hook from the side",
    scores: [30, 80, 90],
    cues: [
      [
        0,
        "Reach",
        "A second recording shows the hand approaching the mug from the side of the stand.",
      ],
      [10.8, "Grasp", "The fingers close around the cup body below the upper peg."],
      [17.9, "Lift", "The hand lifts the mug past the lower peg."],
      [22, "Align", "The wrist turns the handle around the end of the upper peg."],
      [32.45, "Release", "The fingers open as the mug settles against the stand."],
    ],
  },
  pack: {
    tag: "Multi-stage packing",
    stage: "From paper sleeve to carry bag",
    scores: [0, 40, 60],
    cues: [
      [0, "Reach", "One hand reaches for the takeaway cup beside an upright paper bag."],
      [
        19.3,
        "Seat the sleeve",
        "The hand raises the cup above a paper support and lowers the base into it.",
      ],
      [
        36.4,
        "Lift together",
        "The cup rises again, this time with the paper support around its base.",
      ],
      [
        48.5,
        "Pack",
        "The lower edge clears the rim. The hand tilts the cup upright as it descends into the bag.",
      ],
      [68.6, "Withdraw", "The fingers release the cup and withdraw through the bag opening."],
      [82.7, "Close", "The hands reach for opposite sides and draw the top edges together."],
    ],
  },
  uncap: {
    tag: "Tool handling",
    stage: "Holding the tube while removing the cap",
    scores: [10, 60, 70],
    cues: [
      [
        0,
        "Reach",
        "The capped tube starts in the clear rack. The hand moves into position beside it.",
      ],
      [21.4, "Grasp", "The fingers close around the tube below its red cap."],
      [32, "Lift", "The tube rises out of the rack while the second hand approaches."],
      [
        52,
        "Remove the cap",
        "The hands hold separate parts of the tube. Watch for the gap that opens beneath the red cap.",
      ],
      [
        65,
        "Set aside",
        "One hand moves the cap down to the table. The other continues to hold the open tube.",
      ],
      [89, "Return attempt", "The hand lowers the open tube toward the rack. On release, it tips over behind the rack in this recording."],
    ],
  },
  lift: {
    tag: "Flexible objects",
    stage: "Coordinating two flexible loops",
    scores: [0, 50, 70],
    cues: [
      [0, "Reach", "A paper cup lies on its side next to the lined bin."],
      [8, "Pick up", "One hand reaches down, turns the cup upright and raises it."],
      [21, "Deposit", "The hand carries the cup over the rim and releases it into the bag."],
      [
        34.5,
        "Grasp the loops",
        "The hands approach opposite edges of the liner and gather its loops.",
      ],
      [50, "Lift", "The hands rise together. Tension in the two loops draws the liner upward."],
      [
        66,
        "Lower",
        "The hands descend and move apart again. The recording ends with the bag at the bin.",
      ],
    ],
  },
  plug: {
    tag: "Precision insertion",
    stage: "Aligning the connector with its socket",
    scores: [20, 70, 80],
    cues: [
      [
        0,
        "Approach",
        "The white connector rests at an angle next to the socket. The hand approaches from above.",
      ],
      [12.8, "Grasp", "The fingers close around the connector body."],
      [26.5, "Reorient", "The hand lifts the connector and turns its pins toward the tabletop."],
      [35, "Align", "The wrist translates over the socket while keeping the pins pointed down."],
      [44.2, "Insert", "The connector descends into the opening."],
      [51, "Release", "The hand opens and lifts away, leaving the two parts joined."],
    ],
  },
  place: {
    tag: "Additional task",
    stage: "Moving a pipette between openings",
    cues: [
      [
        0,
        "Approach",
        "The hand holds a pipette above the rack. A clear tube and a paper cup sit side by side.",
      ],
      [6, "Lower", "The blue pipette tip moves down into the clear tube."],
      [17, "Lift", "The tip comes out of the tube and travels sideways toward the paper cup."],
      [
        22,
        "Position",
        "The wrist lowers the tip toward the cup opening. This view shows positioning, without measuring liquid volume.",
      ],
    ],
  },
  "place-alt": {
    tag: "Additional trial",
    stage: "A second pipette trajectory",
    cues: [
      [0, "Approach", "The pipette starts above the left side of the rack."],
      [5, "Lower", "The blue tip enters the tube. The thumb is positioned over the plunger."],
      [
        14,
        "Reposition",
        "The pipette rises above the opening and the wrist moves it toward the paper cup.",
      ],
      [20.5, "Lower again", "The hand angles the pipette tip down over the cup."],
    ],
  },
};
executionNotes.seal = {
  ...executionNotes.pack,
  tag: "Final stage",
  stage: "Closing the carry bag",
};

function time(t) {
  return String(Math.floor(t / 60)).padStart(2, "0") + ":" + String(Math.floor(t % 60)).padStart(2, "0");
}
const featured = ["pack","cap","plug","lift","hang","uncap"].map(key => footage.find(f=>f.key===key));
function preview(f) {
  const moment = trialMoments[f.key];
  if (moment) return {src:moment.src, start:0, duration:moment.length, offset:moment.offset};
  return {src:f.src,start:f.from,duration:f.to-f.from,offset:0};
}
const movie = $("#main-film"),
  toggle = $("#main-toggle"),
  seek = $("#seek"),
  viewer = $("#viewer");
let current = 0,
  manualPause = motion.matches || !!navigator.connection?.saveData,
  visible = false,
  viewVideo = null,
  wasPlaying = false,
  currentModal = 0;
const tryPlay = (v) => {
  const p = v.play();
  if (p) p.catch(() => {});
};
let hoverVideo = null;
function showPreview(tile, film) {
  if (
    navigator.connection?.saveData ||
    !matchMedia("(hover:hover) and (pointer:fine)").matches ||
    motion.matches ||
    viewer.open
  )
    return;
  dropPreview();
  const video = document.createElement("video");
  hoverVideo = video;
  video.playsInline = true;
  video.muted = true;
  video.preload = "metadata";
  const slice = preview(film);
  video.src = slice.src;
  video.onloadedmetadata = () => {
    if (hoverVideo !== video) return;
    if (slice.start) {video.currentTime = slice.start;video.playbackRate = 2;}
    tryPlay(video);
  };
  video.onplaying = () => {
    if (hoverVideo === video) video.classList.add("playing");
  };
  video.ontimeupdate = () => {
    if (video.currentTime >= slice.start + slice.duration) video.currentTime = slice.start;
  };
  video.loop = !slice.start;
  $(".thumbnail", tile).append(video);
}
function dropPreview() {
  if (!hoverVideo) return;
  const v = hoverVideo;
  hoverVideo = null;
  v.pause();
  v.removeAttribute("src");
  v.load();
  v.remove();
}
// Table 11. These are aggregate rates in the order π₀.₅, Paidex SFT and Paidex RL.
// The numbers after each label are chapter positions for replay, independent of evaluation.
const stageScores = {
  hang: [["Grasp mug",1,40,90,90],["Hang by handle",3,30,80,90]],
  lift: [["Grasp both loops",3,10,50,90],["Lift bag",4,0,50,70]],
  pack: [["Seat in sleeve",1,20,100,100],["Pack cup",3,0,60,60],["Close bag",5,0,40,60]],
  cap: [["Lift barrel",1,20,50,80],["Pick up cap",2,0,30,50],["Fit cap",4,0,20,30]],
  uncap: [["Lift tube",2,40,80,100],["Uncap",3,20,80,90],["Return to rack",5,10,60,70]],
  plug: [["Pick up",1,40,100,100],["Insert",4,20,70,80]],
};
const scoreSource = (key) => key === "seal" ? "pack" : key.replace("-alt","");
function trialStats(f, study) {
  if (!study.scores) return '<p class="extra-note">An additional demonstration outside the six-task evaluation.</p>';
  const measures = stageScores[scoreSource(f.key)];
  const rows = measures.map(([label, cue, ...values],i) =>
    '<tr><th scope="row"><button type="button" data-step="' + cue + '" title="Jump to this part of the recording">' +
      icon("play") + label + '</button></th>' +
      values.map(v=>'<td>'+v+'%</td>').join("") + "</tr>").join("");
  return '<div class="trial-scores"><div class="trial-tabs" role="group" aria-label="Success rates across ten trials">' +
    '<button type="button" data-metric="whole" aria-pressed="true">Full task</button>' +
    '<button type="button" data-metric="part" aria-pressed="false">By stage</button></div>' +
    '<dl class="score-whole">' + study.scores.map((s, i) =>
      "<div><dt>" + ["π₀.₅", "Paidex SFT", "Paidex RL"][i] + "</dt><dd>" + s + "%</dd></div>").join("") +
    '</dl><table class="score-part" hidden aria-label="Success at each stage"><thead><tr>' +
    '<th scope="col">Stage</th><th scope="col">π₀.₅</th><th scope="col">SFT</th><th scope="col">RL</th>' +
    '</tr></thead><tbody>'+rows+'</tbody></table>' +
    '<div class="metric-source">10 trials per policy <a href="Paidex.pdf#page=14" target="_blank" rel="noopener">Table 11 ↗</a></div></div>';
}

function recordingPanel(f, v) {
  const study = executionNotes[f.key];
  viewer.classList.add("trial-dialog");
  const panel = document.createElement("div");
  panel.className = "trial-annotations";
  const nav = study.cues
    .map(
      ([t, cue], j) =>
        '<button type="button" data-cue="' +
        j +
        '"><span>' +
        time(t) +
        "</span>" +
        cue +
        "</button>",
    )
    .join("");
  const results = trialStats(f, study);
  panel.innerHTML =
    '<div class="trial-notes"><div class="micro">' +
    study.tag +
    "</div><h3>" +
    study.stage +
    '</h3><div class="trial-cues" role="group" aria-label="Jump to a stage">' +
    nav +
    '</div><p class="moment"></p></div>' +
    results;
  viewBody.append(panel);
  const buttons = $$("button[data-cue]", panel);
  let live = -1;
  const setStage = () => {
    const sec = v.currentTime;
    const j = Math.max(
      0,
      study.cues.findLastIndex((row) => row[0] <= sec + 0.025),
    );
    if (j === live) return;
    live = j;
    buttons.forEach((b, k) => b.setAttribute("aria-pressed", String(k === j)));
    $(".moment", panel).textContent = study.cues[j][2];
  };
  buttons.forEach(
    (b, j) =>
      (b.onclick = () => {
        v.currentTime = study.cues[j][0];
        setStage();
        tryPlay(v);
      }),
  );
  for (const b of $$(".trial-tabs button",panel)) {
    b.onclick = () => {
      pressed($(".trial-tabs",panel), b);
      $(".score-whole",panel).hidden = b.dataset.metric !== "whole";
      $(".score-part",panel).hidden = b.dataset.metric !== "part";
    };
  }
  for (const b of $$("[data-step]",panel)) {
    b.onclick = () => buttons[Number(b.dataset.step)].click();
  }
  v.addEventListener("timeupdate", setStage);
  v.addEventListener("seeked", setStage);
  setStage();
  const replay = document.createElement("button");
  replay.className = "trial-replay";
  replay.type = "button";
  replay.innerHTML = icon("play") + "From start";
  replay.onclick = () => {
    v.playbackRate = 1;
    $("select",viewFooter).value = "1";
    v.currentTime = 0;
    tryPlay(v);
    setStage();
  };
  const detail = document.createElement("button");
  detail.className = "trial-replay";
  detail.type = "button";
  detail.innerHTML =
    '<svg viewBox="0 0 24 24"><circle cx="10" cy="10" r="7"></circle><path d="m16 16 5 5M7 10h6M10 7v6"/></svg>Key moment';
  detail.onclick = () => {
    v.currentTime = f.from;
    tryPlay(v);
    setStage();
  };
  const info = document.createElement("div");
  info.className = "record-info";
  info.innerHTML =
    "<span>Full recording</span>" + f.duration + " · HD";
  const caption = $("p", viewFooter);
  caption.replaceWith(info);
  info.after(replay, detail);
}

const tuple = (f, i) =>
  '<button aria-label="Show ' +
  f.name +
  '" data-index="' +
  i +
  '" aria-pressed="' +
  (i === 0) +
  '"><img src="' +
  f.poster +
  '" alt="" width="140" height="78"></button>';
$("#strips").innerHTML = featured.map(tuple).join("");
function playbackUI() {
  const playing = !movie.paused;
  toggle.innerHTML = icon(playing ? "pause" : "play");
  toggle.setAttribute("aria-label", playing ? "Pause demonstration" : "Play demonstration");
}
function sync() {
  const f = featured[current];
  const slice = preview(f);
  const duration = slice.duration || movie.duration || 0;
  const elapsed = Math.max(0, Math.min(duration, movie.currentTime - slice.start));
  if (!duration || !Number.isFinite(duration)) return;
  seek.value = elapsed / duration;
  seek.style.setProperty("--pos", seek.value * 100 + "%");
  seek.setAttribute("aria-valuetext", time(elapsed) + " of " + time(Math.round(duration)));
  $("#main-clock").textContent = time(elapsed) + " / " + time(Math.round(duration));
  if (
    slice.start > 0 &&
    movie.currentTime >= slice.start + duration &&
    !movie.paused &&
    visible &&
    !viewer.open &&
    !manualPause
  )
    chooseMovie(current + 1);
}
function chooseMovie(i) {
  current = (i + featured.length) % featured.length;
  const f = featured[current];
  $("#source-trial").title = "Watch the continuous recording at this moment";
  movie.pause();
  movie.poster = f.poster;
  const slice = preview(f);
  movie.src = slice.src;
  if (slice.start) movie.currentTime = slice.start;
  movie.setAttribute("aria-label", f.description);
  $("#main-name").textContent = f.name;
  $("#main-count").textContent = "0" + (current + 1) + " / 06";
  $("#main-clock").textContent =
    "00:00 / " + time(Math.round(slice.duration));
  seek.value = 0;
  seek.style.setProperty("--pos", "0%");
  $$("#strips button").forEach((e, i) => e.setAttribute("aria-pressed", String(i === current)));
  if (!manualPause && visible) tryPlay(movie);
}
const pauseHero = () => {
  manualPause = !movie.paused;
  if (manualPause) movie.pause();
  else tryPlay(movie);
};
movie.muted = true;
chooseMovie(0);
movie.addEventListener("ended", () => {
  if (!manualPause && visible && !viewer.open) chooseMovie(current + 1);
});
movie.addEventListener("play", playbackUI);
movie.addEventListener("pause", playbackUI);
movie.addEventListener("timeupdate", sync);
movie.addEventListener("loadedmetadata", () => {
  const f = featured[current];
  const start = preview(f).start;
  if (start && movie.currentTime < start - 0.1) movie.currentTime = start;
  sync();
});
movie.addEventListener("click", pauseHero);
toggle.onclick = pauseHero;
seek.oninput = () => {
  if (movie.duration) {
    const f = featured[current];
    const slice=preview(f);
    movie.currentTime = slice.start + Math.max(0,(slice.duration || movie.duration) - .025) * seek.value;
  }
  sync();
};
$("#prev").onclick = () => chooseMovie(current - 1);
$("#next").onclick = () => chooseMovie(current + 1);
$$("#strips button").forEach((btn) => (btn.onclick = () => chooseMovie(+btn.dataset.index)));
const playIfVisible = () => {
  if (!visible || document.hidden || document.querySelector("dialog[open]") || manualPause) movie.pause();
  else if (movie.ended) chooseMovie(current + 1);
  else tryPlay(movie);
};
new IntersectionObserver(
  (entries) => {
    visible = entries[0].isIntersecting && entries[0].intersectionRatio >= 0.15;
    playIfVisible();
  },
  { threshold: 0.15 },
).observe(movie);
document.addEventListener("visibilitychange", playIfVisible);
document.addEventListener("close", () => {
  if (!document.querySelector("dialog[open]")) playIfVisible();
}, true);
function pressed(group, btn) {
  $$("button", group).forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
}
let category = "all",
  allClips = false;
function filtered() {
  return footage.filter((f) => category === "all" || f.groups.includes(category));
}
function listFilms() {
  dropPreview();
  const clips = filtered(),
    list = allClips ? clips : clips.slice(0, 6);
  $("#demo-count").textContent = clips.length + " clips";
  $("#gallery").innerHTML = list
    .map(
      (f) =>
        '<button type="button" data-key="' +
        f.key +
        '" aria-label="Play ' +
        f.name +
        '"><span class="thumbnail"><img loading="lazy" width="448" height="252" src="' +
        f.poster +
        '" alt=""><span class="circle">' +
        icon("play") +
        '</span><span class="thumb-time">' +
        f.duration +
        '</span></span><span class="clip-name">' +
        f.name +
        icon("ext") +
        "</span></button>",
    )
    .join("");
  $$("#gallery button").forEach((btn) => {
    const index = footage.findIndex((f) => f.key === btn.dataset.key);
    const f = footage[index];
    btn.onpointerenter = () => showPreview(btn, f);
    btn.onpointerleave = dropPreview;
    btn.onclick = () => {
      dropPreview();
      showFilm(index, false, f.from);
    };
    const meta = document.createElement("span");
    meta.className = "task-kind";
    meta.textContent = executionNotes[f.key].tag + " · " + executionNotes[f.key].cues.length + " stages";
    btn.append(meta);
  });
  $("#compare-trials").dataset.startTask = category === "bimanual" ? "cap" : "hang";
  const more = $("#show-more");
  more.hidden = clips.length <= 6;
  more.innerHTML = allClips
    ? "Show fewer <span>−</span>"
    : "View all " + clips.length + " clips <span>+</span>";
  more.setAttribute("aria-expanded", String(allClips));
}
$("#show-more").onclick = () => {
  allClips = !allClips;
  listFilms();
  if (!allClips) $("#demos").scrollIntoView();
};
$$("#categories button").forEach(
  (btn) =>
    (btn.onclick = () => {
      category = btn.dataset.filter;
      pressed($("#categories"), btn);
      allClips = false;
      listFilms();
    }),
);
listFilms();
const viewBody = $(".viewer-body"),
  viewFooter = $(".viewer-bottom");
function openViewer(title) {
  viewer.classList.remove("trial-dialog");
  $("#duet-open").hidden = true;
  dropPreview();
  if (!viewer.open) {
    wasPlaying = !movie.paused;
    movie.pause();
    viewer.showModal();
  }
  $("#view-title").textContent = title;
  if (viewVideo) {
    viewVideo.releaseShot?.();
    viewVideo.pause();
    viewVideo.removeAttribute("src");
    viewVideo.load();
    viewVideo = null;
  }
  viewBody.replaceChildren();
  viewBody.classList.remove("zoom");
  viewFooter.replaceChildren();
}
let playlist = footage;
function showFilm(idx, fromHero = false, start = 0) {
  if (!viewer.open) playlist = fromHero ? featured : filtered();
  currentModal = idx;
  const f = footage[idx];
  openViewer(f.name);
  viewVideo = document.createElement("video");
  viewVideo.controls = true;
  viewVideo.playsInline = true;
  viewVideo.muted = true;
  viewVideo.setAttribute("aria-label", f.description);
  viewVideo.poster = f.poster;
  viewVideo.src = f.src;
  viewBody.append(viewVideo);
  window.attachShotView(f,viewVideo);
  $("#duet-open").hidden = !["hang","place","cap"].includes(scoreSource(f.key));
  if (start > 0) viewVideo.currentTime = start;
  viewFooter.innerHTML =
    "<p>" +
    f.description +
    '</p><select aria-label="Playback speed"><option value=".5">0.5×</option><option selected value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select><button class="icon prev-view" aria-label="Previous clip">' +
    icon("arrow", "back") +
    '</button><button class="icon next-view" aria-label="Next clip">' +
    icon("arrow") +
    "</button>";
  const rateControl = $("select", viewFooter);
  const initialSpeed = !fromHero && start > 0 && f.key !== "plug" ? 2 : 1;
  rateControl.value = String(initialSpeed);
  viewVideo.defaultPlaybackRate = viewVideo.playbackRate = initialSpeed;
  viewVideo.onratechange = () => {
    const choice = Array.from(rateControl.options).find(o=>Number(o.value)===viewVideo?.playbackRate);
    if (choice) rateControl.value = choice.value;
  };
  $("select", viewFooter).onchange = (e) => {
    viewVideo.playbackRate = +e.target.value;
  };
  $(".prev-view").onclick = () => stepModal(-1);
  $(".next-view").onclick = () => stepModal(1);
  recordingPanel(f, viewVideo);
  tryPlay(viewVideo);
}
function stepModal(dir) {
  const k = (playlist.indexOf(footage[currentModal]) + dir + playlist.length) % playlist.length;
  showFilm(footage.indexOf(playlist[k]), false, playlist[k].from);
  $(dir === 1 ? ".next-view" : ".prev-view").focus();
}
function sourceTrial(){
  if(document.fullscreenElement) document.exitFullscreen().catch(()=>{});
  const f = featured[current], cut = trialMoments[f.key].cuts.findLast(row=>row[0]<=movie.currentTime);
  const sourceTime = cut[1]+(movie.currentTime-cut[0])*cut[2];
  showFilm(footage.indexOf(f),true,Math.min(recordedTrials[f.key].duration-.05,sourceTime));
}
$("#source-trial").onclick = sourceTrial;
$("#open-main").onclick = async () => {
  try {
    if(document.fullscreenElement) await document.exitFullscreen();
    else if(movie.parentElement.requestFullscreen) await movie.parentElement.requestFullscreen();
    else if(movie.webkitEnterFullscreen) movie.webkitEnterFullscreen();
    else sourceTrial();
  } catch {sourceTrial();}
};
$("#close-view").onclick = () => viewer.close();
viewer.addEventListener("click", (e) => {
  if (e.target === viewer) viewer.close();
});
viewer.addEventListener("keydown", (e) => {
  if (!viewVideo || e.target.matches("video,select,input")) return;
  if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    stepModal(e.key === "ArrowLeft" ? -1 : 1);
  }
});
viewer.addEventListener("close", () => {
  if (viewVideo) {
    viewVideo.releaseShot?.();
    viewVideo.pause();
    viewVideo.removeAttribute("src");
    viewVideo.load();
    viewVideo = null;
  }
  viewBody.replaceChildren();
  viewer.classList.remove("trial-dialog");
  if (wasPlaying || !manualPause) playIfVisible();
});
$$(".diagram").forEach((el) => {
  el.insertAdjacentHTML("beforeend", icon("expand"));
  el.setAttribute("aria-label", "Expand " + el.dataset.zoom);
  el.onclick = () => {
    openViewer(el.dataset.zoom);
    const im = $("img", el).cloneNode(true);
    im.loading = "eager";
    im.onclick = () => viewBody.classList.toggle("zoom");
    viewBody.append(im);
  };
});
$$("#scale-tabs button").forEach(
  (btn) =>
    (btn.onclick = () => {
      const data = btn.dataset.plot === "data-scale";
      pressed($("#scale-tabs"), btn);
      $("#plot").src = "assets/figures/" + btn.dataset.plot + ".png";
      $("#plot").alt = data
        ? "Trajectory error and paired pass rate for four amounts of pretraining data"
        : "Trajectory error and paired pass rate for Paidex-2B, 4B, and 9B";
      $("#scale-panel").dataset.zoom = data ? "Scaling data volume" : "Scaling model size";
      $("#scale-panel").setAttribute("aria-label", "Expand " + $("#scale-panel").dataset.zoom);
      $("#plot-copy").textContent = data
        ? "From 20,000 to 200,000 hours, paired pass rates continue to improve even as best-of-20 trajectory errors level off. Each run spans 15,000 steps."
        : "At a fixed data volume, Paidex-9B follows paired instructions more reliably than Paidex-4B at the final checkpoint, despite similar trajectory errors.";
    }),
);
const passRates = {
  dense: [
    [13.17, 55.34],
    [10.47, 25.57],
  ],
  task: [
    [12.36, 48.51],
    [4.19, 19.39],
  ],
};
function showRates(format) {
  const rows = passRates[format].map(([a, b], i) => {
    const variable = i ? "Target selection" : "Hand selection";
    return (
      '<div class="mini-bars"><div class="measure">' +
      variable +
      "<b>+" +
      (b - a).toFixed(2) +
      " pp</b></div>" +
      [a, b]
        .map(
          (value, j) =>
            '<div class="track"><span style="width:' +
            ((100 * value) / 60).toFixed(4) +
            '%"></span><strong aria-label="' +
            (j ? "Dense training" : "Task-level training") +
            '">' +
            value.toFixed(2) +
            "%</strong></div>",
        )
        .join("") +
      "</div>"
    );
  });
  $("#caption-results").innerHTML = rows.join("");
}
showRates("dense");
$$("#prompt-toggle button").forEach(
  (btn) =>
    (btn.onclick = () => {
      pressed($("#prompt-toggle"), btn);
      showRates(btn.dataset.format);
    }),
);
const clipCopy = $("#copy-bib");
clipCopy.onclick = async () => {
  const t = $("#citation-text").textContent,
    label = $("span", clipCopy);
  let done = false;
  try {
    await navigator.clipboard.writeText(t);
    done = true;
  } catch {
    const el = document.createElement("textarea");
    el.value = t;
    el.style.cssText = "position:fixed;left:-10000px;top:0";
    document.body.append(el);
    el.select();
    try {
      done = document.execCommand("copy");
    } catch {}
    el.remove();
  }
  if (done) {
    label.textContent = "Copied";
    $("#copy-status").textContent = "";
    setTimeout(() => (label.textContent = "Copy BibTeX"), 2000);
  } else {
    let sel = window.getSelection();
    sel.removeAllRanges();
    const rng = document.createRange();
    rng.selectNodeContents($("#citation-text"));
    sel.addRange(rng);
    $("#copy-status").textContent = "Citation selected. Use your browser’s Copy command.";
  }
};
const menu = $("#menu"),
  navigation = $("#navigation");
function collapseMenu(open) {
  navigation.classList.toggle("open", open);
  menu.innerHTML = icon(open ? "close" : "burger");
  menu.setAttribute("aria-expanded", String(open));
}
menu.onclick = () => collapseMenu(!navigation.classList.contains("open"));
document.addEventListener("click", (e) => {
  if (!e.composedPath().includes(menu) && navigation.classList.contains("open"))
    collapseMenu(false);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && navigation.classList.contains("open")) {
    collapseMenu(false);
    menu.focus();
  }
});
const sections = $$("main section[id]"),
  navLinks = $$("nav a"),
  contents = $$("aside a:not(.backtop)");
let pending = false;
function drawNav() {
  const max = document.documentElement.scrollHeight - innerHeight;
  const id =
    (scrollY >= max - 4
      ? "citation"
      : sections
          .filter((s) => s.getBoundingClientRect().top <= Math.max(145, innerHeight * 0.26))
          .at(-1)?.id) || "top";
  const navId = { paired: "policy" }[id] || id;
  $(".quote").classList.toggle("active", id === "citation");
  navLinks.forEach((a) => a.classList.toggle("here", a.hash === "#" + navId));
  contents.forEach((a) => {
    a.classList.toggle("active", a.hash === "#" + id);
    if (a.hash === "#" + id) a.setAttribute("aria-current", "location");
    else a.removeAttribute("aria-current");
  });
  $("#read-progress").style.width = 100 * Math.max(0, Math.min(1, scrollY / max)) + "%";
  pending = false;
}
function requestNav() {
  if (!pending) {
    pending = true;
    requestAnimationFrame(drawNav);
  }
}
addEventListener("scroll", requestNav, { passive: true });
addEventListener("resize", requestNav);
addEventListener("load", drawNav);
drawNav();
