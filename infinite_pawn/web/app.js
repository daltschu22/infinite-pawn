const playerShell = document.getElementById("player-shell");
const player = document.getElementById("tv-player");
const poster = document.getElementById("poster");
const statusLabel = document.getElementById("status");
const programLabel = document.getElementById("program-label");
const nowTitle = document.getElementById("now-title");
const nowSub = document.getElementById("now-sub");
const upNext = document.getElementById("up-next");
const upNextTitle = document.getElementById("up-next-title");
const dealStrip = document.getElementById("deal-strip");
const stripAsk = document.getElementById("strip-ask");
const muteBtn = document.getElementById("mute-btn");
const muteIcon = document.getElementById("mute-icon");
const volSlider = document.getElementById("vol-slider");
const fsBtn = document.getElementById("fs-btn");
const fsIcon = document.getElementById("fs-icon");
const theaterBtn = document.getElementById("theater-btn");
const playBtn = document.getElementById("play-btn");
const retryBtn = document.getElementById("retry-btn");
const useHls = window.Hls?.isSupported();

let hls = null;
let streamAttached = false;
let hasProgram = false;
let autoplayMuted = false;
let controlsTimer;

function showControls() {
  clearTimeout(controlsTimer);
  playerShell.classList.remove("controls-idle");
  controlsTimer = setTimeout(() => playerShell.classList.add("controls-idle"), 3000);
}

for (const type of ["pointerenter", "pointermove", "pointerdown", "pointerup", "keydown", "focusin", "focusout"]) {
  playerShell.addEventListener(type, showControls);
}

function setButtonLabel(button, label) {
  button.title = label;
  button.setAttribute("aria-label", label);
}

function syncAudioUI() {
  const muted = player.muted || player.volume === 0;
  const speaker = muted ? "x" : player.volume < 0.5 ? "low" : "high";
  muteIcon.setAttribute("href", `/static/vendor/phosphor.svg#speaker-${speaker}-fill`);
  setButtonLabel(muteBtn, muted ? "Unmute" : "Mute");
  volSlider.value = muted ? "0" : String(player.volume);
  const level = Math.round(volSlider.value * 100) + "%";
  volSlider.style.setProperty("--level", level);
  volSlider.setAttribute("aria-valuetext", level);
}

const statusLabels = {
  tuning: "Tuning in",
  live: "Live",
  buffering: "Buffering",
  standby: "Standby",
  paused: "Play live",
  offline: "Reconnecting",
  unsupported: "Unavailable",
};

function setState(state) {
  if (playerShell.dataset.state === state) return;
  playerShell.dataset.state = state;
  statusLabel.textContent = statusLabels[state];
  poster.hidden = state === "live" || state === "buffering";
  playBtn.hidden = state !== "paused";
  retryBtn.hidden = state !== "offline";
  showControls();
}

function showProgram(episode, nextTitle, message) {
  const title = episode?.title || "Gold & Aluminum Pawn";
  const subtitle = message || episode?.item_name || "Gold & Aluminum Pawn · Las Vegas";
  // Avoid announcing identical metadata on each poll.
  if (hasProgram !== Boolean(episode) || nowTitle.textContent !== title || nowSub.textContent !== subtitle) {
    hasProgram = Boolean(episode);
    programLabel.textContent = hasProgram ? "Now playing" : "Channel 42";
    nowTitle.textContent = title;
    nowSub.textContent = subtitle;
  }
  dealStrip.hidden = !episode?.asking_price;
  if (!dealStrip.hidden) stripAsk.textContent = "$" + Number(episode.asking_price).toLocaleString("en-US");
  upNext.hidden = !nextTitle;
  upNextTitle.textContent = nextTitle || "";
}

function snapToLive() {
  const edge = hls?.liveSyncPosition ?? (player.seekable.length ? player.seekable.end(player.seekable.length - 1) - 8 : null);
  if (!Number.isFinite(edge)) return;
  const lag = edge - player.currentTime;
  if (lag > 10 || lag < -2) {
    player.currentTime = Math.max(0, edge);
  }
}

async function startPlayback() {
  try {
    await player.play();
  } catch (error) {
    if (error.name !== "NotAllowedError" || !streamAttached) return;
    if (!player.muted) {
      player.muted = true;
      autoplayMuted = true;
      try {
        await player.play();
        return;
      } catch (mutedError) {
        if (mutedError.name !== "NotAllowedError") return;
      }
    }
    setState("paused");
  }
}

function disconnect() {
  streamAttached = false;
  if (hls) {
    hls.destroy();
    hls = null;
  } else if (player.hasAttribute("src")) {
    player.removeAttribute("src");
    player.load();
  }
}

function connectionLost() {
  disconnect();
  setState("offline");
  showProgram(null, null, "The connection dropped. We’ll keep trying to reconnect.");
}

function attachLiveStream(streamUrl) {
  if (streamAttached) return;
  streamAttached = true;
  // Keep the reconnect message stable while the automatic retry is in flight.
  if (playerShell.dataset.state !== "offline") setState("tuning");

  if (useHls) {
    hls = new window.Hls({
      lowLatencyMode: false,
      liveSyncDurationCount: 2,
      liveMaxLatencyDurationCount: 4,
      backBufferLength: 0,
      maxBufferLength: 16,
      enableWorker: true,
    });
    hls.on(window.Hls.Events.MANIFEST_PARSED, startPlayback);
    hls.on(window.Hls.Events.ERROR, (_ev, data) => {
      if (!data.fatal) return;
      if (data.type === window.Hls.ErrorTypes.MEDIA_ERROR) {
        hls.recoverMediaError();
      } else {
        // A fresh manifest will be requested on the next station poll.
        connectionLost();
      }
    });
    hls.loadSource(streamUrl);
    hls.attachMedia(player);
  } else {
    player.src = streamUrl;
  }
}

let refreshing = false;
async function refreshLive() {
  if (refreshing) return;
  refreshing = true;
  let data;
  try {
    const res = await fetch("/api/live", { cache: "no-store", signal: AbortSignal.timeout?.(5000) });
    if (!res.ok) throw new Error("Station metadata unavailable");
    data = await res.json();
  } catch {
    // A metadata outage shouldn't take a working stream off the air.
    if (!streamAttached) attachLiveStream("/live/stream.m3u8");
    return;
  } finally {
    refreshing = false;
  }

  if (!data?.live || !data.now_playing) {
    if (streamAttached) disconnect();
    setState("standby");
    showProgram(null, null, "The next broadcast will start automatically.");
    return;
  }
  showProgram(data.now_playing, data.up_next_title);
  attachLiveStream(data.stream_url || "/live/stream.m3u8");
  snapToLive();
}

muteBtn.addEventListener("click", () => {
  autoplayMuted = false;
  player.muted = !player.muted && player.volume > 0;
  if (!player.muted && player.volume === 0) player.volume = 1;
  if (streamAttached && player.paused) startPlayback();
  syncAudioUI();
});

volSlider.addEventListener("input", () => {
  autoplayMuted = false;
  player.volume = Number(volSlider.value);
  player.muted = player.volume === 0;
  if (streamAttached && player.paused) startPlayback();
  syncAudioUI();
});

// Only gestures on the broadcast should enable sound after muted autoplay.
playerShell.addEventListener("click", (event) => {
  if (autoplayMuted && !event.target.closest("button, input")) {
    autoplayMuted = false;
    player.muted = false;
  }
});

playBtn.addEventListener("click", () => {
  if (autoplayMuted) player.muted = false;
  autoplayMuted = false;
  snapToLive();
  startPlayback();
});

retryBtn.addEventListener("click", () => {
  setState("tuning");
  refreshLive();
});
theaterBtn.addEventListener("click", () => {
  const wide = document.body.classList.toggle("theater");
  theaterBtn.setAttribute("aria-pressed", String(wide));
  theaterBtn.title = wide ? "Exit theater mode" : "Theater mode";
  playerShell.scrollIntoView({ block: "nearest" });
});

fsBtn.addEventListener("click", () => {
  if (document.fullscreenElement) {
    document.exitFullscreen().catch(() => {});
  } else if (playerShell.requestFullscreen) {
    playerShell.requestFullscreen().catch(() => {});
  } else if (player.webkitEnterFullscreen) {
    player.webkitEnterFullscreen();
  }
});

document.addEventListener("fullscreenchange", () => {
  const full = Boolean(document.fullscreenElement);
  fsIcon.setAttribute("href", "/static/vendor/phosphor.svg#corners-" + (full ? "in" : "out"));
  setButtonLabel(fsBtn, full ? "Exit fullscreen" : "Fullscreen");
  showControls();
});

document.addEventListener("visibilitychange", () => {
  if (!document.hidden && streamAttached) {
    snapToLive();
    if (player.paused) startPlayback();
  }
});

player.addEventListener("volumechange", syncAudioUI);
player.addEventListener("loadedmetadata", () => {
  if (!hls && streamAttached) startPlayback();
});
player.addEventListener("playing", () => {
  if (!streamAttached) return;
  if (!hasProgram) {
    showProgram(null, null, "Program details are temporarily unavailable.");
  }
  setState("live");
});
player.addEventListener("pause", () => {
  if (streamAttached && !document.hidden && !player.error) setState("paused");
});
player.addEventListener("waiting", () => {
  if (playerShell.dataset.state === "live") setState("buffering");
});
player.addEventListener("error", () => {
  if (!hls && streamAttached) connectionLost();
});

const about = document.getElementById("about-dialog");
document.getElementById("about-btn").addEventListener("click", () => about.showModal());
about.addEventListener("click", (event) => {
  if (event.target === about) about.close();
});

const feedback = document.getElementById("share-feedback");
let feedbackTimer;
document.getElementById("share-btn").addEventListener("click", async () => {
  const url = new URL("/", location.href).href;
  if (navigator.share) {
    try {
      await navigator.share({ title: document.title, url });
      return;
    } catch (error) {
      if (error.name === "AbortError") return;
    }
  }
  try {
    await navigator.clipboard.writeText(url);
    feedback.textContent = "Channel link copied";
    clearTimeout(feedbackTimer);
    feedbackTimer = setTimeout(() => { feedback.textContent = ""; }, 2400);
  } catch {
    window.prompt("Copy the channel link", url);
  }
});

const vegasTime = document.getElementById("vegas-time");
const clock = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/Los_Angeles", hour: "numeric", minute: "2-digit",
});
function updateClock() {
  const now = new Date();
  vegasTime.dateTime = now.toISOString();
  vegasTime.textContent = clock.format(now);
}

updateClock();
setInterval(updateClock, 10000);
syncAudioUI();
if (useHls || player.canPlayType("application/vnd.apple.mpegurl")) {
  refreshLive();
  setInterval(refreshLive, 6000);
} else {
  setState("unsupported");
  showProgram(null, null, "This browser can’t play the live stream. Try a different browser.");
}
