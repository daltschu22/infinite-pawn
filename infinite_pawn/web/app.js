const playerShell = document.getElementById("player-shell");
const player = document.getElementById("tv-player");
const emptyState = document.getElementById("tv-empty");
const pillLive = document.getElementById("pill-live");
const nowTitle = document.getElementById("now-title");
const nowSub = document.getElementById("now-sub");
const upNextBox = document.getElementById("up-next-box");
const dealStrip = document.getElementById("deal-strip");
const stripAsk = document.getElementById("strip-ask");
const muteBtn = document.getElementById("mute-btn");
const muteIcon = document.getElementById("mute-icon");
const volSlider = document.getElementById("vol-slider");
const fsBtn = document.getElementById("fs-btn");
const fsIcon = document.getElementById("fs-icon");

let hls = null;
let streamAttached = false;
let userToggledMute = false;
let removeUnlockListeners = null;
let controlsTimer;

function showControls(event) {
  clearTimeout(controlsTimer);
  playerShell.classList.remove("controls-idle");
  if (event?.type === "keydown" || (event?.type === "focusin" && event.target.matches(":focus-visible"))) {
    return;
  }
  controlsTimer = setTimeout(() => playerShell.classList.add("controls-idle"), 3000);
}

for (const type of ["pointerenter", "pointermove", "pointerdown", "pointerup", "pointercancel", "keydown", "focusin", "focusout"]) {
  playerShell.addEventListener(type, showControls);
}

function clearAutoplayUnlock() {
  if (removeUnlockListeners) {
    removeUnlockListeners();
    removeUnlockListeners = null;
  }
}

function startPlaybackWithSound() {
  if (!userToggledMute) {
    player.muted = false;
    if (player.volume === 0) player.volume = 1.0;
  }
  syncAudioUI();
  const p = player.play();
  if (p && typeof p.catch === "function") {
    p.catch(() => {
      // Browser autoplay policy blocked unmuted start; start muted and unmute on first interaction
      player.muted = true;
      syncAudioUI();
      player.play().catch(() => {});
      clearAutoplayUnlock();
      const unlock = (ev) => {
        clearAutoplayUnlock();
        // Let the mute button / volume slider handle its own click without double-toggling!
        if (ev && ev.target && (muteBtn.contains(ev.target) || volSlider.contains(ev.target))) {
          return;
        }
        if (!userToggledMute) {
          player.muted = false;
          if (player.volume === 0) player.volume = 1.0;
          syncAudioUI();
        }
        player.play().catch(() => {});
      };
      document.addEventListener("pointerdown", unlock);
      document.addEventListener("keydown", unlock);
      removeUnlockListeners = () => {
        document.removeEventListener("pointerdown", unlock);
        document.removeEventListener("keydown", unlock);
      };
    });
  }
}

function fmtMoney(n) {
  return "$" + Number(n || 0).toLocaleString("en-US");
}

function setLiveBadge(text, on) {
  pillLive.replaceChildren();
  const dot = document.createElement("span");
  dot.className = "live-dot";
  const label = document.createElement("span");
  label.className = "status-label";
  label.textContent = text;
  pillLive.append(dot, label);
  pillLive.classList.toggle("on", Boolean(on));
}

function syncAudioUI() {
  const muted = player.muted || player.volume === 0;
  muteIcon.textContent = muted ? "volume_off" : (player.volume < 0.5 ? "volume_down" : "volume_up");
  volSlider.value = muted ? "0" : String(player.volume);
}

function snapToLive() {
  const edge = hls?.liveSyncPosition ?? (player.seekable.length ? player.seekable.end(player.seekable.length - 1) - 8 : null);
  if (!Number.isFinite(edge)) return;
  const lag = edge - player.currentTime;
  if (lag > 10 || lag < -2) {
    player.currentTime = Math.max(0, edge);
  }
}

function attachLiveStream(streamUrl) {
  if (streamAttached || !streamUrl) return;
  streamAttached = true;
  emptyState.classList.add("hidden");

  if (window.Hls && window.Hls.isSupported()) {
    hls = new window.Hls({
      lowLatencyMode: false,
      liveSyncDurationCount: 2,
      liveMaxLatencyDurationCount: 4,
      backBufferLength: 0,
      maxBufferLength: 16,
      enableWorker: true,
    });
    hls.loadSource(streamUrl);
    hls.attachMedia(player);
    hls.on(window.Hls.Events.MANIFEST_PARSED, () => {
      startPlaybackWithSound();
    });
    hls.on(window.Hls.Events.ERROR, (_ev, data) => {
      if (!data.fatal) return;
      if (data.type === window.Hls.ErrorTypes.NETWORK_ERROR) {
        hls.startLoad();
      } else if (data.type === window.Hls.ErrorTypes.MEDIA_ERROR) {
        hls.recoverMediaError();
      } else {
        hls.destroy();
        hls = null;
        streamAttached = false;
        setTimeout(() => refreshLive(), 3000);
      }
    });
  } else if (player.canPlayType("application/vnd.apple.mpegurl")) {
    player.src = streamUrl;
    player.addEventListener("loadedmetadata", () => {
      startPlaybackWithSound();
    }, { once: true });
  } else {
    emptyState.classList.remove("hidden");
  }
}

async function refreshLive() {
  try {
    const res = await fetch("/api/live", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();

    if (!data.live || !data.now_playing) {
      setLiveBadge("Standing by", false);
      emptyState.classList.remove("hidden");
      upNextBox.textContent = "";
      dealStrip.classList.add("hidden");
      return;
    }

    setLiveBadge("On air", true);
    if (streamAttached && (hls || player.canPlayType("application/vnd.apple.mpegurl"))) emptyState.classList.add("hidden");
    attachLiveStream(data.stream_url || "/live/stream.m3u8");
    snapToLive();

    const ep = data.now_playing;
    nowTitle.textContent = ep.title || "";
    nowSub.textContent = ep.item_name || "Gold & Aluminum Pawn · Las Vegas";
    upNextBox.textContent = data.up_next_title ? `Up next: ${data.up_next_title}` : "";

    if (ep.asking_price) {
      stripAsk.textContent = fmtMoney(ep.asking_price);
      dealStrip.classList.remove("hidden");
    } else {
      dealStrip.classList.add("hidden");
    }
  } catch {
    // transient network hiccup; retry on next poll
  }
}

muteBtn.addEventListener("click", () => {
  clearAutoplayUnlock();
  userToggledMute = true;
  if (player.muted || player.volume === 0) {
    player.muted = false;
    if (player.volume === 0) player.volume = 1.0;
  } else {
    player.muted = true;
  }
  player.play().catch(() => {});
  syncAudioUI();
});

volSlider.addEventListener("input", () => {
  clearAutoplayUnlock();
  userToggledMute = true;
  const v = Number(volSlider.value);
  player.volume = v;
  player.muted = v === 0;
  player.play().catch(() => {});
  syncAudioUI();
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
  fsIcon.textContent = document.fullscreenElement ? "fullscreen_exit" : "fullscreen";
  if (!fsBtn.matches(":focus-visible")) showControls();
});

player.addEventListener("volumechange", syncAudioUI);

// Keep live stream locked to live edge whenever a background tab becomes visible again
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) {
    snapToLive();
    player.play().catch(() => {});
  }
});

player.addEventListener("playing", () => emptyState.classList.add("hidden"));
player.addEventListener("error", () => {
  if (!hls && player.canPlayType("application/vnd.apple.mpegurl")) {
    streamAttached = false;
    emptyState.classList.remove("hidden");
  }
});

function measureAudience() {
  if (navigator.globalPrivacyControl || navigator.doNotTrack === "1") return;
  // A small random slot deduplicates tabs without sending a unique device identifier.
  const newSlot = () => (crypto.getRandomValues(new Uint32Array(1))[0] % 0x100000).toString(16).padStart(5, "0");
  let slot = newSlot();
  function report(state) {
    const now = Date.now();
    try {
      const saved = JSON.parse(localStorage.getItem("pawn-audience"));
      if (/^[0-9a-f]{5}$/.test(saved?.slot) && saved.expires > now) slot = saved.slot;
      localStorage.setItem("pawn-audience", JSON.stringify({slot, expires: now + 7 * 86400000}));
    } catch { /* With storage disabled, count this tab for its lifetime. */ }
    fetch("/api/player/presence", {
      headers: {"X-Pawn-Presence": slot + "/" + state}, cache: "no-store", credentials: "omit",
    }).catch(() => {});
  }
  report("open");
  let lastReport = -Infinity;
  let lastPosition = player.currentTime;
  player.addEventListener("timeupdate", () => {
    const advanced = player.currentTime > lastPosition;
    lastPosition = player.currentTime;
    const now = performance.now();
    if (advanced && !player.paused && !player.seeking && !player.ended && now - lastReport >= 30000) {
      lastReport = now;
      report("playing");
    }
  });
}

function boot() {
  showControls();
  syncAudioUI();
  attachLiveStream("/live/stream.m3u8");
  refreshLive();
  setInterval(refreshLive, 6000);
  measureAudience();
}

if (document.readyState === "loading") {
  window.addEventListener("DOMContentLoaded", boot, { once: true });
} else {
  boot();
}
