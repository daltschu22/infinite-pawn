const player = document.getElementById("tv-player");
const emptyState = document.getElementById("tv-empty");
const pillLive = document.getElementById("pill-live");
const nowTitle = document.getElementById("now-title");
const nowSub = document.getElementById("now-sub");
const upNextBox = document.getElementById("up-next-box");
const dealStrip = document.getElementById("deal-strip");
const stripAsk = document.getElementById("strip-ask");

let hls = null;
let streamAttached = false;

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

function attachLiveStream(streamUrl) {
  if (streamAttached || !streamUrl) return;
  streamAttached = true;
  emptyState.classList.add("hidden");

  if (window.Hls && window.Hls.isSupported()) {
    hls = new window.Hls({
      lowLatencyMode: false,
      liveSyncDurationCount: 2,
      liveMaxLatencyDurationCount: 5,
      backBufferLength: 12,
      maxBufferLength: 24,
      enableWorker: true,
    });
    hls.loadSource(streamUrl);
    hls.attachMedia(player);
    hls.on(window.Hls.Events.MANIFEST_PARSED, () => {
      player.play().catch(() => {});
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
    // Native HLS (Safari / iOS)
    player.src = streamUrl;
    player.addEventListener("loadedmetadata", () => {
      player.play().catch(() => {});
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
    attachLiveStream(data.stream_url || "/live/stream.m3u8");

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

function boot() {
  refreshLive();
  setInterval(refreshLive, 6000);
}

if (document.readyState === "loading") {
  window.addEventListener("DOMContentLoaded", boot, { once: true });
} else {
  boot();
}
