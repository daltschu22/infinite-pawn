const player = document.getElementById("tv-player");
const emptyState = document.getElementById("tv-empty");
const pillLive = document.getElementById("pill-live");
const modeTag = document.getElementById("mode-tag");
const verdictPill = document.getElementById("verdict-pill");
const nowTitle = document.getElementById("now-title");
const nowSub = document.getElementById("now-sub");
const upNextBox = document.getElementById("up-next-box");
const backLiveBtn = document.getElementById("back-live-btn");
const dealStrip = document.getElementById("deal-strip");
const stripAsk = document.getElementById("strip-ask");
const stripAppraised = document.getElementById("strip-appraised");
const stripOffer = document.getElementById("strip-offer");
const archiveSection = document.getElementById("archive-section");
const episodeGrid = document.getElementById("episode-grid");

let liveMode = true;
let currentEpisodeId = null;
let lastUpNext = null;

function fmtMoney(n) {
  return "$" + Number(n || 0).toLocaleString("en-US");
}

function fmtDuration(sec) {
  const s = Math.max(0, Math.round(Number(sec || 0)));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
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

function loadEpisodeIntoPlayer(ep, seekSec = 0) {
  if (!ep || !ep.video_url) return;
  emptyState.classList.add("hidden");
  if (currentEpisodeId !== ep.episode_id) {
    currentEpisodeId = ep.episode_id;
    player.src = ep.video_url;
    player.onloadedmetadata = () => {
      if (seekSec > 1 && seekSec < (player.duration || 0) - 2) {
        player.currentTime = seekSec;
      }
      player.play().catch(() => {});
    };
  }

  nowTitle.textContent = ep.title || "";
  nowSub.textContent = ep.item_name || "Gold & Aluminum Pawn · Las Vegas";

  verdictPill.textContent = ep.deal_closed ? "Deal closed" : "No deal";
  verdictPill.className = `meta-badge ${ep.deal_closed ? "deal" : "walk"}`;

  stripAsk.textContent = fmtMoney(ep.asking_price);
  stripAppraised.textContent = ep.appraised_value ? fmtMoney(ep.appraised_value) : "—";
  stripOffer.textContent = ep.final_offer ? fmtMoney(ep.final_offer) : "Pass";
  dealStrip.classList.remove("hidden");

  for (const card of episodeGrid.querySelectorAll(".ep-card")) {
    card.classList.toggle("active", card.dataset.id === currentEpisodeId);
  }
}

async function refreshChannel(forceSync = false) {
  const res = await fetch("/api/channel");
  const data = await res.json();

  if (!data.live || !data.now_playing) {
    emptyState.classList.remove("hidden");
    setLiveBadge("Standing by", false);
    upNextBox.textContent = "";
  } else {
    setLiveBadge("On air", true);
    lastUpNext = data.up_next || null;
    if (data.up_next && data.up_next.episode_id !== data.now_playing.episode_id) {
      upNextBox.textContent = `Up next: ${data.up_next.title}`;
    } else {
      upNextBox.textContent = "";
    }
    if (liveMode && (forceSync || !currentEpisodeId)) {
      modeTag.textContent = "Live";
      modeTag.className = "meta-badge live-tag";
      backLiveBtn.classList.add("hidden");
      loadEpisodeIntoPlayer(data.now_playing, data.offset_sec || 0);
    }
  }
}

async function refreshArchive() {
  const res = await fetch("/api/episodes?status=ready&limit=8");
  const epsData = await res.json();
  const readyEps = epsData.episodes || [];

  if (readyEps.length <= 1) {
    archiveSection.classList.add("hidden");
    return;
  }

  archiveSection.classList.remove("hidden");
  episodeGrid.replaceChildren();

  for (const ep of readyEps) {
    const card = document.createElement("article");
    card.className = "ep-card" + (ep.episode_id === currentEpisodeId ? " active" : "");
    card.dataset.id = ep.episode_id || "";

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "ep-thumb-wrap";
    const img = document.createElement("img");
    img.className = "ep-thumb";
    img.src = ep.thumb_url || "";
    img.alt = ep.title || "";
    img.loading = "lazy";
    const dur = document.createElement("span");
    dur.className = "ep-dur";
    dur.textContent = fmtDuration(ep.duration_sec);
    thumbWrap.append(img, dur);

    const body = document.createElement("div");
    body.className = "ep-body";
    const titleDiv = document.createElement("div");
    titleDiv.className = "ep-title";
    titleDiv.textContent = ep.title || "";

    const meta = document.createElement("div");
    meta.className = "ep-meta";
    const askSpan = document.createElement("span");
    askSpan.textContent = `Ask ${fmtMoney(ep.asking_price)}`;
    const badge = document.createElement("span");
    badge.className = ep.deal_closed ? "badge-deal" : "badge-walk";
    badge.textContent = ep.deal_closed ? `Paid ${fmtMoney(ep.final_offer)}` : "No deal";
    meta.append(askSpan, badge);

    body.append(titleDiv, meta);
    card.append(thumbWrap, body);
    card.addEventListener("click", () => {
      liveMode = false;
      modeTag.textContent = "Replay";
      modeTag.className = "meta-badge";
      backLiveBtn.classList.remove("hidden");
      loadEpisodeIntoPlayer(ep, 0);
      history.replaceState(null, "", `?ep=${encodeURIComponent(ep.episode_id)}`);
    });
    episodeGrid.appendChild(card);
  }
}

async function checkDeepLink() {
  const epId = new URLSearchParams(window.location.search).get("ep");
  if (!epId) return false;
  try {
    const res = await fetch(`/api/episodes/${encodeURIComponent(epId)}`);
    if (!res.ok) return false;
    const data = await res.json();
    if (!data.video_url) return false;
    const sc = data.script || {};
    liveMode = false;
    modeTag.textContent = "Replay";
    modeTag.className = "meta-badge";
    backLiveBtn.classList.remove("hidden");
    loadEpisodeIntoPlayer(
      {
        episode_id: data.episode_id,
        title: sc.title || data.episode_id,
        item_name: sc.item_name || "",
        asking_price: sc.asking_price || 0,
        appraised_value: sc.appraised_value || 0,
        final_offer: sc.final_offer || 0,
        deal_closed: Boolean(sc.deal_closed),
        video_url: data.video_url,
      },
      0
    );
    return true;
  } catch {
    return false;
  }
}

player.addEventListener("ended", () => {
  if (liveMode) {
    const endedId = currentEpisodeId;
    currentEpisodeId = null;
    if (lastUpNext && lastUpNext.episode_id && lastUpNext.episode_id !== endedId) {
      loadEpisodeIntoPlayer(lastUpNext, 0);
      setTimeout(() => refreshChannel(false), 1500);
    } else {
      refreshChannel(true);
    }
  } else {
    player.currentTime = 0;
    player.play().catch(() => {});
  }
});

backLiveBtn.addEventListener("click", () => {
  liveMode = true;
  currentEpisodeId = null;
  history.replaceState(null, "", window.location.pathname);
  refreshChannel(true);
});

(async () => {
  const deepLinked = await checkDeepLink();
  await refreshChannel(!deepLinked);
  await refreshArchive();
  setInterval(() => refreshChannel(false), 12000);
  setInterval(refreshArchive, 20000);
})();
