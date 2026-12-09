const player = document.getElementById("tv-player");
const emptyState = document.getElementById("tv-empty");
const unmuteBtn = document.getElementById("unmute-btn");
const pillLive = document.getElementById("pill-live");
const pillSpark = document.getElementById("pill-spark");
const modeTag = document.getElementById("mode-tag");
const nowTitle = document.getElementById("now-title");
const nowSub = document.getElementById("now-sub");
const upNextBox = document.getElementById("up-next-box");
const backLiveBtn = document.getElementById("back-live-btn");
const tickerText = document.getElementById("ticker-text");
const episodeGrid = document.getElementById("episode-grid");
const archiveCount = document.getElementById("archive-count");
const statSpent = document.getElementById("stat-spent");
const statDiscount = document.getElementById("stat-discount");
const statDeals = document.getElementById("stat-deals");
const inventoryList = document.getElementById("inventory-list");
const queueList = document.getElementById("queue-list");
const queueCounts = document.getElementById("queue-counts");
const submitForm = document.getElementById("submit-form");
const submitFeedback = document.getElementById("submit-feedback");

let liveMode = true;
let currentEpisodeId = null;

function fmtMoney(n) {
  return "$" + Number(n || 0).toLocaleString("en-US");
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
  const verdict = ep.deal_closed ? `SOLD FOR ${fmtMoney(ep.final_offer)}` : "WALKED OUT — NO DEAL";
  nowTitle.textContent = ep.title;
  nowSub.textContent = `${ep.item_name} • Asking ${fmtMoney(ep.asking_price)} → ${verdict}`;
  if (player.muted) unmuteBtn.classList.remove("hidden");
}

async function refreshChannel(forceSync = false) {
  const res = await fetch("/api/channel");
  const data = await res.json();

  if (!data.live || !data.now_playing) {
    emptyState.classList.remove("hidden");
    pillLive.textContent = "● STANDING BY";
    pillLive.classList.remove("on");
    upNextBox.textContent = "UP NEXT: Rendering pilot…";
    return;
  }

  pillLive.textContent = `● ON AIR (${data.playlist_count} DEALS)`;
  pillLive.classList.add("on");
  if (data.up_next) {
    upNextBox.textContent = `UP NEXT: ${data.up_next.title}`;
  }

  if (liveMode && (forceSync || !currentEpisodeId)) {
    modeTag.textContent = "LIVE BROADCAST";
    backLiveBtn.classList.add("hidden");
    loadEpisodeIntoPlayer(data.now_playing, data.offset_sec || 0);
  }

  // Production queue sidebar (built with safe DOM textContent — zero innerHTML XSS)
  queueList.replaceChildren();
  for (const r of data.now_rendering || []) {
    const li = document.createElement("li");
    const strong = document.createElement("strong");
    strong.textContent = "🎬 RENDERING: ";
    li.append(strong, document.createTextNode(r.item_name || ""));
    queueList.appendChild(li);
  }
  for (const q of data.queued_scripts || []) {
    const li = document.createElement("li");
    const strong = document.createElement("strong");
    strong.textContent = "📝 QUEUED: ";
    li.append(strong, document.createTextNode(`${q.item_name || ""} — ${fmtMoney(q.asking_price)}`));
    if (q.submitted_by) {
      const span = document.createElement("span");
      span.className = "muted";
      span.textContent = ` (by ${q.submitted_by})`;
      li.appendChild(span);
    }
    queueList.appendChild(li);
  }
  if (!queueList.childElementCount) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "Queue idle — endless loop running.";
    queueList.appendChild(li);
  }
}

async function refreshMeta() {
  const [statusRes, ledgerRes, epsRes] = await Promise.all([
    fetch("/api/status"),
    fetch("/api/ledger"),
    fetch("/api/episodes?status=ready&limit=40"),
  ]);
  const status = await statusRes.json();
  const ledger = await ledgerRes.json();
  const epsData = await epsRes.json();

  const sm = status.spark_mode || {};
  pillSpark.textContent = `SPARK: ${(sm.mode || "local").toUpperCase()}`;

  const c = status.counts || {};
  queueCounts.textContent = `${c.ready || 0} ready • ${c.scripted || 0} scripted`;

  statSpent.textContent = fmtMoney(ledger.total_cash_spent);
  statDiscount.textContent = `${ledger.average_discount_pct || 0}%`;
  statDeals.textContent = `${ledger.deals_closed || 0} / ${ledger.walk_outs || 0}`;

  const inv = ledger.inventory || [];
  inventoryList.replaceChildren();
  if (inv.length) {
    for (const item of inv) {
      const li = document.createElement("li");
      const row = document.createElement("div");
      row.className = "inv-row";
      const nameSpan = document.createElement("span");
      nameSpan.textContent = item.item_name || "";
      const paidSpan = document.createElement("span");
      paidSpan.className = "inv-paid";
      paidSpan.textContent = fmtMoney(item.paid);
      row.append(nameSpan, paidSpan);

      const ask = document.createElement("div");
      ask.className = "inv-ask";
      ask.textContent = `Asked ${fmtMoney(item.asking_price)} • Appraised ${fmtMoney(item.appraised_value)}`;
      li.append(row, ask);
      inventoryList.appendChild(li);
    }
  } else {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "No items purchased yet.";
    inventoryList.appendChild(li);
  }

  const readyEps = epsData.episodes || [];
  archiveCount.textContent = `${readyEps.length} episodes`;
  episodeGrid.replaceChildren();
  if (readyEps.length) {
    for (const ep of readyEps) {
      const card = document.createElement("article");
      card.className = "ep-card";
      card.dataset.id = ep.episode_id || "";

      const img = document.createElement("img");
      img.className = "ep-thumb";
      img.src = ep.thumb_url || "";
      img.alt = ep.title || "";
      img.loading = "lazy";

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
      badge.textContent = ep.deal_closed ? `PAID ${fmtMoney(ep.final_offer)}` : "NO DEAL";
      meta.append(askSpan, badge);

      body.append(titleDiv, meta);
      card.append(img, body);
      card.addEventListener("click", () => {
        liveMode = false;
        modeTag.textContent = "ON-DEMAND REPLAY";
        backLiveBtn.classList.remove("hidden");
        loadEpisodeIntoPlayer(ep, 0);
      });
      episodeGrid.appendChild(card);
    }
  } else {
    const p = document.createElement("p");
    p.className = "muted small";
    p.textContent = "Finished episodes will appear here automatically.";
    episodeGrid.appendChild(p);
  }

  if (readyEps.length) {
    tickerText.textContent = readyEps
      .slice(0, 6)
      .map(e => `${e.item_name.toUpperCase()} (ASK ${fmtMoney(e.asking_price)} → ${e.deal_closed ? "SOLD " + fmtMoney(e.final_offer) : "WALKED"})`)
      .join("   ★   ");
  }
}

player.addEventListener("ended", () => {
  if (liveMode) {
    currentEpisodeId = null;
    refreshChannel(true);
  } else {
    player.currentTime = 0;
    player.play().catch(() => {});
  }
});

unmuteBtn.addEventListener("click", () => {
  player.muted = false;
  unmuteBtn.classList.add("hidden");
  player.play().catch(() => {});
});

backLiveBtn.addEventListener("click", () => {
  liveMode = true;
  currentEpisodeId = null;
  refreshChannel(true);
});

submitForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(submitForm);
  const payload = {
    item_name: fd.get("item_name"),
    asking_price: Number(fd.get("asking_price") || 25000),
    submitted_by: fd.get("submitted_by") || "Walk-In Viewer",
    notes: fd.get("notes") || "",
  };
  submitFeedback.textContent = "Pitching to Brick…";
  try {
    const res = await fetch("/api/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await res.text());
    submitForm.reset();
    submitFeedback.textContent = "Queued! Brick is calling a buddy who knows all about this.";
    refreshChannel(false);
    refreshMeta();
  } catch (err) {
    submitFeedback.textContent = "Submission failed: " + err.message;
  }
});

refreshChannel(true);
refreshMeta();
setInterval(() => refreshChannel(false), 12000);
setInterval(refreshMeta, 15000);
