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

  // Production queue sidebar
  const items = [];
  for (const r of data.now_rendering || []) {
    items.push(`<li><strong>🎬 RENDERING:</strong> ${r.item_name}</li>`);
  }
  for (const q of data.queued_scripts || []) {
    const by = q.submitted_by ? ` <span class="muted">(by ${q.submitted_by})</span>` : "";
    items.push(`<li><strong>📝 QUEUED:</strong> ${q.item_name} — ${fmtMoney(q.asking_price)}${by}</li>`);
  }
  queueList.innerHTML = items.length ? items.join("") : `<li class="muted">Queue idle — endless loop running.</li>`;
}

async function refreshMeta() {
  const [statusRes, ledgerRes, epsRes] = await Promise.all([
    fetch("/api/status"),
    fetch("/api/ledger"),
    fetch("/api/episodes?limit=40"),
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
  inventoryList.innerHTML = inv.length
    ? inv.map(item => `
        <li>
          <div class="inv-row">
            <span>${item.item_name}</span>
            <span class="inv-paid">${fmtMoney(item.paid)}</span>
          </div>
          <div class="inv-ask">Asked ${fmtMoney(item.asking_price)} • Appraised ${fmtMoney(item.appraised_value)}</div>
        </li>
      `).join("")
    : `<li class="muted">No cursed junk purchased yet.</li>`;

  const readyEps = (epsData.episodes || []).filter(e => e.status === "ready");
  archiveCount.textContent = `${readyEps.length} episodes`;
  episodeGrid.innerHTML = readyEps.length
    ? readyEps.map(ep => `
        <article class="ep-card" data-id="${ep.episode_id}">
          <img class="ep-thumb" src="${ep.thumb_url}" alt="${ep.title}" loading="lazy" />
          <div class="ep-body">
            <div class="ep-title">${ep.title}</div>
            <div class="ep-meta">
              <span>Ask ${fmtMoney(ep.asking_price)}</span>
              <span class="${ep.deal_closed ? "badge-deal" : "badge-walk"}">
                ${ep.deal_closed ? "PAID " + fmtMoney(ep.final_offer) : "NO DEAL"}
              </span>
            </div>
          </div>
        </article>
      `).join("")
    : `<p class="muted small">Finished episodes will appear here automatically.</p>`;

  for (const card of episodeGrid.querySelectorAll(".ep-card")) {
    card.addEventListener("click", () => {
      const ep = readyEps.find(e => e.episode_id === card.dataset.id);
      if (!ep) return;
      liveMode = false;
      modeTag.textContent = "ON-DEMAND REPLAY";
      backLiveBtn.classList.remove("hidden");
      loadEpisodeIntoPlayer(ep, 0);
    });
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
