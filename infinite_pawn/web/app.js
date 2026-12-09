const player = document.getElementById("tv-player");
const emptyState = document.getElementById("tv-empty");
const unmuteBtn = document.getElementById("unmute-btn");
const pillLive = document.getElementById("pill-live");
const pillSpark = document.getElementById("pill-spark");
const modeTag = document.getElementById("mode-tag");
const verdictPill = document.getElementById("verdict-pill");
const submitterPill = document.getElementById("submitter-pill");
const nowTitle = document.getElementById("now-title");
const nowSub = document.getElementById("now-sub");
const upNextBox = document.getElementById("up-next-box");
const backLiveBtn = document.getElementById("back-live-btn");
const shareBtn = document.getElementById("share-btn");
const scriptToggleBtn = document.getElementById("script-toggle-btn");
const scriptCloseBtn = document.getElementById("script-close-btn");
const scriptDrawer = document.getElementById("script-drawer");
const triviaBox = document.getElementById("trivia-box");
const transcriptList = document.getElementById("transcript-list");
const dealStrip = document.getElementById("deal-strip");
const stripAsk = document.getElementById("strip-ask");
const stripAppraised = document.getElementById("strip-appraised");
const stripOffer = document.getElementById("strip-offer");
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
const inputItem = document.getElementById("input-item");
const inputPrice = document.getElementById("input-price");
const inputNotes = document.getElementById("input-notes");

let liveMode = true;
let currentEpisodeId = null;
let loadedScriptForId = null;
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
  pillLive.append(dot, document.createTextNode(text));
  pillLive.classList.toggle("on", Boolean(on));
}

function updateVoteCounts(votes) {
  const v = votes || {};
  for (const kind of ["robbery", "fair_deal", "call_buddy"]) {
    const el = document.getElementById(`vote-${kind}`);
    if (el) el.textContent = String(Number(v[kind] || 0));
  }
}

async function loadEpisodeTranscript(epId) {
  if (!epId || loadedScriptForId === epId) return;
  try {
    const res = await fetch(`/api/episodes/${encodeURIComponent(epId)}`);
    if (!res.ok) return;
    const data = await res.json();
    loadedScriptForId = epId;
    updateVoteCounts(data.votes);

    const script = data.script || {};
    const facts = script.history_facts || [];
    triviaBox.replaceChildren();
    if (facts.length) {
      const label = document.createElement("strong");
      label.textContent = "HISTORY TRIVIA CARD";
      const ul = document.createElement("ul");
      for (const f of facts) {
        const li = document.createElement("li");
        li.textContent = f;
        ul.appendChild(li);
      }
      triviaBox.append(label, ul);
      triviaBox.classList.remove("hidden");
    } else {
      triviaBox.classList.add("hidden");
    }

    transcriptList.replaceChildren();
    for (const shot of script.shots || []) {
      const li = document.createElement("li");
      const sp = document.createElement("span");
      sp.className = "transcript-speaker";
      sp.textContent = `${shot.speaker_display || shot.speaker || "SPEAKER"}:`;
      li.append(sp, document.createTextNode(shot.dialogue || ""));
      transcriptList.appendChild(li);
    }
  } catch {
    // non-fatal
  }
}

function loadEpisodeIntoPlayer(ep, seekSec = 0) {
  if (!ep || !ep.video_url) return;
  emptyState.classList.add("hidden");
  if (currentEpisodeId !== ep.episode_id) {
    currentEpisodeId = ep.episode_id;
    loadedScriptForId = null;
    player.src = ep.video_url;
    player.onloadedmetadata = () => {
      if (seekSec > 1 && seekSec < (player.duration || 0) - 2) {
        player.currentTime = seekSec;
      }
      player.play().catch(() => {});
    };
    if (!scriptDrawer.classList.contains("hidden")) {
      loadEpisodeTranscript(currentEpisodeId);
    }
  }

  const verdict = ep.deal_closed ? `CASH PAID ${fmtMoney(ep.final_offer)}` : "WALKED OUT • NO DEAL";
  nowTitle.textContent = ep.title || "";
  nowSub.textContent = `${ep.item_name || ""} • Asking ${fmtMoney(ep.asking_price)} → ${verdict}`;

  verdictPill.textContent = ep.deal_closed ? "DEAL CLOSED" : "NO DEAL";
  verdictPill.className = `verdict-pill ${ep.deal_closed ? "deal" : "walk"}`;
  if (ep.submitted_by) {
    submitterPill.textContent = `PITCHED BY ${ep.submitted_by.toUpperCase()}`;
    submitterPill.classList.remove("hidden");
  } else {
    submitterPill.classList.add("hidden");
  }

  stripAsk.textContent = fmtMoney(ep.asking_price);
  stripAppraised.textContent = ep.appraised_value ? fmtMoney(ep.appraised_value) : "—";
  stripOffer.textContent = ep.final_offer ? fmtMoney(ep.final_offer) : "PASS";
  updateVoteCounts(ep.votes);
  dealStrip.classList.remove("hidden");
  shareBtn.classList.remove("hidden");
  scriptToggleBtn.classList.remove("hidden");

  if (player.muted) unmuteBtn.classList.remove("hidden");
  for (const card of episodeGrid.querySelectorAll(".ep-card")) {
    card.classList.toggle("active", card.dataset.id === currentEpisodeId);
  }
}

async function refreshChannel(forceSync = false) {
  const res = await fetch("/api/channel");
  const data = await res.json();

  if (!data.live || !data.now_playing) {
    emptyState.classList.remove("hidden");
    setLiveBadge("STANDING BY", false);
    upNextBox.textContent = "UP NEXT: Rendering pilot…";
  } else {
    setLiveBadge(`ON AIR (${data.playlist_count} DEALS)`, true);
    lastUpNext = data.up_next || null;
    if (data.up_next) {
      upNextBox.textContent = `UP NEXT: ${data.up_next.title}`;
    }
    if (liveMode && (forceSync || !currentEpisodeId)) {
      modeTag.textContent = "LIVE BROADCAST";
      backLiveBtn.classList.add("hidden");
      loadEpisodeIntoPlayer(data.now_playing, data.offset_sec || 0);
    }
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
      badge.textContent = ep.deal_closed ? `PAID ${fmtMoney(ep.final_offer)}` : "NO DEAL";
      meta.append(askSpan, badge);

      body.append(titleDiv, meta);
      card.append(thumbWrap, body);
      card.addEventListener("click", () => {
        liveMode = false;
        modeTag.textContent = "ON-DEMAND REPLAY";
        backLiveBtn.classList.remove("hidden");
        loadEpisodeIntoPlayer(ep, 0);
        history.replaceState(null, "", `?ep=${encodeURIComponent(ep.episode_id)}`);
      });
      episodeGrid.appendChild(card);
    }

    tickerText.textContent = readyEps
      .slice(0, 8)
      .map(e => `${(e.item_name || "").toUpperCase()} (ASK ${fmtMoney(e.asking_price)} → ${e.deal_closed ? "SOLD " + fmtMoney(e.final_offer) : "WALKED"})`)
      .join("   ★   ");
  } else {
    const p = document.createElement("p");
    p.className = "muted small";
    p.textContent = "Finished episodes will appear here automatically.";
    episodeGrid.appendChild(p);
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
    modeTag.textContent = "SHARED DEAL REPLAY";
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
        submitted_by: sc.submitted_by || "",
        votes: data.votes,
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
    // If server clock is a fraction of a second behind local playback end, advance cleanly to up_next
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

// Quick TV keyboard controls (ignore while typing in inputs/textareas)
document.addEventListener("keydown", (ev) => {
  const tag = (ev.target && ev.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  if (ev.key === "m" || ev.key === "M") {
    player.muted = !player.muted;
    unmuteBtn.classList.toggle("hidden", !player.muted);
  } else if (ev.key === " ") {
    ev.preventDefault();
    if (player.paused) player.play().catch(() => {});
    else player.pause();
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
  history.replaceState(null, "", window.location.pathname);
  refreshChannel(true);
});

shareBtn.addEventListener("click", async () => {
  if (!currentEpisodeId) return;
  const url = `${window.location.origin}/?ep=${encodeURIComponent(currentEpisodeId)}`;
  try {
    await navigator.clipboard.writeText(url);
    shareBtn.textContent = "✓ LINK COPIED";
    setTimeout(() => {
      shareBtn.textContent = "🔗 SHARE DEAL";
    }, 1800);
  } catch {
    window.prompt("Copy direct link to this deal:", url);
  }
});

scriptToggleBtn.addEventListener("click", () => {
  const willOpen = scriptDrawer.classList.contains("hidden");
  scriptDrawer.classList.toggle("hidden", !willOpen);
  if (willOpen && currentEpisodeId) {
    loadEpisodeTranscript(currentEpisodeId);
  }
});

scriptCloseBtn.addEventListener("click", () => {
  scriptDrawer.classList.add("hidden");
});

for (const btn of document.querySelectorAll(".vote-btn")) {
  btn.addEventListener("click", async () => {
    if (!currentEpisodeId) return;
    const kind = btn.dataset.vote;
    try {
      const res = await fetch(`/api/episodes/${encodeURIComponent(currentEpisodeId)}/vote`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind }),
      });
      if (res.ok) {
        const data = await res.json();
        updateVoteCounts(data.votes);
      }
    } catch {
      // ignore transient network glitch
    }
  });
}

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    inputItem.value = chip.dataset.item || "";
    inputPrice.value = chip.dataset.price || "15000";
    inputNotes.value = chip.dataset.notes || "";
    inputItem.focus();
  });
}

submitForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(submitForm);
  const itemName = String(fd.get("item_name") || "").trim();
  if (itemName.length < 3) {
    submitFeedback.textContent = "Give your item a real name (at least 3 characters).";
    return;
  }
  const payload = {
    item_name: itemName,
    asking_price: Number(fd.get("asking_price") || 15000),
    submitted_by: String(fd.get("submitted_by") || "").trim() || "Walk-In Viewer",
    notes: String(fd.get("notes") || "").trim(),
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
    submitFeedback.textContent = "Queued! You're next in line at the glass counter.";
    refreshChannel(false);
    refreshMeta();
  } catch (err) {
    submitFeedback.textContent = "Submission failed: " + err.message;
  }
});

(async () => {
  const deepLinked = await checkDeepLink();
  await refreshChannel(!deepLinked);
  await refreshMeta();
  setInterval(() => refreshChannel(false), 12000);
  setInterval(refreshMeta, 15000);
})();
