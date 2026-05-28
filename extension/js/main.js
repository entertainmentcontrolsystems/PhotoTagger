/**
 * main.js — PhotoTagger Bridge Panel Logic
 * ─────────────────────────────────────────
 * Communicates with the local Python Flask server on localhost:7842.
 * Uses CSInterface to talk to Bridge via ExtendScript.
 */

const API      = "http://127.0.0.1:7842";
const POLL_MS  = 1200;   // status poll interval

let cs;              // CSInterface instance
let pollTimer;       // setInterval handle
let lastLogLen = 0;  // for incremental log display
let currentFolder = "";

// ── Initialise ───────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
  cs = new CSInterface();

  // Wire up buttons
  document.getElementById("btnFromBridge").addEventListener("click", pullFolderFromBridge);
  document.getElementById("btnStart")     .addEventListener("click", startTagging);
  document.getElementById("btnStop")      .addEventListener("click", stopTagging);
  document.getElementById("btnRefresh")   .addEventListener("click", refreshBridgeMetadata);

  // Pull the current Bridge folder immediately on panel open
  pullFolderFromBridge();

  // Start server health check loop
  startPolling();
});

// ── Server communication ─────────────────────────────────────────────────────

async function apiFetch(path, options = {}) {
  try {
    const r = await fetch(API + path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    return await r.json();
  } catch (e) {
    return null;   // server not running
  }
}

function startPolling() {
  pollTimer = setInterval(pollStatus, POLL_MS);
  pollStatus();   // immediate first check
}

async function pollStatus() {
  const data = await apiFetch("/status");

  if (!data) {
    setBadge("offline");
    document.getElementById("modelStatus").textContent =
      "Server offline — run run_server.bat";
    document.getElementById("btnStart").disabled = true;
    return;
  }

  // Server is alive
  if (data.models_loading) {
    setBadge("loading");
    document.getElementById("modelStatus").textContent = "Loading AI models…";
    document.getElementById("btnStart").disabled = true;
  } else if (data.models_loaded) {
    setBadge("online");
    document.getElementById("modelStatus").textContent =
      "Models ready  ·  ExifTool: " + (data.exiftool ? "✓" : "✗ missing");
    document.getElementById("btnStart").disabled = data.running || !currentFolder;
  } else {
    setBadge("offline");
    document.getElementById("modelStatus").textContent = "Models not loaded";
  }

  // Update stats
  setStatText("statFound",     data.found     || "—");
  setStatText("statProcessed", data.processed || "—");
  setStatText("statTagged",    data.tagged    || "—");
  setStatText("statErrors",    data.errors    || "—");
  setStatText("statSkipped",   data.skipped   || "—");
  setStatText("statElapsed",   data.elapsed   || "—");

  // Progress
  document.getElementById("progressBar").style.width = (data.progress || 0) + "%";
  document.getElementById("currentFile").textContent  = data.current_file || "";

  // Stop button
  document.getElementById("btnStop").disabled = !data.running;
  if (data.running) {
    document.getElementById("btnStart").disabled = true;
  }

  // Append new log lines
  appendLog(data.log || []);

  // Auto-refresh Bridge metadata when job completes
  if (data.done && !data.running && currentFolder) {
    refreshBridgeMetadata();
    data.done = false;  // prevent repeated refresh
  }
}

// ── Actions ───────────────────────────────────────────────────────────────────

function pullFolderFromBridge() {
  if (!cs) return;
  cs.evalScript("getCurrentFolder()", (result) => {
    if (result && result !== "EvalScript error." && result.trim() !== "") {
      currentFolder = result.trim();
      document.getElementById("folderInput").value = currentFolder;
      document.getElementById("btnStart").disabled = false;
    }
  });
}

async function startTagging() {
  if (!currentFolder) {
    alert("No folder selected. Click '↺ Bridge' to use the current Bridge folder.");
    return;
  }
  lastLogLen = 0;   // reset log display
  clearLog();

  const body = {
    folder:        currentFolder,
    skip_tagged:   document.getElementById("chkSkip").checked,
    write_caption: document.getElementById("chkCaption").checked,
  };

  const r = await apiFetch("/start", {
    method: "POST",
    body: JSON.stringify(body),
  });

  if (r && !r.ok) {
    appendLogLine({ time: "--:--:--", msg: "Error: " + r.msg, level: "error" });
  }

  document.getElementById("btnStart").disabled = true;
  document.getElementById("btnStop") .disabled = false;
}

async function stopTagging() {
  await apiFetch("/stop", { method: "POST" });
  document.getElementById("btnStop").disabled = true;
}

function refreshBridgeMetadata() {
  if (!cs || !currentFolder) return;
  const path = currentFolder.replace(/\//g, "\\\\");
  cs.evalScript(`refreshFolderMetadata("${path}")`, (r) => {
    appendLogLine({ time: ts(), msg: "Bridge metadata refreshed.", level: "dim" });
  });
}

// ── Log display ───────────────────────────────────────────────────────────────

function appendLog(entries) {
  const newEntries = entries.slice(lastLogLen);
  lastLogLen = entries.length;
  newEntries.forEach(appendLogLine);
}

function appendLogLine(entry) {
  const log   = document.getElementById("log");
  const line  = document.createElement("div");
  line.className = "log-line";

  const timeSpan = document.createElement("span");
  timeSpan.className = "log-time";
  timeSpan.textContent = entry.time;

  const msgSpan = document.createElement("span");
  msgSpan.className = "level-" + (entry.level || "info");
  msgSpan.textContent = entry.msg;

  line.appendChild(timeSpan);
  line.appendChild(msgSpan);
  log.appendChild(line);
  log.scrollTop = log.scrollHeight;
}

function clearLog() {
  document.getElementById("log").innerHTML = "";
}

// ── Utilities ─────────────────────────────────────────────────────────────────

function setBadge(state) {
  const b = document.getElementById("serverBadge");
  b.className = "badge badge-" + state;
  b.textContent = state === "online"  ? "Server online"  :
                  state === "loading" ? "Loading models…" :
                                        "Server offline";
}

function setStatText(id, val) {
  document.getElementById(id).textContent = val;
}

function ts() {
  return new Date().toTimeString().slice(0, 8);
}
