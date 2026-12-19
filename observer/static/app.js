(() => {
  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  const STORAGE_KEY_SECONDS = "observer.slideClearSeconds";
  const STORAGE_KEY_CAM_MODE = "observer.cameraMode";
  const STORAGE_KEY_JOG_STEP = "observer.stageJogStepDeg";
  const STORAGE_KEY_JOG_SPEED_XY = "observer.stageJogSpeedXY";
  const STORAGE_KEY_JOG_SPEED_Z = "observer.stageJogSpeedZ";
  const STORAGE_KEY_SIDEBAR_W = "observer.sidebarWidthPx";
  const STORAGE_KEY_FEED_H = "observer.feedHeightPx";
  const SIDEBAR_MIN_PX = 340;
  const SIDEBAR_MAX_PX = 620;
  const SIDEBAR_DEFAULT_PX = 430;
  const FEED_H_MIN_PX = 220;
  const INTEGRATED_RE = /integrated|built-in|facetime|ir camera|studio effects|virtual|obs\b/i;

  const el = {
    // Workspace view tabs & layout splitters
    appRoot: document.getElementById("matlab-app"),
    workspace: document.getElementById("desktop-workspace"),
    ribbonTabs: Array.from(document.querySelectorAll(".ribbon-tab")),
    lanSharePill: document.getElementById("lan-share-pill"),
    readonlyBadge: document.getElementById("readonly-badge"),
    viewerFullscreenBtn: document.getElementById("viewer-fullscreen-btn"),
    clipReadonlyCaption: document.getElementById("clip-readonly-caption"),
    feedSplitter: document.getElementById("feed-splitter"),
    feedHeightSplitter: document.getElementById("feed-height-splitter"),
    feedExpandBtn: document.getElementById("feed-expand-btn"),
    watchObjVal: document.getElementById("watch-obj-val"),
    watchSharpVal: document.getElementById("watch-sharp-val"),
    watchMicrobesVal: document.getElementById("watch-microbes-val"),
    watchAiBadge: document.getElementById("watch-ai-badge"),
    watchTakeoverBtn: document.getElementById("watch-takeover-btn"),
    watchEstopBtn: document.getElementById("watch-estop-btn"),
    watchLogToggleBtn: document.getElementById("watch-log-toggle-btn"),
    watchLogCloseBtn: document.getElementById("watch-log-close-btn"),

    // Relay / Serial elements
    connPill: document.getElementById("conn-pill"),
    connLabel: document.getElementById("conn-label"),
    portSelect: document.getElementById("port-select"),
    refreshPortsBtn: document.getElementById("refresh-ports-btn"),
    connectBtn: document.getElementById("connect-btn"),
    pumpCard: document.getElementById("pump-card"),
    relayLamp: document.getElementById("relay-lamp"),
    relayBadge: document.getElementById("relay-badge"),
    secondsInput: document.getElementById("seconds-input"),
    decBtn: document.getElementById("dec-btn"),
    incBtn: document.getElementById("inc-btn"),
    presetChips: Array.from(document.querySelectorAll(".preset-chip")),
    progressStatus: document.getElementById("progress-status"),
    countdownReadout: document.getElementById("countdown-readout"),
    progressFill: document.getElementById("progress-fill"),
    clearBtn: document.getElementById("clear-btn"),
    clearBtnText: document.getElementById("clear-btn-text"),
    stopBtn: document.getElementById("stop-btn"),
    stopBtnText: document.getElementById("stop-btn-text"),
    errorBanner: document.getElementById("error-banner"),
    portMeta: document.getElementById("port-meta"),
    eventLog: document.getElementById("event-log"),
    footerStatus: document.getElementById("footer-status"),
    footerHardware: document.getElementById("footer-hardware"),

    // Stage / Dynamixel elements
    stageConnPill: document.getElementById("stage-conn-pill"),
    stageConnLabel: document.getElementById("stage-conn-label"),
    stagePortSelect: document.getElementById("stage-port-select"),
    stageRefreshPortsBtn: document.getElementById("stage-refresh-ports-btn"),
    stageConnectBtn: document.getElementById("stage-connect-btn"),
    stageEstopBtn: document.getElementById("stage-estop-btn"),
    stageLamp: document.getElementById("stage-lamp"),
    stageBusMeta: document.getElementById("stage-bus-meta"),
    stageTabButtons: Array.from(document.querySelectorAll("[data-stage-tab]")),
    stageTabControl: document.getElementById("stage-tab-control"),
    stageTabTracker: document.getElementById("stage-tab-tracker"),
    stageTabHoming: document.getElementById("stage-tab-homing"),
    stageTabSetup: document.getElementById("stage-tab-setup"),
    objChips: Array.from(document.querySelectorAll(".obj-chip")),
    objRetractBtn: document.getElementById("obj-retract-btn"),
    objApproachBtn: document.getElementById("obj-approach-btn"),
    objSpecStrip: document.getElementById("obj-spec-strip"),
    homingObjTitle: document.getElementById("homing-obj-title"),
    homingZsignSelect: document.getElementById("homing-zsign-select"),
    homingObjSummary: document.getElementById("homing-obj-summary"),
    homingMemFocusBtn: document.getElementById("homing-mem-focus-btn"),
    homingMemFocusXyBtn: document.getElementById("homing-mem-focus-xy-btn"),
    homingZfloorBtn: document.getElementById("homing-zfloor-btn"),
    homingZceilBtn: document.getElementById("homing-zceil-btn"),
    homingSwapzBtn: document.getElementById("homing-swapz-btn"),
    homingXyBoundBtns: Array.from(document.querySelectorAll("[data-xy-bound]")),
    homingXySummary: document.getElementById("homing-xy-summary"),
    homingSwapzReadout: document.getElementById("homing-swapz-readout"),
    clearanceZInput: document.getElementById("clearance-z-input"),
    clearanceZSaveBtn: document.getElementById("clearance-z-save-btn"),
    clearanceZAutoBtn: document.getElementById("clearance-z-auto-btn"),
    clearanceXInput: document.getElementById("clearance-x-input"),
    clearanceXSaveBtn: document.getElementById("clearance-x-save-btn"),
    clearanceXHereBtn: document.getElementById("clearance-x-here-btn"),
    clearanceXClearBtn: document.getElementById("clearance-x-clear-btn"),
    clearanceDeltaInput: document.getElementById("clearance-delta-input"),
    clearanceDeltaSaveBtn: document.getElementById("clearance-delta-save-btn"),
    crashGuardToggle: document.getElementById("crash-guard-toggle"),
    crashGuardMeta: document.getElementById("crash-guard-meta"),

    // Whole-Slide Photogrammetry / Slide Map elements
    scansCountBadge: document.getElementById("scans-count-badge"),
    scanLamp: document.getElementById("scan-lamp"),
    scanStateBadge: document.getElementById("scan-state-badge"),
    scanColsInput: document.getElementById("scan-cols-input"),
    scanRowsInput: document.getElementById("scan-rows-input"),
    scanOverlapSelect: document.getElementById("scan-overlap-select"),
    scanScopeSelect: document.getElementById("scan-scope-select"),
    scanAfSelect: document.getElementById("scan-af-select"),
    scanLookSelect: document.getElementById("scan-look-select"),
    scanPresetBtns: Array.from(document.querySelectorAll(".scan-preset-btn")),
    scanStartBtn: document.getElementById("scan-start-btn"),
    scanAbortBtn: document.getElementById("scan-abort-btn"),
    scanProgressMsg: document.getElementById("scan-progress-msg"),
    scanProgressPct: document.getElementById("scan-progress-pct"),
    scanProgressFill: document.getElementById("scan-progress-fill"),
    scanErrorBanner: document.getElementById("scan-error-banner"),
    scanRefreshBtn: document.getElementById("scan-refresh-btn"),
    scanHistoryList: document.getElementById("scan-history-list"),
    scanSpecimensList: document.getElementById("scan-specimens-list"),
    scanSpecimensCount: document.getElementById("scan-specimens-count"),
    scanPinsToggleBtn: document.getElementById("scan-pins-toggle-btn"),
    scanSpecimenPins: document.getElementById("scan-specimen-pins"),
    scanMapTitle: document.getElementById("scan-map-title"),
    scanMapMeta: document.getElementById("scan-map-meta"),
    scanGotoToggleBtn: document.getElementById("scan-goto-toggle-btn"),
    scanZoomResetBtn: document.getElementById("scan-zoom-reset-btn"),
    scanZoomInBtn: document.getElementById("scan-zoom-in-btn"),
    scanZoomOutBtn: document.getElementById("scan-zoom-out-btn"),
    scanZoomFitBtn: document.getElementById("scan-zoom-fit-btn"),
    scanDownloadLink: document.getElementById("scan-download-link"),
    scanDeleteBtn: document.getElementById("scan-delete-btn"),
    scanMapViewport: document.getElementById("scan-map-viewport"),
    scanMapStage: document.getElementById("scan-map-stage"),
    scanMapImg: document.getElementById("scan-map-img"),
    scanMapEmpty: document.getElementById("scan-map-empty"),

    // Vision / Autonomy elements
    visionLamp: document.getElementById("vision-lamp"),
    visionModeSelect: document.getElementById("vision-mode-select"),
    visionObjSelect: document.getElementById("vision-obj-select"),
    visionApplyBtn: document.getElementById("vision-apply-btn"),
    visionAutorec: document.getElementById("vision-autorec"),
    visionZchase: document.getElementById("vision-zchase"),
    visionHud: document.getElementById("vision-hud"),
    visionStateBadge: document.getElementById("vision-state-badge"),
    visionFpsReadout: document.getElementById("vision-fps-readout"),
    visionTargetTitle: document.getElementById("vision-target-title"),
    visionUnlockBtn: document.getElementById("vision-unlock-btn"),
    visionTargetMetrics: document.getElementById("vision-target-metrics"),
    visionServoCmd: document.getElementById("vision-servo-cmd"),
    calZfloorBtn: document.getElementById("cal-zfloor-btn"),
    calZceilBtn: document.getElementById("cal-zceil-btn"),
    calXyBtn: document.getElementById("cal-xy-btn"),
    calStatusText: document.getElementById("cal-status-text"),
    visionTracksTbody: document.getElementById("vision-tracks-tbody"),
    encountersRefreshBtn: document.getElementById("encounters-refresh-btn"),
    openClipsTabBtn: document.getElementById("open-clips-tab-btn"),
    encountersTbody: document.getElementById("encounters-tbody"),
    clipsCountBadge: document.getElementById("clips-count-badge"),
    clipVideo: document.getElementById("clip-video"),
    clipVideoPlaceholder: document.getElementById("clip-video-placeholder"),
    clipVideoLoading: document.getElementById("clip-video-loading"),
    clipPlayerId: document.getElementById("clip-player-id"),
    clipPlayerObj: document.getElementById("clip-player-obj"),
    clipPrevBtn: document.getElementById("clip-prev-btn"),
    clipNextBtn: document.getElementById("clip-next-btn"),
    clipSpeedBtns: Array.from(document.querySelectorAll(".clip-speed-btn")),
    clipLoopToggle: document.getElementById("clip-loop-toggle"),
    clipDownloadBtn: document.getElementById("clip-download-btn"),
    clipRevealBtn: document.getElementById("clip-reveal-btn"),
    clipStarBtn: document.getElementById("clip-star-btn"),
    clipStabilizeBtn: document.getElementById("clip-stabilize-btn"),
    clipDeleteBtn: document.getElementById("clip-delete-btn"),
    clipCropImg: document.getElementById("clip-crop-img"),
    clipCropEmpty: document.getElementById("clip-crop-empty"),
    clipMQ: document.getElementById("clip-m-q"),
    clipMSmooth: document.getElementById("clip-m-smooth"),
    clipMF: document.getElementById("clip-m-f"),
    clipMDur: document.getElementById("clip-m-dur"),
    clipMSpd: document.getElementById("clip-m-spd"),
    clipMMulti: document.getElementById("clip-m-multi"),
    clipMSize: document.getElementById("clip-m-size"),
    clipTaxonInput: document.getElementById("clip-taxon-input"),
    clipNotesInput: document.getElementById("clip-notes-input"),
    clipSaveNoteBtn: document.getElementById("clip-save-note-btn"),
    clipLibSummary: document.getElementById("clip-lib-summary"),
    clipRegradeBtn: document.getElementById("clip-regrade-btn"),
    clipRefreshBtn: document.getElementById("clip-refresh-btn"),
    clipPruneBtn: document.getElementById("clip-prune-btn"),
    clipFilterBtns: Array.from(document.querySelectorAll(".clip-filter-btn")),
    clipSortSelect: document.getElementById("clip-sort-select"),
    clipLibraryList: document.getElementById("clip-library-list"),
    visionErrorBanner: document.getElementById("vision-error-banner"),
    stepChips: Array.from(document.querySelectorAll(".step-chip")),
    speedChips: Array.from(document.querySelectorAll(".speed-chip")),
    stageTorqueOnBtn: document.getElementById("stage-torque-on-btn"),
    stageTorqueOffBtn: document.getElementById("stage-torque-off-btn"),
    stageHomeAllBtn: document.getElementById("stage-home-all-btn"),
    stageStopBtn: document.getElementById("stage-stop-btn"),
    quickFocusBtn: document.getElementById("quick-focus-btn"),
    fineFocusBtn: document.getElementById("fine-focus-btn"),
    bioPlaneBtn: document.getElementById("bio-plane-btn"),
    nextFocusBtn: document.getElementById("next-focus-btn"),
    holdFocusBtn: document.getElementById("hold-focus-btn"),
    spotLifeBtn: document.getElementById("spot-life-btn"),
    focusPlaneReadout: document.getElementById("focus-plane-readout"),
    aiControlPill: document.getElementById("ai-control-pill"),
    aiControlLabel: document.getElementById("ai-control-label"),
    aiStatusPanel: document.getElementById("ai-status-panel"),
    aiPanelLamp: document.getElementById("ai-panel-lamp"),
    aiPanelModeBadge: document.getElementById("ai-panel-mode-badge"),
    aiTakeoverBtn: document.getElementById("ai-takeover-btn"),
    aiBannerRow: document.getElementById("ai-banner-row"),
    aiBannerText: document.getElementById("ai-banner-text"),
    aiMetricSharp: document.getElementById("ai-metric-sharp"),
    aiMetricBand: document.getElementById("ai-metric-band"),
    aiMetricTracks: document.getElementById("ai-metric-tracks"),
    aiMetricZpred: document.getElementById("ai-metric-zpred"),
    sharpnessCanvas: document.getElementById("sharpness-sparkline"),
    aiTabButtons: Array.from(document.querySelectorAll("[data-ai-tab]")),
    aiTabPanes: {
      live: document.getElementById("ai-tab-live"),
      mission: document.getElementById("ai-tab-mission"),
      targets: document.getElementById("ai-tab-targets"),
    },
    aiTargetsTabLabel: document.getElementById("ai-targets-tab-label"),
    zColumnCanvas: document.getElementById("z-column-canvas"),
    zPlaneChips: document.getElementById("z-plane-chips"),
    zDiveStepBtn: document.getElementById("z-dive-step-btn"),
    zRiseStepBtn: document.getElementById("z-rise-step-btn"),
    zDiveOofBtn: document.getElementById("z-dive-oof-btn"),
    zPinPlaneBtn: document.getElementById("z-pin-plane-btn"),
    zScanLayersBtn: document.getElementById("z-scan-layers-btn"),
    missionPresetBtns: Array.from(document.querySelectorAll("[data-mission-preset]")),
    missionTargetSelect: document.getElementById("mission-target-select"),
    missionZstratSelect: document.getElementById("mission-zstrat-select"),
    missionPaceSelect: document.getElementById("mission-pace-select"),
    missionMinsizeSelect: document.getElementById("mission-minsize-select"),
    missionAutorecChk: document.getElementById("mission-autorec-chk"),
    missionZchaseChk: document.getElementById("mission-zchase-chk"),
    missionObserveBtn: document.getElementById("mission-observe-btn"),
    missionTripodBtn: document.getElementById("mission-tripod-btn"),
    missionTrackBtn: document.getElementById("mission-track-btn"),
    missionPatrolBtn: document.getElementById("mission-patrol-btn"),
    aiTargetsTbody: document.getElementById("ai-targets-tbody"),
    stageAxesList: document.getElementById("stage-axes-list"),
    stageHomingList: document.getElementById("stage-homing-list"),
    stageErrorBanner: document.getElementById("stage-error-banner"),
    stageBaudSelect: document.getElementById("stage-baud-select"),
    stageScanAllBauds: document.getElementById("stage-scan-all-bauds"),
    stageScanBtn: document.getElementById("stage-scan-btn"),
    stageScanTbody: document.getElementById("stage-scan-tbody"),
    assignCurrentId: document.getElementById("assign-current-id"),
    assignAxisSelect: document.getElementById("assign-axis-select"),
    assignIdBtn: document.getElementById("assign-id-btn"),

    // Camera elements
    cameraModeSelect: document.getElementById("camera-mode-select"),
    cameraSelect: document.getElementById("camera-select"),
    refreshCamerasBtn: document.getElementById("refresh-cameras-btn"),
    cameraToggleBtn: document.getElementById("camera-toggle-btn"),
    snapshotBtn: document.getElementById("snapshot-btn"),
    zdivePhotoBtn: document.getElementById("zdive-photo-btn"),
    photosCountBadge: document.getElementById("photos-count-badge"),
    photosLibSummary: document.getElementById("photos-lib-summary"),
    photosRefreshBtn: document.getElementById("photos-refresh-btn"),
    photosCaptureBtn: document.getElementById("photos-capture-btn"),
    photoSpanSelect: document.getElementById("photo-span-select"),
    photoNoteInput: document.getElementById("photo-note-input"),
    photosErrorBanner: document.getElementById("photos-error-banner"),
    photosHistoryList: document.getElementById("photos-history-list"),
    photoViewTitle: document.getElementById("photo-view-title"),
    photoViewMeta: document.getElementById("photo-view-meta"),
    photoDownloadLink: document.getElementById("photo-download-link"),
    photoDeleteBtn: document.getElementById("photo-delete-btn"),
    photoVariantPills: Array.from(document.querySelectorAll(".photo-variant-pill")),
    photoLookPills: Array.from(document.querySelectorAll(".photo-look-pill")),
    photoViewerImg: document.getElementById("photo-viewer-img"),
    photoViewerEmpty: document.getElementById("photo-viewer-empty"),
    cameraLamp: document.getElementById("camera-lamp"),
    hudToggle: document.getElementById("hud-toggle"),
    enhanceToggle: document.getElementById("enhance-toggle"),
    lookSelect: document.getElementById("look-select"),
    zoomSelect: document.getElementById("zoom-select"),
    scanLookPills: Array.from(document.querySelectorAll(".scan-look-pill")),
    scanPostFilterStatus: document.getElementById("scan-post-filter-status"),
    reticleToggle: document.getElementById("reticle-toggle"),
    panModeBtn: document.getElementById("pan-mode-btn"),
    reticleOverlay: document.getElementById("reticle-overlay"),
    viewportAxes: document.getElementById("viewport-axes"),
    roiDragBox: document.getElementById("roi-drag-box"),
    roiStatusText: document.getElementById("roi-status-text"),
    roiActions: document.getElementById("roi-actions"),
    roiLabelInput: document.getElementById("roi-label-input"),
    roiSaveLabelBtn: document.getElementById("roi-save-label-btn"),
    roiFocusBtn: document.getElementById("roi-focus-btn"),
    roiClearBtn: document.getElementById("roi-clear-btn"),
    roiQuickTags: Array.from(document.querySelectorAll(".roi-quick-tag")),
    cameraVideo: document.getElementById("camera-video"),
    cameraMjpeg: document.getElementById("camera-mjpeg"),
    cameraPlaceholder: document.getElementById("camera-placeholder"),
    placeholderStartBtn: document.getElementById("placeholder-start-btn"),
    cameraErrorBanner: document.getElementById("camera-error-banner"),
    camResVal: document.getElementById("cam-res-val"),
    camFpsVal: document.getElementById("cam-fps-val"),
  };

  let latestPump = null;
  let latestStage = null;
  let latestVision = null;
  let latestScanStatus = null;
  let eventSource = null;
  let jogStepDeg = 10;
  let jogSpeedXY = "normal"; // "fine" | "normal" | "fast"
  let jogSpeedZ = "normal";  // "fine" | "normal" | "fast"
  const activeHoldJogs = {}; // axis -> { timer, btn, dir }

  // Track created DOM refs per axis so live 10Hz updates never clobber focused inputs
  const axisControlDom = {};
  const axisHomingDom = {};

  // Camera runtime state
  let cameraActive = false;
  let activeMode = null; // "browser" | "server"
  let browserStream = null;
  let serverStatusPoll = null;
  let browserFpsHandle = null;
  let browserFrameTimes = [];
  let cameraOpToken = 0;

  // Workspace view & resizable Optical Feed state
  let currentView = "home";
  let isReadOnlyViewer = false;
  let watchLogOpen = false;
  let sidebarWidthPx = SIDEBAR_DEFAULT_PX;
  let prevSidebarWidthPx = SIDEBAR_DEFAULT_PX;
  let customFeedHeightPx = null;
  let latestCameraAspect = "16 / 9";

  // Restore saved preferences
  const savedSeconds = localStorage.getItem(STORAGE_KEY_SECONDS);
  if (savedSeconds && !Number.isNaN(Number(savedSeconds))) {
    el.secondsInput.value = savedSeconds;
  }
  const savedCamMode = localStorage.getItem(STORAGE_KEY_CAM_MODE);
  if (savedCamMode === "browser" || savedCamMode === "server") {
    el.cameraModeSelect.value = savedCamMode;
  }
  const savedStep = parseFloat(localStorage.getItem(STORAGE_KEY_JOG_STEP));
  if (!Number.isNaN(savedStep) && savedStep > 0) {
    jogStepDeg = savedStep;
  }
  const savedSpeedXY = localStorage.getItem(STORAGE_KEY_JOG_SPEED_XY);
  if (savedSpeedXY === "fine" || savedSpeedXY === "normal" || savedSpeedXY === "fast") {
    jogSpeedXY = savedSpeedXY;
  }
  const savedSpeedZ = localStorage.getItem(STORAGE_KEY_JOG_SPEED_Z);
  if (savedSpeedZ === "fine" || savedSpeedZ === "normal" || savedSpeedZ === "fast") {
    jogSpeedZ = savedSpeedZ;
  }

  // =========================================================================
  // Shared API & Logging Helpers
  // =========================================================================
  async function apiPost(url, payload = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  function showError(msg) {
    if (!msg) {
      el.errorBanner.classList.add("hidden");
      el.errorBanner.textContent = "";
      return;
    }
    el.errorBanner.textContent = msg;
    el.errorBanner.classList.remove("hidden");
  }

  function showStageError(msg) {
    if (!msg) {
      el.stageErrorBanner.classList.add("hidden");
      el.stageErrorBanner.textContent = "";
      return;
    }
    el.stageErrorBanner.textContent = msg;
    el.stageErrorBanner.classList.remove("hidden");
  }

  function showVisionError(msg) {
    if (!msg) {
      el.visionErrorBanner.classList.add("hidden");
      el.visionErrorBanner.textContent = "";
      return;
    }
    el.visionErrorBanner.textContent = msg;
    el.visionErrorBanner.classList.remove("hidden");
  }

  function renderUnifiedEvents() {
    const combined = [];
    for (const item of latestPump?.events || []) {
      combined.push({ ...item, src: "PUMP" });
    }
    for (const item of latestStage?.events || []) {
      combined.push({ ...item, src: "STAGE" });
    }
    for (const item of latestVision?.events || []) {
      combined.push({ ...item, src: "VISION" });
    }
    // Sort newest first by HH:MM:SS with midnight-wrap awareness (within 12h of local now)
    const nowSec = (() => {
      const d = new Date();
      return d.getHours() * 3600 + d.getMinutes() * 60 + d.getSeconds();
    })();
    const parseHmsRel = (ts) => {
      const m = String(ts || "").match(/^(\d{1,2}):(\d{2})(?::(\d{2}))?/);
      if (!m) return -1e9;
      let sec = Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3] || 0);
      if (sec - nowSec > 43200) sec -= 86400; // e.g. 23:59 event when clock is 00:05
      if (nowSec - sec > 43200) sec += 86400;
      return sec;
    };
    combined.sort((a, b) => parseHmsRel(b.timestamp) - parseHmsRel(a.timestamp));
    const recent = combined.slice(0, 50);

    if (recent.length === 0) {
      el.eventLog.innerHTML = `<li class="log-empty">&gt;&gt;</li>`;
      return;
    }
    el.eventLog.innerHTML = "";
    for (const item of recent) {
      const li = document.createElement("li");

      const prompt = document.createElement("span");
      prompt.className = "log-prompt";
      prompt.textContent = ">>";

      const ts = document.createElement("span");
      ts.className = "log-ts";
      ts.textContent = item.timestamp;

      const src = document.createElement("span");
      src.className = "log-src";
      src.textContent = `[${item.src}]`;

      const msg = document.createElement("span");
      msg.className = `log-msg-${item.level || "info"}`;
      msg.textContent = item.message;

      li.appendChild(prompt);
      li.appendChild(ts);
      li.appendChild(src);
      li.appendChild(msg);
      el.eventLog.appendChild(li);
    }
  }

  function updateFooter() {
    const pumpOk = Boolean(latestPump?.connected);
    const stageOk = Boolean(latestStage?.connected);
    const pumpStr = pumpOk ? `SH-UR01A ${latestPump.port}` : "SH-UR01A Offline";
    const stageStr = stageOk
      ? `U2D2 ${latestStage.port} (${latestStage.online_count}/${latestStage.total_axes})`
      : "U2D2 Offline";
    el.footerHardware.textContent = `${pumpStr} · ${stageStr}`;

    if (latestPump?.running) {
      el.footerStatus.textContent = `Pumping (${latestPump.remaining_s.toFixed(1)} s)`;
    } else if (latestStage?.any_moving) {
      el.footerStatus.textContent = "Stage Moving…";
    } else if (pumpOk || stageOk) {
      el.footerStatus.textContent = "Ready";
    } else {
      el.footerStatus.textContent = "Offline";
    }

    const portParts = [];
    if (pumpOk) portParts.push(`Relay ${latestPump.port}`);
    if (stageOk) portParts.push(`U2D2 ${latestStage.port}`);
    el.portMeta.textContent = portParts.length ? portParts.join(" · ") : "Offline";
  }

  // =========================================================================
  // Serial Port Listing (Shared by Relay & U2D2)
  // =========================================================================
  async function loadPorts() {
    try {
      const res = await fetch("/api/ports");
      const data = await res.json();
      const ports = data.ports || [];

      const prevRelay = el.portSelect.value;
      el.portSelect.innerHTML = `<option value="">Auto</option>`;
      for (const p of ports) {
        const opt = document.createElement("option");
        opt.value = p.device;
        const badge = p.is_cp210x ? " (SH-UR01A)" : p.is_ftdi ? " (U2D2)" : "";
        opt.textContent = `${p.device}${badge}`;
        opt.title = `${p.device} — ${p.description}`;
        el.portSelect.appendChild(opt);
      }
      if (prevRelay && Array.from(el.portSelect.options).some((o) => o.value === prevRelay)) {
        el.portSelect.value = prevRelay;
      } else if (latestPump?.port) {
        el.portSelect.value = latestPump.port;
      }

      const prevStage = el.stagePortSelect.value;
      el.stagePortSelect.innerHTML = `<option value="">Auto (U2D2)</option>`;
      for (const p of ports) {
        const opt = document.createElement("option");
        opt.value = p.device;
        const badge = p.is_ftdi ? " (U2D2)" : p.is_cp210x ? " (Relay)" : "";
        opt.textContent = `${p.device}${badge}`;
        opt.title = `${p.device} — ${p.description}`;
        el.stagePortSelect.appendChild(opt);
      }
      if (prevStage && Array.from(el.stagePortSelect.options).some((o) => o.value === prevStage)) {
        el.stagePortSelect.value = prevStage;
      } else if (latestStage?.port) {
        el.stagePortSelect.value = latestStage.port;
      }
    } catch (err) {
      console.error("Failed to list ports:", err);
    }
  }

  // =========================================================================
  // Fluidics / Relay Controls
  // =========================================================================
  function getMaxPumpSeconds() {
    const srvMax = Number(latestPump?.max_duration_s);
    return Number.isFinite(srvMax) && srvMax > 0 ? srvMax : 10;
  }

  function getConfiguredSeconds() {
    const val = parseFloat(el.secondsInput.value);
    if (Number.isNaN(val)) return 5;
    return Math.min(getMaxPumpSeconds(), Math.max(0.1, Math.round(val * 10) / 10));
  }

  function setConfiguredSeconds(val) {
    const clamped = Math.min(getMaxPumpSeconds(), Math.max(0.1, Math.round(val * 10) / 10));
    el.secondsInput.value = Number.isInteger(clamped) ? String(clamped) : clamped.toFixed(1);
    localStorage.setItem(STORAGE_KEY_SECONDS, el.secondsInput.value);
    syncDurationControls();
  }

  function syncDurationControls() {
    const secs = getConfiguredSeconds();
    el.presetChips.forEach((chip) => {
      const chipSecs = parseFloat(chip.dataset.seconds);
      chip.classList.toggle("active", Math.abs(chipSecs - secs) < 0.01);
    });

    if (!latestPump || !latestPump.running) {
      el.clearBtnText.textContent = "Clear Slide";
      el.countdownReadout.textContent = `0.0 / ${secs.toFixed(1)} s`;
    }
  }

  function renderPumpState(state) {
    latestPump = state;
    const secs = getConfiguredSeconds();

    if (state.connected) {
      el.connPill.className = "status-pill status-connected";
      el.connLabel.textContent = state.port;
      el.connectBtn.textContent = "Reconnect";
    } else {
      el.connPill.className = "status-pill status-disconnected";
      el.connLabel.textContent = "Offline";
      el.connectBtn.textContent = "Connect";
    }

    const active = Boolean(state.relay_on || state.running);
    el.pumpCard.classList.toggle("is-pumping", active);
    el.relayLamp.className = active ? "ui-lamp lamp-active" : "ui-lamp lamp-idle";
    el.relayBadge.className = active ? "relay-state relay-on" : "relay-state relay-off";
    el.relayBadge.textContent = active ? "ON" : "OFF";

    const lockInputs = Boolean(state.running);
    el.secondsInput.disabled = lockInputs;
    el.decBtn.disabled = lockInputs;
    el.incBtn.disabled = lockInputs;
    el.presetChips.forEach((chip) => {
      chip.disabled = lockInputs;
    });

    if (state.running) {
      const pct = Math.min(100, Math.max(0, state.progress * 100));
      el.progressStatus.textContent = "Running";
      el.countdownReadout.textContent = `${state.remaining_s.toFixed(1)} s left`;
      el.progressFill.style.width = `${pct}%`;

      el.clearBtn.disabled = true;
      el.clearBtn.classList.add("running");
      el.clearBtnText.textContent = `${state.remaining_s.toFixed(1)} s`;
      el.stopBtn.classList.add("urgent");
    } else {
      const hrUsed = Number(state.clears_last_hour);
      const hrMax = Number(state.max_clears_per_hour);
      const hasHrCap = Number.isFinite(hrUsed) && Number.isFinite(hrMax) && hrMax > 0;
      const rateLimited = hasHrCap && hrUsed >= hrMax;
      if (state.connected) {
        el.progressStatus.textContent = hasHrCap
          ? (rateLimited ? `Seal guard (${hrUsed}/${hrMax}/hr)` : `Idle · ${hrUsed}/${hrMax}/hr`)
          : "Idle";
      } else {
        el.progressStatus.textContent = "Offline";
      }
      el.countdownReadout.textContent = `0.0 / ${secs.toFixed(1)} s`;
      el.progressFill.style.width = "0%";

      el.clearBtn.disabled = !state.connected || rateLimited;
      el.clearBtn.classList.remove("running");
      el.clearBtnText.textContent = rateLimited ? "Hourly Cap" : "Clear Slide";
      el.stopBtn.classList.remove("urgent");
    }

    showError(state.last_error);
    renderUnifiedEvents();
    updateFooter();
  }

  // =========================================================================
  // Dynamixel XL430 Stage Controls, Homing & ID Setup
  // =========================================================================
  function syncStepChips() {
    el.stepChips.forEach((chip) => {
      const val = parseFloat(chip.dataset.step);
      chip.classList.toggle("active", Math.abs(val - jogStepDeg) < 0.01);
    });
    el.speedChips.forEach((chip) => {
      const grp = chip.dataset.speedGroup;
      const activeSpeed = grp === "z" ? jogSpeedZ : jogSpeedXY;
      chip.classList.toggle("active", chip.dataset.speed === activeSpeed);
    });
  }

  function effectiveHoldSpeed(axisName, evt) {
    if (evt && evt.shiftKey) return "fast";
    if (evt && (evt.altKey || evt.ctrlKey)) return "fine";
    return axisName === "Z" ? jogSpeedZ : jogSpeedXY;
  }

  function startHoldJog(axisName, direction, speed, btnEl = null) {
    stopHoldJog(axisName, false);
    showStageError(null);
    if (btnEl) btnEl.classList.add("is-jogging");

    const entry = { timer: null, btn: btnEl, dir: direction, inFlight: false, stopped: false };
    activeHoldJogs[axisName] = entry;

    const sendHeartbeat = () => {
      if (entry.stopped || entry.inFlight) return;
      entry.inFlight = true;
      apiPost("/api/stage/jog-hold", {
        axis: axisName,
        direction,
        speed,
        ttl_s: 0.85,
      })
        .catch((err) => {
          if (!entry.stopped) {
            showStageError(err.message);
            stopHoldJog(axisName, false);
          }
        })
        .finally(() => {
          entry.inFlight = false;
          // If the user released while this heartbeat was in-flight, guarantee a final stop wins!
          if (entry.stopped && latestStage?.connected) {
            apiPost("/api/stage/jog-stop", { axis: axisName })
              .then(renderStageState)
              .catch(() => {});
          }
        });
    };

    sendHeartbeat();
    entry.timer = setInterval(sendHeartbeat, 140);
  }

  function stopHoldJog(axisName, sendStop = true) {
    const entry = activeHoldJogs[axisName];
    if (entry) {
      entry.stopped = true;
      clearInterval(entry.timer);
      if (entry.btn) entry.btn.classList.remove("is-jogging");
      delete activeHoldJogs[axisName];
    }
    if (sendStop && latestStage?.connected) {
      apiPost("/api/stage/jog-stop", { axis: axisName })
        .then(renderStageState)
        .catch(() => {});
    }
  }

  function stopAllHoldJogs() {
    const axes = Object.keys(activeHoldJogs);
    for (const ax of axes) {
      stopHoldJog(ax, false);
    }
    if (axes.length > 0 && latestStage?.connected) {
      apiPost("/api/stage/jog-stop", {})
        .then(renderStageState)
        .catch(() => {});
    }
  }

  function bindJogButton(btn, axisName, direction) {
    let holdDelayTimer = null;
    let holding = false;
    let activePointerId = null;

    const release = async (wasCancelled = false) => {
      if (holdDelayTimer !== null) {
        clearTimeout(holdDelayTimer);
        holdDelayTimer = null;
      }
      if (activePointerId !== null) {
        try {
          btn.releasePointerCapture(activePointerId);
        } catch (_) {}
        activePointerId = null;
      }
      if (holding) {
        holding = false;
        stopHoldJog(axisName, true);
      } else if (!wasCancelled && !btn.disabled) {
        // Short tap -> exact discrete step jog
        showStageError(null);
        try {
          renderStageState(
            await apiPost("/api/stage/jog", { axis: axisName, delta_deg: direction * jogStepDeg })
          );
        } catch (err) {
          showStageError(err.message);
        }
      }
    };

    btn.addEventListener("pointerdown", (evt) => {
      if (evt.button !== 0 || btn.disabled) return;
      evt.preventDefault();
      activePointerId = evt.pointerId;
      try {
        btn.setPointerCapture(evt.pointerId);
      } catch (_) {}
      holding = false;
      const spd = effectiveHoldSpeed(axisName, evt);
      holdDelayTimer = setTimeout(() => {
        holdDelayTimer = null;
        holding = true;
        startHoldJog(axisName, direction, spd, btn);
      }, 170);
    });

    btn.addEventListener("pointerup", () => release(false));
    btn.addEventListener("pointercancel", () => release(true));
    btn.addEventListener("lostpointercapture", () => {
      if (holding || holdDelayTimer !== null) release(true);
    });
  }

  function formatDeg(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    const num = Number(val);
    const sign = num >= 0 ? "+" : "";
    return `${sign}${num.toFixed(2)}°`;
  }

  function badgeMeta(ax) {
    if (!ax.online) return { text: "Offline", cls: "" };
    if (ax.hw_error) return { text: ax.hw_errors[0] || "HW Fault", cls: "badge-error" };
    if (ax.crash_guard_tripped) return { text: "Stop Hit", cls: "badge-warn" };
    if (ax.recovery_status === "homed") return { text: "Homed", cls: "badge-homed" };
    if (ax.recovery_status === "restored") return { text: "Restored", cls: "badge-restored" };
    if (ax.recovery_status === "drift_warning") return { text: "Verify 0", cls: "badge-warn" };
    return { text: "Unhomed", cls: "" };
  }

  function lampClass(ax) {
    if (!ax.online) return "ui-lamp lamp-idle";
    if (ax.hw_error) return "ui-lamp lamp-error";
    if (ax.recovery_status === "homed") return "ui-lamp lamp-active";
    if (ax.recovery_status === "restored" || ax.recovery_status === "drift_warning") {
      return "ui-lamp lamp-warn";
    }
    return "ui-lamp lamp-info";
  }

  function ensureAxisDom(axisName) {
    if (axisControlDom[axisName]) return;

    // --- Control Card ---
    const card = document.createElement("div");
    card.className = "axis-card";
    card.innerHTML = `
      <div class="axis-card-top">
        <div class="axis-ident">
          <span class="ui-lamp lamp-idle" data-role="lamp"></span>
          <span class="axis-name" data-role="name">${axisName}</span>
          <span class="axis-id-tag" data-role="idtag">ID ?</span>
          <span class="axis-badge" data-role="badge">Offline</span>
        </div>
        <span class="axis-pos-readout muted" data-role="pos">&mdash;</span>
      </div>
      <div class="axis-card-controls">
        <button type="button" class="ml-btn axis-jog-btn" data-role="jog-neg" title="Jog negative">&minus;</button>
        <button type="button" class="ml-btn axis-jog-btn" data-role="jog-pos" title="Jog positive">+</button>
        <input type="number" step="0.5" class="ml-input axis-target-input" data-role="target" placeholder="deg" aria-label="${axisName} target degrees" />
        <button type="button" class="ml-btn axis-ctrl-btn primary-btn-sm" data-role="go" title="Move to absolute target">Go</button>
        <button type="button" class="ml-btn axis-ctrl-btn" data-role="home" title="Move to 0.0 deg">0&deg;</button>
        <button type="button" class="ml-btn axis-ctrl-btn axis-torque-btn" data-role="torque" title="Toggle torque">OFF</button>
      </div>
      <div class="axis-range-track hidden" data-role="range-track" title="Position within soft travel limits">
        <div class="axis-range-fill" data-role="range-fill"></div>
        <div class="axis-range-band hidden" data-role="range-band" title="Learned valid focus band"></div>
        <div class="axis-range-zero hidden" data-role="range-zero"></div>
        <div class="axis-range-marker" data-role="range-marker"></div>
      </div>
      <div class="axis-subline">
        <span data-role="limits">Limits: &mdash;</span>
        <span data-role="tele">&mdash;</span>
      </div>
    `;
    el.stageAxesList.appendChild(card);

    const q = (role) => card.querySelector(`[data-role="${role}"]`);
    const targetInput = q("target");
    const doMove = async () => {
      const val = parseFloat(targetInput.value);
      if (Number.isNaN(val)) return;
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/move", { axis: axisName, target_deg: val }));
      } catch (err) {
        showStageError(err.message);
      }
    };

    bindJogButton(q("jog-neg"), axisName, -1);
    bindJogButton(q("jog-pos"), axisName, 1);
    q("go").addEventListener("click", doMove);
    targetInput.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter") {
        evt.preventDefault();
        doMove();
      }
    });
    q("home").addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/home", { axis: axisName }));
      } catch (err) {
        showStageError(err.message);
      }
    });
    q("torque").addEventListener("click", async () => {
      const ax = latestStage?.axes?.find((a) => a.name === axisName);
      const nextEnable = !(ax && ax.torque_enabled);
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/torque", { axis: axisName, enable: nextEnable }));
      } catch (err) {
        showStageError(err.message);
      }
    });

    // Interactive click-or-drag scrubber on the travel-limit bar
    const rangeTrackEl = q("range-track");
    const rangeFillEl = q("range-fill");
    const rangeMarkerEl = q("range-marker");
    let draggingRange = false;
    let lastScrubSentMs = 0;
    let pendingScrubDeg = null;

    function rangeDegFromEvent(evt) {
      const ax = latestStage?.axes?.find((a) => a.name === axisName);
      const effMin = axisName === "Z" ? ax?.min_deg : (ax?.effective_min_deg ?? ax?.min_deg);
      const effMax = axisName === "Z" ? (ax?.effective_max_deg ?? ax?.max_deg) : (ax?.effective_max_deg ?? ax?.max_deg);
      if (!ax || !ax.online || effMin == null || effMax == null || effMax <= effMin) return null;
      const rect = rangeTrackEl.getBoundingClientRect();
      if (rect.width <= 0) return null;
      const frac = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
      return {
        deg: effMin + frac * (effMax - effMin),
        pct: frac * 100,
      };
    }

    function sendScrubMove(deg, force = false) {
      const now = Date.now();
      if (!force && now - lastScrubSentMs < 110) {
        pendingScrubDeg = deg;
        return;
      }
      lastScrubSentMs = now;
      pendingScrubDeg = null;
      apiPost("/api/stage/move", { axis: axisName, target_deg: Number(deg.toFixed(2)) })
        .then(renderStageState)
        .catch((err) => showStageError(err.message));
    }

    rangeTrackEl.addEventListener("pointerdown", (evt) => {
      if (evt.button !== 0) return;
      const hit = rangeDegFromEvent(evt);
      if (!hit) return;
      evt.preventDefault();
      draggingRange = true;
      rangeTrackEl.classList.add("is-dragging");
      try { rangeTrackEl.setPointerCapture(evt.pointerId); } catch (_) {}
      rangeFillEl.style.width = `${hit.pct.toFixed(1)}%`;
      rangeMarkerEl.style.left = `${hit.pct.toFixed(1)}%`;
      sendScrubMove(hit.deg, true);
    });

    rangeTrackEl.addEventListener("pointermove", (evt) => {
      if (!draggingRange) return;
      const hit = rangeDegFromEvent(evt);
      if (!hit) return;
      rangeFillEl.style.width = `${hit.pct.toFixed(1)}%`;
      rangeMarkerEl.style.left = `${hit.pct.toFixed(1)}%`;
      sendScrubMove(hit.deg, false);
    });

    function endRangeDrag(evt) {
      if (!draggingRange) return;
      draggingRange = false;
      rangeTrackEl.classList.remove("is-dragging");
      const hit = rangeDegFromEvent(evt);
      const finalDeg = hit ? hit.deg : pendingScrubDeg;
      if (finalDeg !== null && finalDeg !== undefined) {
        sendScrubMove(finalDeg, true);
      }
    }

    rangeTrackEl.addEventListener("pointerup", endRangeDrag);
    rangeTrackEl.addEventListener("pointercancel", endRangeDrag);

    axisControlDom[axisName] = {
      card,
      lamp: q("lamp"),
      name: q("name"),
      idtag: q("idtag"),
      badge: q("badge"),
      pos: q("pos"),
      jogNeg: q("jog-neg"),
      jogPos: q("jog-pos"),
      target: targetInput,
      go: q("go"),
      home: q("home"),
      torque: q("torque"),
      rangeTrack: q("range-track"),
      rangeFill: q("range-fill"),
      rangeBand: q("range-band"),
      rangeZero: q("range-zero"),
      rangeMarker: q("range-marker"),
      limits: q("limits"),
      tele: q("tele"),
    };

    // --- Limits & Homing Card (streamlined: per-bound Set/Clear Min & Max + Set Zero) ---
    const hCard = document.createElement("div");
    hCard.className = "axis-card";
    hCard.innerHTML = `
      <div class="axis-card-top">
        <div class="axis-ident">
          <span class="ui-lamp lamp-idle" data-role="hlamp"></span>
          <span class="axis-name" data-role="hname">${axisName}</span>
          <span class="axis-badge" data-role="hbadge">Offline</span>
        </div>
        <span class="axis-pos-readout muted" data-role="hpos">&mdash;</span>
      </div>
      <div class="axis-subline limits-readout-row" data-role="hlim">
        <span>Min: &mdash;</span>
        <span>Max: &mdash;</span>
      </div>
      <div class="homing-actions limits-actions-row">
        <div class="limit-pair">
          <button type="button" class="ml-btn btn-xs" data-role="hmin" title="Set current position as ${axisName} MIN limit">Set Min</button>
          <button type="button" class="ml-btn btn-xs limit-clear-btn" data-role="hclear-min" title="Remove only ${axisName} MIN limit">&times;</button>
        </div>
        <div class="limit-pair">
          <button type="button" class="ml-btn btn-xs" data-role="hmax" title="Set current position as ${axisName} MAX limit">Set Max</button>
          <button type="button" class="ml-btn btn-xs limit-clear-btn" data-role="hclear-max" title="Remove only ${axisName} MAX limit">&times;</button>
        </div>
        <button type="button" class="ml-btn btn-xs btn-run-sm" data-role="hzero" title="Set current position as 0.0°">Zero</button>
        <button type="button" class="ml-btn btn-xs tool-btn-danger hidden" data-role="hreboot">Reboot</button>
      </div>
      <details class="limits-servo-fold">
        <summary class="limits-servo-summary">Servo Config</summary>
        <div class="homing-config-row">
          <label class="cfg-field">ID <input type="number" min="0" max="252" class="ml-input num-xs" data-role="cfg-id" /></label>
          <label class="cfg-field">Gear <input type="number" step="0.1" min="0.1" max="50" class="ml-input num-sm" data-role="cfg-gear" /></label>
          <label class="cfg-field">Vel <input type="number" min="1" max="500" class="ml-input num-sm" data-role="cfg-vel" /></label>
          <label class="inline-check"><input type="checkbox" data-role="cfg-inv" /><span>Inv</span></label>
          <button type="button" class="ml-btn btn-xs" data-role="cfg-save">Save</button>
        </div>
      </details>
    `;
    el.stageHomingList.appendChild(hCard);

    const hq = (role) => hCard.querySelector(`[data-role="${role}"]`);
    hq("hzero").addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/zero", { axis: axisName }));
      } catch (err) {
        showStageError(err.message);
      }
    });
    hq("hmin").addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/limit", { axis: axisName, bound: "min" }));
      } catch (err) {
        showStageError(err.message);
      }
    });
    hq("hclear-min").addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/limit", { axis: axisName, bound: "clear_min" }));
      } catch (err) {
        showStageError(err.message);
      }
    });
    hq("hmax").addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/limit", { axis: axisName, bound: "max" }));
      } catch (err) {
        showStageError(err.message);
      }
    });
    hq("hclear-max").addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/limit", { axis: axisName, bound: "clear_max" }));
      } catch (err) {
        showStageError(err.message);
      }
    });
    hq("hreboot").addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/reboot", { axis: axisName }));
      } catch (err) {
        showStageError(err.message);
      }
    });
    hq("cfg-save").addEventListener("click", async () => {
      showStageError(null);
      try {
        const payload = {
          axis: axisName,
          servo_id: parseInt(hq("cfg-id").value, 10),
          gear_ratio: parseFloat(hq("cfg-gear").value),
          profile_velocity: parseInt(hq("cfg-vel").value, 10),
          invert: hq("cfg-inv").checked,
        };
        renderStageState(await apiPost("/api/stage/config", payload));
      } catch (err) {
        showStageError(err.message);
      }
    });

    axisHomingDom[axisName] = {
      card: hCard,
      lamp: hq("hlamp"),
      name: hq("hname"),
      badge: hq("hbadge"),
      pos: hq("hpos"),
      limReadout: hq("hlim"),
      zero: hq("hzero"),
      min: hq("hmin"),
      clearMin: hq("hclear-min"),
      max: hq("hmax"),
      clearMax: hq("hclear-max"),
      reboot: hq("hreboot"),
      cfgId: hq("cfg-id"),
      cfgGear: hq("cfg-gear"),
      cfgVel: hq("cfg-vel"),
      cfgInv: hq("cfg-inv"),
      cfgSave: hq("cfg-save"),
    };
  }

  function renderScanTable(found) {
    if (!found || found.length === 0) {
      el.stageScanTbody.innerHTML = `<tr><td colspan="5" class="muted-cell">No servos found on bus</td></tr>`;
      return;
    }
    el.stageScanTbody.innerHTML = "";
    for (const dev of found) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono">${dev.id}</td>
        <td>${dev.model_name}</td>
        <td class="mono">${dev.present_position}</td>
        <td class="mono">${dev.voltage_v ? dev.voltage_v.toFixed(1) + "V" : "—"}</td>
        <td><button type="button" class="ml-btn btn-xs" data-blink-id="${dev.id}">Blink</button></td>
      `;
      tr.querySelector("[data-blink-id]").addEventListener("click", async () => {
        showStageError(null);
        try {
          await apiPost("/api/stage/blink", { servo_id: dev.id, flashes: 3 });
        } catch (err) {
          showStageError(err.message);
        }
      });
      el.stageScanTbody.appendChild(tr);
    }
    // Convenience: if exactly 1 servo found, prefill "Found ID" for one-at-a-time assignment
    if (found.length === 1 && document.activeElement !== el.assignCurrentId) {
      el.assignCurrentId.value = String(found[0].id);
    }
  }

  function renderStageState(state) {
    latestStage = state;

    const connected = Boolean(state.connected);
    const allOnline = connected && state.online_count === state.total_axes;
    const someOnline = connected && state.online_count > 0;

    if (allOnline) {
      el.stageConnPill.className = "status-pill status-connected";
      el.stageConnLabel.textContent = `${state.port} · ${state.online_count}/${state.total_axes}`;
      el.stageLamp.className = "ui-lamp lamp-active";
      el.stageConnectBtn.textContent = "Reconnect";
    } else if (connected) {
      el.stageConnPill.className = "status-pill status-warn";
      el.stageConnLabel.textContent = `${state.port} · ${state.online_count}/${state.total_axes}`;
      el.stageLamp.className = "ui-lamp lamp-warn";
      el.stageConnectBtn.textContent = "Reconnect";
    } else {
      el.stageConnPill.className = "status-pill status-disconnected";
      el.stageConnLabel.textContent = "Offline";
      el.stageLamp.className = "ui-lamp lamp-idle";
      el.stageConnectBtn.textContent = "Connect";
    }

    const metaParts = [];
    if (state.bus_voltage_v) metaParts.push(`${state.bus_voltage_v.toFixed(1)}V`);
    if (state.max_temp_c) metaParts.push(`${state.max_temp_c}°C`);
    el.stageBusMeta.textContent = metaParts.length ? metaParts.join(" · ") : `XL430 · ${state.baudrate}`;

    el.stageTorqueOnBtn.disabled = !someOnline;
    el.stageTorqueOffBtn.disabled = !someOnline;
    el.stageHomeAllBtn.disabled = !someOnline;
    el.stageStopBtn.disabled = !connected;
    el.stageEstopBtn.disabled = !connected;
    if (el.watchEstopBtn) el.watchEstopBtn.disabled = !connected;
    const fBusy = Boolean(latestVision?.focus?.busy);
    el.quickFocusBtn.disabled = !someOnline || fBusy;
    if (el.fineFocusBtn) el.fineFocusBtn.disabled = !someOnline || fBusy;
    if (el.bioPlaneBtn) el.bioPlaneBtn.disabled = !someOnline || fBusy;
    el.nextFocusBtn.disabled = !someOnline || fBusy;
    el.holdFocusBtn.disabled = !someOnline;
    el.stageScanBtn.disabled = !connected;
    el.assignIdBtn.disabled = !connected;
    el.objRetractBtn.disabled = !someOnline;

    if (state.crash_guard) {
      const cg = state.crash_guard;
      el.crashGuardToggle.checked = Boolean(cg.enabled);
      const seekTag = cg.seeking_axis ? ` · Seeking ${cg.seeking_axis}…` : "";
      el.crashGuardMeta.textContent = `${cg.enabled ? "ON" : "OFF"} · XY≥${Math.round(cg.load_threshold_pct)}% · Z≥${Math.round(cg.z_load_threshold_pct || 22)}%${seekTag}`;
    }

    // Update 4-objective selector, safety strip, Homing profile & Tracker calibration readout
    if (state.calibration) {
      const cal = state.calibration;
      const objKey = cal.active_objective || "10x";
      const objCfg = cal.objectives?.[objKey] || {};
      const label = objCfg.label || objKey;
      const fmtOpt = (v) => (v !== null && v !== undefined ? `${Number(v).toFixed(1)}°` : "—");

      el.objChips.forEach((chip) => {
        chip.classList.toggle("active", chip.dataset.obj === objKey);
      });
      if (document.activeElement !== el.visionObjSelect) {
        el.visionObjSelect.value = objKey;
      }
      if (document.activeElement !== el.homingZsignSelect && cal.z_up_sign) {
        el.homingZsignSelect.value = String(cal.z_up_sign);
      }

      const hasFocus = objCfg.parfocal_z_deg !== null && objCfg.parfocal_z_deg !== undefined;
      el.objApproachBtn.disabled = !(someOnline && hasFocus);
      const clrZStr = cal.z_swap_retract_deg != null
        ? `${Number(cal.z_swap_retract_deg).toFixed(0)}°`
        : `−${Math.round(cal.swap_drop_delta_deg || 4500)}°`;
      const clrXStr = cal.x_swap_min_deg != null ? ` · X≥${Number(cal.x_swap_min_deg).toFixed(1)}°` : "";
      el.objSpecStrip.textContent =
        `${label} · WD=${objCfg.working_distance_mm ?? "?"}mm · Focus: ${fmtOpt(objCfg.parfocal_z_deg)} · Swap: Z ${clrZStr}${clrXStr}`;
      if (el.objRetractBtn) {
        el.objRetractBtn.title = `Go to safe turret-swap position (Z → ${clrZStr}${clrXStr})`;
      }
      if (el.watchObjVal) el.watchObjVal.textContent = label;

      el.homingObjTitle.textContent = `Objective ${label} Safety Envelope`;
      el.homingObjSummary.innerHTML =
        `<span>Focus: ${fmtOpt(objCfg.parfocal_z_deg)} · Floor: ${fmtOpt(objCfg.z_floor_deg)} · Ceil: ${fmtOpt(objCfg.z_ceiling_deg)}</span>`;

      const xyb = objCfg.xy_bounds_deg || {};
      const hasXy = xyb.x_min != null || xyb.x_max != null || xyb.y_min != null || xyb.y_max != null;
      el.homingXySummary.firstElementChild.textContent = hasXy
        ? `${label} XY: X[${fmtOpt(xyb.x_min)}..${fmtOpt(xyb.x_max)}] Y[${fmtOpt(xyb.y_min)}..${fmtOpt(xyb.y_max)}]`
        : `${label} XY: uses global stage limits`;
      el.homingSwapzReadout.textContent =
        `Swap Z: ${cal.z_swap_retract_deg != null ? fmtOpt(cal.z_swap_retract_deg) : `auto (−${Math.round(cal.swap_drop_delta_deg || 4500)}°)`}${clrXStr}`;

      if (el.clearanceZInput && document.activeElement !== el.clearanceZInput) {
        el.clearanceZInput.value = cal.z_swap_retract_deg != null ? String(cal.z_swap_retract_deg) : "";
      }
      if (el.clearanceXInput && document.activeElement !== el.clearanceXInput) {
        el.clearanceXInput.value = cal.x_swap_min_deg != null ? String(cal.x_swap_min_deg) : "";
      }
      if (el.clearanceXHereBtn) {
        el.clearanceXHereBtn.disabled = !someOnline;
      }
      if (el.clearanceDeltaInput && document.activeElement !== el.clearanceDeltaInput) {
        el.clearanceDeltaInput.value = String(Math.round(cal.swap_drop_delta_deg || 4500));
      }

      el.homingMemFocusBtn.disabled = !someOnline;
      el.homingMemFocusXyBtn.disabled = !someOnline;
      el.homingZfloorBtn.disabled = !someOnline;
      el.homingZceilBtn.disabled = !someOnline;
      el.homingSwapzBtn.disabled = !someOnline;
      const xyLabelMap = {
        x_min: `${label} X Min`,
        x_max: `${label} X Max`,
        y_min: `${label} Y Min`,
        y_max: `${label} Y Max`,
        clear: `Clear ${label} XY`,
      };
      el.homingXyBoundBtns.forEach((b) => {
        if (xyLabelMap[b.dataset.xyBound]) b.textContent = xyLabelMap[b.dataset.xyBound];
        b.disabled = b.dataset.xyBound === "clear" ? !hasXy : !someOnline;
      });

      const zOk = objCfg.z_floor_deg != null && objCfg.z_ceiling_deg != null;
      el.calStatusText.textContent = `${objCfg.calibrated ? "XY:OK" : "XY:—"} · ${zOk ? "Z:OK" : "Z:—"}`;
      el.calZfloorBtn.disabled = !someOnline;
      el.calZceilBtn.disabled = !someOnline;
      el.calXyBtn.disabled = !someOnline;
    }

    if (state.baudrate && document.activeElement !== el.stageBaudSelect) {
      const opt = Array.from(el.stageBaudSelect.options).find((o) => Number(o.value) === state.baudrate);
      if (opt) el.stageBaudSelect.value = opt.value;
    }

    for (const ax of state.axes || []) {
      ensureAxisDom(ax.name);
      const dom = axisControlDom[ax.name];
      const hdom = axisHomingDom[ax.name];
      const badge = badgeMeta(ax);
      const lamp = lampClass(ax);

      // Update Control Card
      dom.card.classList.toggle("is-moving", Boolean(ax.moving));
      dom.card.classList.toggle("has-error", Boolean(ax.hw_error));
      dom.lamp.className = lamp;
      dom.name.textContent = ax.name;
      dom.idtag.textContent = `ID ${ax.servo_id}`;
      dom.badge.className = `axis-badge ${badge.cls}`;
      dom.badge.textContent = badge.text;

      dom.pos.textContent = formatDeg(ax.position_deg);
      dom.pos.classList.toggle("muted", !ax.online);

      const canMove = Boolean(ax.online && !ax.hw_error);
      dom.jogNeg.disabled = !canMove;
      dom.jogPos.disabled = !canMove;
      dom.target.disabled = !canMove;
      dom.go.disabled = !canMove;
      dom.home.disabled = !canMove;
      dom.torque.disabled = !ax.online;
      dom.torque.textContent = ax.torque_enabled ? "ON" : "OFF";
      dom.torque.classList.toggle("torque-on", Boolean(ax.torque_enabled));

      const effMin = ax.name === "Z"
        ? ax.min_deg
        : (ax.effective_min_deg !== undefined && ax.effective_min_deg !== null ? ax.effective_min_deg : ax.min_deg);
      const effMax = ax.effective_max_deg !== undefined && ax.effective_max_deg !== null ? ax.effective_max_deg : ax.max_deg;
      const minStr = effMin !== null && effMin !== undefined ? `${effMin.toFixed(1)}°` : "−∞";
      const maxStr = effMax !== null && effMax !== undefined ? `${effMax.toFixed(1)}°` : "+∞";
      const objTag = ax.name !== "Z" && ax.objective_limited && state.calibration?.active_objective ? ` (${state.calibration.active_objective})` : "";
      const hasBothLimits =
        effMin !== null && effMin !== undefined &&
        effMax !== null && effMax !== undefined &&
        effMax > effMin;

      if (hasBothLimits && ax.online && ax.position_deg !== null && ax.position_deg !== undefined) {
        const span = effMax - effMin;
        const frac = (ax.position_deg - effMin) / span;
        const pct = Math.max(0, Math.min(100, frac * 100));
        dom.rangeTrack.classList.remove("hidden");
        if (!dom.rangeTrack.classList.contains("is-dragging")) {
          dom.rangeFill.style.width = `${pct.toFixed(1)}%`;
          dom.rangeMarker.style.left = `${pct.toFixed(1)}%`;
        }
        dom.rangeMarker.classList.toggle("at-limit", frac <= 0.015 || frac >= 0.985);
        dom.rangeMarker.classList.toggle("near-limit", (frac > 0.015 && frac < 0.07) || (frac > 0.93 && frac < 0.985));
        dom.rangeTrack.title = `${ax.name}: ${pct.toFixed(0)}% of [${minStr}, ${maxStr}]${objTag}`;
        if (effMin < 0 && effMax > 0) {
          const zPct = ((0 - effMin) / span) * 100;
          dom.rangeZero.classList.remove("hidden");
          dom.rangeZero.style.left = `${zPct.toFixed(1)}%`;
        } else {
          dom.rangeZero.classList.add("hidden");
        }
        // Highlight learned valid focus band directly on Z's travel-limit bar!
        const objBand = ax.name === "Z" && state.calibration?.objectives?.[state.calibration.active_objective]?.focus_band_deg;
        if (Array.isArray(objBand) && objBand.length === 2 && objBand[1] > objBand[0]) {
          const b0 = Math.max(0, Math.min(100, ((objBand[0] - effMin) / span) * 100));
          const b1 = Math.max(b0 + 1, Math.min(100, ((objBand[1] - effMin) / span) * 100));
          dom.rangeBand.classList.remove("hidden");
          dom.rangeBand.style.left = `${b0.toFixed(1)}%`;
          dom.rangeBand.style.width = `${(b1 - b0).toFixed(1)}%`;
          dom.rangeTrack.title = `Z: ${pct.toFixed(0)}% · Valid focus band [${objBand[0].toFixed(0)}°, ${objBand[1].toFixed(0)}°]`;
        } else {
          dom.rangeBand.classList.add("hidden");
        }
        const rangeLabel = ax.name === "Z" ? "Range" : "Lim";
        const pctLabel = ax.name === "Z" && frac < 0 ? "Below (free)" : `${pct.toFixed(0)}%`;
        dom.limits.textContent = `${rangeLabel} [${minStr}, ${maxStr}]${objTag} · ${pctLabel}`;
      } else {
        dom.rangeTrack.classList.add("hidden");
        const rangeLabel = ax.name === "Z" ? "Range" : "Lim";
        dom.limits.textContent =
          effMin !== null || effMax !== null ? `${rangeLabel} [${minStr}, ${maxStr}]${objTag}` : "Limits: none";
      }

      dom.tele.textContent = ax.online
        ? `${ax.load_pct.toFixed(0)}% · ${ax.voltage_v.toFixed(1)}V · ${ax.temp_c}°C`
        : ax.last_error
        ? "Comm err"
        : "—";

      // Update Limits Card (never clobber focused config inputs)
      hdom.lamp.className = lamp;
      hdom.name.textContent = `${ax.name} (${ax.label})`;
      hdom.badge.className = `axis-badge ${badge.cls}`;
      hdom.badge.textContent = badge.text;
      hdom.pos.textContent = formatDeg(ax.position_deg);
      hdom.pos.classList.toggle("muted", !ax.online);
      if (hdom.limReadout) {
        const minTxt = ax.min_deg !== null && ax.min_deg !== undefined ? `${ax.min_deg.toFixed(1)}°` : "none";
        const maxTxt = ax.max_deg !== null && ax.max_deg !== undefined ? `${ax.max_deg.toFixed(1)}°` : "none";
        hdom.limReadout.innerHTML = `<span>Min: <strong>${minTxt}</strong></span><span>Max: <strong>${maxTxt}</strong></span>`;
      }

      hdom.zero.disabled = !ax.online;
      hdom.min.disabled = !ax.online;
      hdom.clearMin.disabled = !ax.online || ax.min_deg === null || ax.min_deg === undefined;
      hdom.max.disabled = !ax.online;
      hdom.clearMax.disabled = !ax.online || ax.max_deg === null || ax.max_deg === undefined;
      hdom.reboot.classList.toggle("hidden", !ax.hw_error);

      if (document.activeElement !== hdom.cfgId) hdom.cfgId.value = String(ax.servo_id);
      if (document.activeElement !== hdom.cfgGear) hdom.cfgGear.value = String(ax.gear_ratio);
      if (document.activeElement !== hdom.cfgVel) hdom.cfgVel.value = String(ax.profile_velocity);
      if (document.activeElement !== hdom.cfgInv) hdom.cfgInv.checked = Boolean(ax.invert);
    }

    if (state.last_scan && state.last_scan.length > 0) {
      renderScanTable(state.last_scan);
    }
    showStageError(state.last_error);
    renderUnifiedEvents();
    if (latestVision) drawZColumnCanvas(latestVision);
    updateFooter();
  }

  // =========================================================================
  // Autonomous Vision, Tracker & Built-In Clip Viewer UI
  // =========================================================================
  let allEncounters = [];
  let selectedClipId = null;
  let clipFilter = "all";
  let clipSort = el.clipSortSelect?.value || "newest";
  let clipPlaybackRate = 1.0;

  function parseClipTimestampMs(enc) {
    const raw = String(enc?.started_at || "").trim();
    if (raw) {
      const norm = raw.indexOf("T") === -1 && /^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}/.test(raw)
        ? raw.replace(/\s+/, "T")
        : raw;
      const ms = Date.parse(norm);
      if (Number.isFinite(ms)) return ms;
    }
    const m = String(enc?.id || "").match(/(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/);
    if (m) {
      const t = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]), Number(m[5]), Number(m[6])).getTime();
      if (Number.isFinite(t)) return t;
    }
    return 0;
  }

  function clampSidebarWidth(px) {
    const wsW = el.workspace?.clientWidth || window.innerWidth || 1280;
    const dynamicMax = Math.max(SIDEBAR_MIN_PX, Math.min(SIDEBAR_MAX_PX, wsW - 420));
    return Math.round(Math.max(SIDEBAR_MIN_PX, Math.min(dynamicMax, px)));
  }

  function syncFeedExpandButton() {
    if (!el.feedExpandBtn) return;
    const isExpanded = sidebarWidthPx <= SIDEBAR_MIN_PX + 12;
    el.feedExpandBtn.classList.toggle("btn-active-pill", isExpanded);
    el.feedExpandBtn.textContent = isExpanded ? "Default Split" : "Expand Feed";
  }

  function applySidebarWidth(px, persist = false) {
    sidebarWidthPx = clampSidebarWidth(px);
    if (el.workspace) {
      el.workspace.style.setProperty("--sidebar-width", `${sidebarWidthPx}px`);
    }
    if (persist) {
      localStorage.setItem(STORAGE_KEY_SIDEBAR_W, String(sidebarWidthPx));
    }
    syncFeedExpandButton();
  }

  function applyFeedHeight(px, persist = false) {
    if (!el.viewportAxes) return;
    if (px === null || px === undefined || Number.isNaN(Number(px))) {
      customFeedHeightPx = null;
      el.viewportAxes.classList.remove("has-custom-height");
      el.viewportAxes.style.height = "";
      el.viewportAxes.style.aspectRatio = latestCameraAspect;
      if (persist) localStorage.removeItem(STORAGE_KEY_FEED_H);
      return;
    }
    const maxH = Math.max(480, window.innerHeight - 130);
    const clamped = Math.round(Math.max(FEED_H_MIN_PX, Math.min(maxH, Number(px))));
    customFeedHeightPx = clamped;
    el.viewportAxes.classList.add("has-custom-height");
    el.viewportAxes.style.height = `${clamped}px`;
    el.viewportAxes.style.aspectRatio = "auto";
    if (persist) localStorage.setItem(STORAGE_KEY_FEED_H, String(clamped));
  }

  function setWatchLogOpen(open) {
    watchLogOpen = Boolean(open);
    if (el.workspace && currentView === "watch") {
      el.workspace.classList.toggle("watch-log-open", watchLogOpen);
    }
    if (el.watchLogToggleBtn) {
      el.watchLogToggleBtn.classList.toggle("btn-active-pill", watchLogOpen);
      el.watchLogToggleBtn.setAttribute("aria-pressed", String(watchLogOpen));
    }
  }

  function switchWorkspaceView(view) {
    let v = view === "watch" || view === "clips" || view === "photos" || view === "scan" ? view : "home";
    if (isReadOnlyViewer && v === "home") v = "watch";
    currentView = v;
    el.ribbonTabs.forEach((t) => t.classList.toggle("active", (t.dataset.view || "home") === v));
    if (el.appRoot) {
      el.appRoot.className = `matlab-app app-view-${v}`;
    }
    el.workspace.className = `desktop-workspace view-${v}${v === "watch" && watchLogOpen ? " watch-log-open" : ""}`;
    if (el.watchLogToggleBtn) {
      el.watchLogToggleBtn.classList.toggle("btn-active-pill", v === "watch" && watchLogOpen);
      el.watchLogToggleBtn.setAttribute("aria-pressed", String(v === "watch" && watchLogOpen));
    }
    const needLiveMjpeg = (v === "home" || v === "watch");
    if (el.cameraMjpeg && activeMode === "server") {
      if (!needLiveMjpeg) {
        // Pause background 25 FPS MJPEG stream when watching clips / maps / photos to free
        // Chrome's HTTP/1.1 connection pool and video decoder for instant smooth clip playback!
        if (el.cameraMjpeg.getAttribute("src")) {
          el.cameraMjpeg.removeAttribute("src");
        }
      } else if (cameraActive && !userStoppedCamera && !el.cameraMjpeg.getAttribute("src")) {
        el.cameraMjpeg.src = `/api/camera/stream?t=${Date.now()}`;
      }
    }
    if (v === "clips") {
      loadEncounters(selectedClipId);
    } else if (el.clipVideo && !el.clipVideo.paused) {
      el.clipVideo.pause();
    }
    if (v === "photos") {
      loadPhotos(selectedPhotoId);
    }
    if (v === "scan") {
      loadScanStatus();
    }
  }

  function getFilteredEncounters() {
    let list = allEncounters.slice();
    if (clipFilter === "multi") {
      list = list.filter((e) => Number(e.max_sharp_microbes || 1) >= 2 || Number(e.interaction_events || 0) >= 1);
    } else if (clipFilter === "sharp") {
      list = list.filter((e) => Number(e.peak_focus || 0) >= 900);
    } else if (clipFilter === "quality") {
      list = list.filter((e) => Number(e.quality_score || 0) >= 50);
    } else if (clipFilter === "starred") {
      list = list.filter((e) => Boolean(e.starred));
    }

    if (clipSort === "interactive") {
      list.sort(
        (a, b) =>
          (Number(b.max_sharp_microbes || 1) * 20 + Number(b.interaction_events || 0) * 15 + Number(b.quality_score || 0)) -
          (Number(a.max_sharp_microbes || 1) * 20 + Number(a.interaction_events || 0) * 15 + Number(a.quality_score || 0))
      );
    } else if (clipSort === "quality") {
      list.sort((a, b) => Number(b.quality_score || 0) - Number(a.quality_score || 0));
    } else if (clipSort === "unique") {
      list.sort(
        (a, b) =>
          (Number(b.uniqueness_score ?? 50) - Number(a.uniqueness_score ?? 50))
          || (Number(b.quality_score || 0) - Number(a.quality_score || 0))
      );
    } else if (clipSort === "smoothness") {
      list.sort((a, b) => Number(b.smoothness_score ?? 100) - Number(a.smoothness_score ?? 100));
    } else if (clipSort === "focus") {
      list.sort((a, b) => Number(b.peak_focus || 0) - Number(a.peak_focus || 0));
    } else if (clipSort === "duration") {
      list.sort((a, b) => Number(b.duration_s || 0) - Number(a.duration_s || 0));
    } else {
      list.sort((a, b) => {
        const dt = parseClipTimestampMs(b) - parseClipTimestampMs(a);
        if (dt !== 0) return dt;
        const idA = String(a?.id || "");
        const idB = String(b?.id || "");
        return idB > idA ? 1 : (idB < idA ? -1 : 0);
      });
    }
    return list;
  }

  function focusPillClass(f) {
    if (f >= 1350) return "good";
    if (f >= 500) return "mid";
    return "poor";
  }

  function qualityPillClass(q) {
    if (q >= 55) return "good";
    if (q >= 32) return "mid";
    return "poor";
  }

  function formatClipTimestamp(isoStr, includeSeconds = false) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr).replace("T", " ").slice(0, 16);
    const now = new Date();
    const sameDay = (
      d.getFullYear() === now.getFullYear()
      && d.getMonth() === now.getMonth()
      && d.getDate() === now.getDate()
    );
    const timeOpts = includeSeconds
      ? { hour: "numeric", minute: "2-digit", second: "2-digit" }
      : { hour: "numeric", minute: "2-digit" };
    const tStr = d.toLocaleTimeString([], timeOpts);
    if (sameDay) return tStr;
    const dStr = d.toLocaleDateString([], { month: "short", day: "numeric" });
    return `${dStr} · ${tStr}`;
  }

  function renderClipLibrary() {
    const list = getFilteredEncounters();
    if (el.clipsCountBadge) el.clipsCountBadge.textContent = String(allEncounters.length);
    if (el.clipLibSummary) {
      el.clipLibSummary.textContent =
        list.length === allEncounters.length
          ? `${allEncounters.length} clip${allEncounters.length === 1 ? "" : "s"}`
          : `${list.length} / ${allEncounters.length} shown`;
    }
    if (!el.clipLibraryList) return;

    if (list.length === 0) {
      el.clipLibraryList.innerHTML = `<div class="muted-cell" style="padding:20px;text-align:center;">No clips match this filter.</div>`;
      return;
    }

    el.clipLibraryList.innerHTML = "";
    for (const enc of list) {
      const card = document.createElement("div");
      card.className = "clip-card" + (enc.id === selectedClipId ? " active" : "");
      card.dataset.encId = enc.id;
      const peakF = Math.round(Number(enc.peak_focus || 0));
      const qual = Math.round(Number(enc.quality_score || 0));
      const uniq = enc.uniqueness_score != null ? Math.round(Number(enc.uniqueness_score)) : null;
      const smooth = Math.round(Number(enc.smoothness_score ?? 100));
      const isStab = Boolean(enc.stabilized);
      const isTripod = Array.isArray(enc.behavior_tags) && enc.behavior_tags.includes("cinema_tripod_fixed");
      const dur = Number(enc.duration_s || 0).toFixed(1);
      const spd = Number(enc.avg_speed_um_s || 0).toFixed(1);
      const maxM = Number(enc.max_sharp_microbes || 1);
      const nInt = Number(enc.interaction_events || 0);
      const title = (enc.taxon_label && enc.taxon_label !== "Unclassified")
        ? enc.taxon_label
        : (enc.id || "").replace(/^enc_/, "");
      const fullTs = (enc.started_at || "").replace("T", " ");
      const shortTs = formatClipTimestamp(enc.started_at, false);
      card.innerHTML = `
        <img class="clip-card-thumb" src="/api/encounters/${encodeURIComponent(enc.id)}/thumbnail?kind=crop" alt="" loading="lazy" />
        <div class="clip-card-body">
          <div class="clip-card-top">
            <span class="clip-card-title" title="${title}">${title}</span>
            <span class="clip-card-top-right">
              ${shortTs ? `<span class="clip-card-time" title="${fullTs}">${shortTs}</span>` : ""}
              ${enc.starred ? `<span class="clip-card-star" title="Starred">&#9733;</span>` : ""}
            </span>
          </div>
          <div class="clip-card-meta">
            <span class="clip-pill ${qualityPillClass(qual)}" title="Self-calibrating Quality v2 (craft + corpus uniqueness)">Q:${qual}</span>
            ${uniq != null ? `<span class="clip-pill ${uniq >= 60 ? "interact" : uniq >= 40 ? "mid" : "poor"}" title="Corpus uniqueness & biological rarity (0-100)">U:${uniq}</span>` : ""}
            <span class="clip-pill ${qualityPillClass(smooth)}" title="Optical camera smoothness (0-100)">S:${smooth}</span>
            ${isTripod ? `<span class="clip-pill good" title="Cinema Auto-Director Studio Tripod">TRIPOD</span>` : ""}
            ${isStab ? `<span class="clip-pill multi" title="Post-stabilized">STAB</span>` : ""}
            <span class="clip-pill ${focusPillClass(peakF)}">F:${peakF}</span>
            ${maxM >= 2 ? `<span class="clip-pill multi" title="${maxM} living organisms simultaneously in view">${maxM} ORG</span>` : ""}
            ${nInt >= 1 ? `<span class="clip-pill interact">INT:${nInt}</span>` : ""}
            <span>${dur}s</span>
            <span>${spd} &mu;m/s</span>
          </div>
        </div>
      `;
      card.addEventListener("click", () => selectClip(enc.id, true));
      el.clipLibraryList.appendChild(card);
    }
  }

  function clearClipPlayer() {
    selectedClipId = null;
    if (el.clipPlayerId) el.clipPlayerId.textContent = "No clip selected";
    if (el.clipPlayerObj) el.clipPlayerObj.textContent = "";
    if (el.clipVideo) {
      el.clipVideo.pause();
      el.clipVideo.removeAttribute("src");
      el.clipVideo.load();
    }
    if (el.clipVideoPlaceholder) el.clipVideoPlaceholder.classList.remove("hidden");
    if (el.clipVideoLoading) el.clipVideoLoading.classList.add("hidden");
    if (el.clipCropImg) el.clipCropImg.classList.add("hidden");
    if (el.clipCropEmpty) el.clipCropEmpty.classList.remove("hidden");
    if (el.clipMQ) el.clipMQ.textContent = "—";
    if (el.clipMSmooth) el.clipMSmooth.textContent = "—";
    if (el.clipMF) el.clipMF.textContent = "—";
    if (el.clipMDur) el.clipMDur.textContent = "—";
    if (el.clipMSpd) el.clipMSpd.textContent = "—";
    if (el.clipMMulti) el.clipMMulti.textContent = "—";
    if (el.clipMSize) el.clipMSize.textContent = "—";
    if (el.clipTaxonInput) el.clipTaxonInput.value = "";
    if (el.clipNotesInput) el.clipNotesInput.value = "";
    if (el.clipReadonlyCaption) el.clipReadonlyCaption.textContent = "Select a recorded microbe clip below to watch.";
    if (el.clipStarBtn) {
      el.clipStarBtn.disabled = true;
      el.clipStarBtn.classList.remove("starred");
      el.clipStarBtn.innerHTML = "&#9734; Star";
    }
    if (el.clipStabilizeBtn) {
      el.clipStabilizeBtn.disabled = true;
      el.clipStabilizeBtn.textContent = "Stabilize";
    }
    if (el.clipDeleteBtn) el.clipDeleteBtn.disabled = true;
    if (el.clipRevealBtn) el.clipRevealBtn.disabled = true;
    if (el.clipSaveNoteBtn) el.clipSaveNoteBtn.disabled = true;
    if (el.clipDownloadBtn) {
      el.clipDownloadBtn.classList.add("hidden");
      el.clipDownloadBtn.removeAttribute("href");
    }
  }

  function selectClip(encId, autoplay = true) {
    const enc = allEncounters.find((e) => e.id === encId);
    if (!enc) {
      clearClipPlayer();
      return;
    }
    selectedClipId = enc.id;
    renderClipLibrary();

    if (el.clipPlayerId) el.clipPlayerId.textContent = enc.id;
    if (el.clipPlayerObj) {
      const niceTs = formatClipTimestamp(enc.started_at, true) || (enc.started_at || "").replace("T", " ");
      el.clipPlayerObj.textContent = `${enc.objective || "10x"} · ${niceTs}`;
    }

    if (el.clipMQ) el.clipMQ.textContent = `${Math.round(Number(enc.quality_score || 0))} / 100`;
    if (el.clipMSmooth) {
      const sm = Math.round(Number(enc.smoothness_score ?? 100));
      el.clipMSmooth.textContent = enc.stabilized ? `${sm}% · Stab` : `${sm}%`;
    }
    if (el.clipMF) el.clipMF.textContent = `${Math.round(Number(enc.peak_focus || 0))}`;
    if (el.clipMDur) el.clipMDur.textContent = `${Number(enc.duration_s || 0).toFixed(1)} s`;
    if (el.clipMSpd) el.clipMSpd.textContent = `${Number(enc.avg_speed_um_s || 0).toFixed(1)} µm/s`;
    if (el.clipMMulti) {
      const m = Number(enc.max_sharp_microbes || 1);
      const ie = Number(enc.interaction_events || 0);
      el.clipMMulti.textContent = ie > 0 ? `${m}× · ${ie} int` : `${m}×`;
    }
    if (el.clipMSize) el.clipMSize.textContent = `${Number(enc.equiv_diam_um || 0).toFixed(1)} µm`;

    if (el.clipTaxonInput) el.clipTaxonInput.value = enc.taxon_label || "";
    if (el.clipNotesInput) el.clipNotesInput.value = enc.agent_notes || "";
    if (el.clipReadonlyCaption) {
      const labelTxt = enc.taxon_label && enc.taxon_label !== "Unclassified" ? enc.taxon_label : "Live Pond Microbe";
      const notesTxt = (enc.agent_notes || "").trim();
      el.clipReadonlyCaption.textContent = "";
      const strong = document.createElement("strong");
      strong.textContent = labelTxt;
      el.clipReadonlyCaption.appendChild(strong);
      el.clipReadonlyCaption.appendChild(
        document.createTextNode(
          notesTxt ? ` — ${notesTxt}` : ` · Captured at ${enc.objective || "10x"} (${Number(enc.duration_s || 0).toFixed(1)}s)`
        )
      );
    }
    if (el.clipDownloadBtn) {
      el.clipDownloadBtn.href = `/api/encounters/${encodeURIComponent(enc.id)}/video?download=1`;
      el.clipDownloadBtn.download = `${enc.id}.webm`;
      el.clipDownloadBtn.classList.remove("hidden");
    }
    if (el.clipRevealBtn) el.clipRevealBtn.disabled = false;
    if (el.clipSaveNoteBtn) el.clipSaveNoteBtn.disabled = false;
    if (el.clipStabilizeBtn) {
      el.clipStabilizeBtn.disabled = false;
      el.clipStabilizeBtn.textContent = enc.stabilized ? "Re-Stabilize" : "Stabilize";
    }
    if (el.clipDeleteBtn) el.clipDeleteBtn.disabled = false;
    if (el.clipStarBtn) {
      el.clipStarBtn.disabled = false;
      el.clipStarBtn.classList.toggle("starred", Boolean(enc.starred));
      el.clipStarBtn.innerHTML = enc.starred ? "&#9733; Starred" : "&#9734; Star";
    }

    if (el.clipCropImg && el.clipCropEmpty) {
      el.clipCropImg.onload = () => {
        el.clipCropImg.classList.remove("hidden");
        el.clipCropEmpty.classList.add("hidden");
      };
      el.clipCropImg.onerror = () => {
        el.clipCropImg.classList.add("hidden");
        el.clipCropEmpty.classList.remove("hidden");
      };
      el.clipCropImg.src = `/api/encounters/${encodeURIComponent(enc.id)}/thumbnail?kind=crop`;
    }

    if (el.clipVideo) {
      if (el.clipVideoPlaceholder) el.clipVideoPlaceholder.classList.add("hidden");
      if (el.clipVideoLoading) el.clipVideoLoading.classList.remove("hidden");
      el.clipVideo.loop = Boolean(el.clipLoopToggle?.checked);
      const vidTag = `${enc.stabilized ? "s" : "r"}_${Math.round(Number(enc.smoothness_score ?? 100))}`;
      el.clipVideo.src = `/api/encounters/${encodeURIComponent(enc.id)}/video?v=${vidTag}`;
      el.clipVideo.load();
      el.clipVideo.onloadeddata = () => {
        if (el.clipVideoLoading) el.clipVideoLoading.classList.add("hidden");
        el.clipVideo.playbackRate = clipPlaybackRate;
        if (autoplay) {
          el.clipVideo.play().catch(() => {});
        }
      };
      el.clipVideo.onerror = () => {
        if (el.clipVideoLoading) el.clipVideoLoading.classList.add("hidden");
      };
    }
  }

  function stepSelectedClip(delta) {
    const list = getFilteredEncounters();
    if (!list.length) return;
    const idx = list.findIndex((e) => e.id === selectedClipId);
    const nextIdx = idx < 0 ? 0 : (idx + delta + list.length) % list.length;
    selectClip(list[nextIdx].id, true);
  }

  async function loadEncounters(preferClipId = null) {
    try {
      const res = await fetch("/api/encounters?limit=500");
      const data = await res.json();
      allEncounters = data.encounters || [];
      if (el.clipsCountBadge) el.clipsCountBadge.textContent = String(allEncounters.length);

      // Update compact Recent Encounters table in Tracker tab (clickable to open in Clip Viewer!)
      if (el.encountersTbody) {
        const recent = allEncounters.slice(0, 14);
        if (recent.length === 0) {
          el.encountersTbody.innerHTML = `<tr><td colspan="4" class="muted-cell">No encounters recorded yet</td></tr>`;
        } else {
          el.encountersTbody.innerHTML = "";
          for (const enc of recent) {
            const tr = document.createElement("tr");
            tr.className = "enc-clickable";
            tr.title = `Click to play ${enc.id} in Clip Viewer`;
            const shortId = (enc.id || "").replace(/^enc_/, "");
            tr.innerHTML = `
              <td class="mono">${enc.starred ? "★ " : ""}${shortId}</td>
              <td class="mono">${Number(enc.duration_s || 0).toFixed(1)}s</td>
              <td class="mono">${Math.round(Number(enc.quality_score || 0))}</td>
              <td>${enc.taxon_label || "Unclassified"}</td>
            `;
            tr.addEventListener("click", () => {
              switchWorkspaceView("clips");
              selectClip(enc.id, true);
            });
            el.encountersTbody.appendChild(tr);
          }
        }
      }

      renderClipLibrary();

      // If we're currently in CLIPS view, select requested or first available clip
      const inClipsView = el.workspace?.classList.contains("view-clips");
      if (inClipsView) {
        const list = getFilteredEncounters();
        const targetId = preferClipId || selectedClipId;
        if (targetId && allEncounters.some((e) => e.id === targetId)) {
          if (selectedClipId !== targetId) selectClip(targetId, false);
        } else if (list.length > 0) {
          selectClip(list[0].id, false);
        } else {
          clearClipPlayer();
        }
      }
    } catch (err) {
      console.error("Failed to load encounters:", err);
    }
  }

  function renderVisionState(v) {
    latestVision = v;
    const active = v.mode && v.mode !== "off";
    if (v.recording) {
      el.visionLamp.className = "ui-lamp lamp-error";
    } else if (v.locked_track_id !== null && v.locked_track_id !== undefined) {
      el.visionLamp.className = "ui-lamp lamp-active";
    } else if (active) {
      el.visionLamp.className = "ui-lamp lamp-info";
    } else {
      el.visionLamp.className = "ui-lamp lamp-idle";
    }

    if (document.activeElement !== el.visionModeSelect) {
      el.visionModeSelect.value = v.mode || "off";
    }
    el.visionAutorec.checked = Boolean(v.auto_record);
    el.visionZchase.checked = Boolean(v.z_chase_enabled);
    el.visionHud.checked = Boolean(v.overlay_enabled);
    if (el.hudToggle) el.hudToggle.checked = Boolean(v.overlay_enabled);
    if (el.enhanceToggle && v.contrast_enhance !== undefined) {
      el.enhanceToggle.checked = Boolean(v.contrast_enhance);
    }
    if (el.lookSelect && v.look_mode && document.activeElement !== el.lookSelect) {
      el.lookSelect.value = v.look_mode;
    }
    if (el.zoomSelect && v.digital_zoom && document.activeElement !== el.zoomSelect) {
      el.zoomSelect.value = String(v.digital_zoom);
    }

    el.visionStateBadge.textContent = v.recording ? `${v.auto_state} · REC` : (v.auto_state || "IDLE");
    el.visionStateBadge.className = v.recording
      ? "axis-badge badge-error"
      : active
      ? "axis-badge badge-homed"
      : "axis-badge";
    el.visionFpsReadout.textContent = active && v.vision_fps ? `${v.vision_fps.toFixed(1)} fps` : "—";

    const locked = v.locked_track;
    if (locked) {
      el.visionTargetTitle.textContent = `LOCK #${locked.track_id} · ${locked.speed_um_s.toFixed(0)} µm/s · Z ${v.z_trend || "●"}`;
      el.visionUnlockBtn.disabled = false;
    } else {
      el.visionTargetTitle.textContent = active ? "Searching for Microbes…" : "No Target Locked";
      el.visionUnlockBtn.disabled = true;
    }

    const sharp = v.frame_metrics?.frame_sharpness;
    el.visionTargetMetrics.textContent = `Tracks: ${v.track_count || 0} · Sharp: ${sharp !== undefined ? sharp : "—"}`;
    const cmd = v.last_servo_cmd_deg || { X: 0, Y: 0, Z: 0 };
    el.visionServoCmd.textContent = `Δ ${cmd.X.toFixed(2)}, ${cmd.Y.toFixed(2)}, ${cmd.Z.toFixed(2)}°`;

    // Sync AI IN CONTROL header pill + dedicated left-column AI & Autonomy panel
    const ai = v.ai_control || {};
    const fObj = v.focus || {};
    const scanRunning = Boolean(latestScanStatus?.running);
    const autoDriving =
      Boolean(ai.active) ||
      Boolean(fObj.busy) ||
      Boolean(fObj.hold_enabled) ||
      scanRunning ||
      v.mode === "track_live" ||
      v.mode === "autonomous";

    let controlTitle = "MANUAL";
    let bannerMsg = "Manual control active — stage and focus await your commands";
    if (ai.active) {
      controlTitle = "AI IN CONTROL";
      bannerMsg = ai.task ? `AI IN CONTROL — ${ai.task}` : "AI IN CONTROL — operating microscope";
    } else if (scanRunning) {
      controlTitle = "SLIDE SCAN";
      bannerMsg = "Automated slide mapping scan in progress — click Take Control to abort";
    } else if (fObj.busy) {
      controlTitle = "AUTO FOCUS";
      bannerMsg = "Quick Focus active — sweeping for sharpest specimen plane";
    } else if (v.mode === "autonomous") {
      controlTitle = "AUTONOMOUS";
      bannerMsg = v.locked_track
        ? `Autonomous chasing microbe #${v.locked_track.track_id} (${v.locked_track.speed_um_s.toFixed(0)} µm/s)`
        : "Autonomous patrol active — scanning slide inside valid limits";
    } else if (v.mode === "track_live") {
      if (v.mission && v.mission.camp_xy) {
        controlTitle = "STUDIO TRIPOD";
        bannerMsg = v.locked_track
          ? `Studio Tripod locked (0 px XY drift) — filming microbe #${v.locked_track.track_id}`
          : "Studio Tripod armed (XY locked) — awaiting sharp passing microbe";
      } else {
        controlTitle = "LIVE TRACK";
        bannerMsg = v.locked_track
          ? `Live tracking microbe #${v.locked_track.track_id} in XYZ`
          : "Live XYZ tracking armed — awaiting motile microbe";
      }
    } else if (fObj.hold_enabled) {
      controlTitle = "HOLD FOCUS";
      bannerMsg = `Closed-loop Hold Focus active (${fObj.state || "LOCKED"}) — tracking focus while you pan`;
    }

    if (el.aiControlPill) {
      el.aiControlPill.classList.toggle("hidden", !autoDriving);
      if (autoDriving) {
        el.aiControlLabel.textContent = ai.active && ai.task ? `AI: ${ai.task}` : controlTitle;
      }
    }
    if (el.aiStatusPanel) {
      el.aiStatusPanel.classList.toggle("is-ai-active", autoDriving);
      el.aiPanelLamp.className = autoDriving ? "ui-lamp lamp-warn" : "ui-lamp lamp-idle";
      el.aiPanelModeBadge.textContent = controlTitle;
      el.aiPanelModeBadge.className = autoDriving ? "axis-badge badge-warn" : "axis-badge";
      el.aiTakeoverBtn.classList.toggle("hidden", !autoDriving);
      el.aiBannerRow.classList.toggle("is-active", autoDriving);
      el.aiBannerText.textContent = bannerMsg;

      const curSharp = fObj.hold_enabled || fObj.sharpness > 0 ? Number(fObj.sharpness || 0) : Number(v.frame_metrics?.frame_sharpness || 0);
      el.aiMetricSharp.textContent = curSharp > 0 ? `${Math.round(curSharp)} (${fObj.state || "OK"})` : "—";
      const band = fObj.focus_band_deg;
      el.aiMetricBand.textContent =
        Array.isArray(band) && band.length === 2 ? `[${Math.round(band[0])}°, ${Math.round(band[1])}°]` : "Learning…";
      el.aiMetricTracks.textContent = v.locked_track
        ? `${v.track_count || 0} (Lock #${v.locked_track.track_id})`
        : `${v.track_count || 0}`;
      const zPred = fObj.signed_z_pred && fObj.signed_z_pred !== "?" ? fObj.signed_z_pred : "—";
      const tiltVal = Math.abs(fObj.tilt_dz_dx || 0) > 0.05 ? ` · dZ/dX ${(fObj.tilt_dz_dx || 0).toFixed(1)}` : "";
      el.aiMetricZpred.textContent = `${zPred}${tiltVal}`;

      if (curSharp > 0 || sharpnessHistory.length > 0) {
        sharpnessHistory.push(curSharp);
        if (sharpnessHistory.length > 60) sharpnessHistory.shift();
        drawSharpnessSparkline();
      }
    }

    // Sync WATCH cinema-mode compact telemetry header & safety pill
    const watchSharp = fObj.hold_enabled || fObj.sharpness > 0
      ? Number(fObj.sharpness || 0)
      : Number(v.frame_metrics?.frame_sharpness || 0);
    if (el.watchSharpVal) {
      el.watchSharpVal.textContent = watchSharp > 0 ? String(Math.round(watchSharp)) : "—";
    }
    if (el.watchMicrobesVal) {
      el.watchMicrobesVal.textContent = v.locked_track
        ? `${v.track_count || 0} (#${v.locked_track.track_id})`
        : String(v.track_count || 0);
    }
    if (el.watchAiBadge) {
      el.watchAiBadge.textContent = controlTitle;
      el.watchAiBadge.className = autoDriving ? "axis-badge badge-warn" : "axis-badge";
    }
    if (el.watchTakeoverBtn) {
      el.watchTakeoverBtn.classList.toggle("hidden", !autoDriving);
    }

    // Sync User ROI bar
    if (el.roiStatusText && el.roiActions) {
      const uroi = v.user_roi;
      if (uroi && Array.isArray(uroi.bbox)) {
        const [rx, ry, rw, rh] = uroi.bbox;
        el.roiStatusText.textContent = uroi.label
          ? `ROI [${uroi.label}] ${rw}×${rh}px · F:${Math.round(uroi.sharpness || 0)}`
          : `ROI Ref ${rw}×${rh}px @ (${rx},${ry}) · F:${Math.round(uroi.sharpness || 0)}`;
        el.roiActions.classList.remove("hidden");
      } else {
        el.roiStatusText.textContent = "Click any box to lock, focus & track XYZ (Shift+Click: focus Z only) · Drag to label · Right-click: clear";
        el.roiActions.classList.add("hidden");
      }
    }

    // Sync Quick Focus / Next Focus / Hold Focus bar on Stage tab
    if (v.focus) {
      const f = v.focus;
      const someOnline = Boolean(latestStage?.online_count > 0);
      el.quickFocusBtn.disabled = !someOnline || Boolean(f.busy);
      if (el.fineFocusBtn) el.fineFocusBtn.disabled = !someOnline || Boolean(f.busy);
      if (el.bioPlaneBtn) el.bioPlaneBtn.disabled = !someOnline || Boolean(f.busy);
      el.nextFocusBtn.disabled = !someOnline || Boolean(f.busy);
      el.quickFocusBtn.textContent = f.busy ? "Focusing…" : "Quick Focus";
      el.holdFocusBtn.classList.toggle("btn-hold-active", Boolean(f.hold_enabled));
      el.holdFocusBtn.textContent = f.hold_enabled ? "Hold: ON" : "Hold Focus";
      if (el.spotLifeBtn) {
        const spotOn = active;
        el.spotLifeBtn.classList.toggle("btn-hold-active", spotOn);
        el.spotLifeBtn.textContent = spotOn ? `Spot: ${v.track_count || 0}` : "Spot Life";
      }
      if (f.hold_enabled) {
        const tilt = Math.abs(f.tilt_dz_dx || 0) > 0.05 || Math.abs(f.tilt_dz_dy || 0) > 0.05
          ? ` · T:${(f.tilt_dz_dx || 0).toFixed(1)}`
          : "";
        const pred = f.signed_z_pred && f.signed_z_pred !== "?" ? ` · ${f.signed_z_pred}` : "";
        el.focusPlaneReadout.textContent = `${f.state || "HOLD"} · S:${Math.round(f.sharpness || 0)}${tilt}${pred}`;
      } else if (f.total_planes > 0) {
        el.focusPlaneReadout.textContent = `P${f.active_plane}/${f.total_planes} (${f.last_elapsed_s}s)`;
      } else {
        el.focusPlaneReadout.textContent = "—";
      }
    }

    const tracks = v.tracks || [];
    if (!active) {
      el.visionTracksTbody.innerHTML = `<tr><td colspan="5" class="muted-cell">Start OpenCV feed &amp; enable Observe / Track</td></tr>`;
    } else if (tracks.length === 0) {
      el.visionTracksTbody.innerHTML = `<tr><td colspan="5" class="muted-cell">No motile microbes detected</td></tr>`;
    } else {
      el.visionTracksTbody.innerHTML = "";
      for (const tr of tracks.slice(0, 6)) {
        const isLocked = tr.track_id === v.locked_track_id;
        const row = document.createElement("tr");
        row.innerHTML = `
          <td class="mono">#${tr.track_id}${isLocked ? " ★" : ""}</td>
          <td class="mono">${tr.speed_um_s.toFixed(0)} µm/s</td>
          <td class="mono">${tr.focus_score.toFixed(0)}</td>
          <td class="mono">${tr.equiv_diam_um.toFixed(0)} µm</td>
          <td><button type="button" class="ml-btn btn-xs ${isLocked ? "tool-btn-danger" : "btn-run-sm"}" data-lock-id="${tr.track_id}">${isLocked ? "Drop" : "Lock"}</button></td>
        `;
        row.querySelector("[data-lock-id]").addEventListener("click", async () => {
          showVisionError(null);
          try {
            renderVisionState(await apiPost("/api/vision/lock", { track_id: isLocked ? null : tr.track_id }));
          } catch (err) {
            showVisionError(err.message);
          }
        });
        el.visionTracksTbody.appendChild(row);
      }
    }

    renderUnifiedEvents();
    renderZColumnAndMission(v);
  }

  let lastZColRange = null;

  function confCssColor(conf) {
    const c = Math.max(0.35, Math.min(1.0, Number(conf || 0.5)));
    const stops = [
      [0.35, [224, 132, 92]],
      [0.62, [242, 206, 72]],
      [0.82, [68, 218, 232]],
      [1.00, [104, 238, 112]],
    ];
    for (let i = 0; i < stops.length - 1; i++) {
      const [c0, col0] = stops[i];
      const [c1, col1] = stops[i + 1];
      if (c <= c1) {
        const t = (c - c0) / Math.max(1e-6, c1 - c0);
        const r = Math.round(col0[0] + t * (col1[0] - col0[0]));
        const g = Math.round(col0[1] + t * (col1[1] - col0[1]));
        const b = Math.round(col0[2] + t * (col1[2] - col0[2]));
        return `rgb(${r},${g},${b})`;
      }
    }
    return "rgb(104,238,112)";
  }

  function drawZColumnCanvas(v) {
    const canvas = el.zColumnCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const zAx = latestStage?.axes?.find((a) => a.name === "Z");
    const curZ = zAx?.position_deg;
    const f = v?.focus || {};
    const peaks = Array.isArray(f.peaks) ? f.peaks : [];
    const prof = Array.isArray(f.z_profile) ? f.z_profile : [];
    const band = Array.isArray(f.focus_band_deg) && f.focus_band_deg.length === 2 ? f.focus_band_deg : null;

    // Determine clean horizontal Z span covering profile, peaks, band, and current Z
    let zLo = zAx?.min_deg ?? null;
    let zHi = zAx?.max_deg ?? null;
    const zs = [];
    if (typeof curZ === "number") zs.push(curZ);
    if (band) { zs.push(band[0], band[1]); }
    peaks.forEach((p) => { if (typeof p.z_deg === "number") zs.push(p.z_deg); });
    prof.forEach((pt) => { if (Array.isArray(pt) && typeof pt[0] === "number") zs.push(pt[0]); });
    if (zLo === null || zHi === null || zHi <= zLo + 5) {
      if (zs.length) {
        zLo = Math.min(...zs) - 45;
        zHi = Math.max(...zs) + 45;
      } else {
        zLo = -100; zHi = 100;
      }
    }
    const padL = 10;
    const padR = 10;
    const span = Math.max(10, zHi - zLo);
    const zToX = (z) => padL + ((Math.max(zLo, Math.min(zHi, z)) - zLo) / span) * (w - padL - padR);
    lastZColRange = { zLo, zHi, padL, padR, w };

    // Subtle grid lines
    ctx.strokeStyle = "#20242c";
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const gx = padL + (i / 4) * (w - padL - padR);
      ctx.beginPath(); ctx.moveTo(gx, 4); ctx.lineTo(gx, h - 14); ctx.stroke();
    }

    // Active Biological Focus Band shading
    if (band) {
      const bx0 = zToX(Math.min(band[0], band[1]));
      const bx1 = zToX(Math.max(band[0], band[1]));
      ctx.fillStyle = "rgba(62, 207, 114, 0.14)";
      ctx.fillRect(bx0, 4, Math.max(4, bx1 - bx0), h - 18);
      ctx.strokeStyle = "rgba(62, 207, 114, 0.45)";
      ctx.strokeRect(bx0, 4, Math.max(4, bx1 - bx0), h - 18);
    }

    // Sharpness vs Z depth curve from last sweep
    if (prof.length >= 2) {
      const maxS = Math.max(100, ...prof.map((pt) => Number(pt[1] || 0)));
      ctx.beginPath();
      prof.forEach((pt, idx) => {
        const px = zToX(pt[0]);
        const py = (h - 16) - (Math.max(0, pt[1]) / maxS) * (h - 24);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = "rgba(72, 212, 232, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.lineTo(zToX(prof[prof.length - 1][0]), h - 15);
      ctx.lineTo(zToX(prof[0][0]), h - 15);
      ctx.closePath();
      ctx.fillStyle = "rgba(72, 212, 232, 0.12)";
      ctx.fill();
    }

    // Discovered focal / biological plane pins
    peaks.slice(0, 5).forEach((pk, idx) => {
      if (typeof pk.z_deg !== "number") return;
      const px = zToX(pk.z_deg);
      const live = Number(pk.moving_organisms || 0) > 0;
      ctx.strokeStyle = live ? "#5ce888" : "#d8a848";
      ctx.lineWidth = live ? 2 : 1.2;
      ctx.beginPath();
      ctx.moveTo(px, 6);
      ctx.lineTo(px, h - 14);
      ctx.stroke();
      ctx.fillStyle = live ? "#5ce888" : "#d8a848";
      ctx.font = "10px Consolas, monospace";
      ctx.fillText(`P${idx + 1}`, Math.max(4, Math.min(w - 22, px - 6)), 14);
    });

    // Live current Z cursor (signal engineering orange)
    if (typeof curZ === "number") {
      const cx = zToX(curZ);
      ctx.strokeStyle = "#f26c1d";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, 2);
      ctx.lineTo(cx, h - 12);
      ctx.stroke();
      ctx.fillStyle = "#f26c1d";
      ctx.beginPath();
      ctx.moveTo(cx, h - 13);
      ctx.lineTo(cx - 4, h - 7);
      ctx.lineTo(cx + 4, h - 7);
      ctx.closePath();
      ctx.fill();
    }

    // Axis min/max/current text labels along bottom
    ctx.fillStyle = "#8a929e";
    ctx.font = "9.5px Consolas, monospace";
    ctx.fillText(`${Math.round(zLo)}° (deep)`, padL, h - 2);
    const hiTxt = `${Math.round(zHi)}° (high)`;
    ctx.fillText(hiTxt, w - padR - ctx.measureText(hiTxt).width, h - 2);
    if (typeof curZ === "number") {
      const curTxt = `Z ${curZ.toFixed(1)}°`;
      ctx.fillStyle = "#f2a068";
      ctx.fillText(curTxt, (w - ctx.measureText(curTxt).width) / 2, h - 2);
    }
  }

  function renderZColumnAndMission(v) {
    if (!v) return;
    drawZColumnCanvas(v);

    // Clickable Plane Chips (Pinned user Z-wall bookmarks + discovered focus peaks!)
    if (el.zPlaneChips) {
      const peaks = v.focus?.peaks || [];
      const curZ = latestStage?.axes?.find((a) => a.name === "Z")?.position_deg;
      const objKey = v.active_objective || "10x";
      let pinnedZ = [];
      try {
        const allPinned = JSON.parse(localStorage.getItem("autoscope_pinned_z") || "{}");
        pinnedZ = Array.isArray(allPinned[objKey]) ? allPinned[objKey] : [];
      } catch (_) {}
      if (peaks.length === 0 && pinnedZ.length === 0) {
        el.zPlaneChips.innerHTML = `<span class="mono-readout muted-inline">Click <b>Pin Z</b> to bookmark upper/lower walls, or run <b>Scan Z Layers</b></span>`;
      } else {
        el.zPlaneChips.innerHTML = "";
        pinnedZ.forEach((pz, pIdx) => {
          const btn = document.createElement("button");
          btn.type = "button";
          const nearCur = typeof curZ === "number" && Math.abs(curZ - Number(pz.z_deg)) <= 7.0;
          btn.className = `z-plane-chip is-living${nearCur ? " is-active" : ""}`;
          btn.textContent = `★ ${pz.label || `Z${pIdx + 1}`} ${Number(pz.z_deg).toFixed(1)}°`;
          btn.title = `Click to jump to pinned Z=${Number(pz.z_deg).toFixed(1)}° (Right-click to remove pin)`;
          btn.addEventListener("click", async () => {
            if (isReadOnlyViewer) return;
            showStageError(null);
            btn.disabled = true;
            try {
              const res = await apiPost("/api/vision/z-jump", { target_z: Number(pz.z_deg), polish: false });
              if (res.vision) renderVisionState(res.vision);
            } catch (err) {
              showStageError(err.message);
            } finally {
              btn.disabled = false;
            }
          });
          btn.addEventListener("contextmenu", (ev) => {
            ev.preventDefault();
            try {
              const allP = JSON.parse(localStorage.getItem("autoscope_pinned_z") || "{}");
              allP[objKey] = (allP[objKey] || []).filter((_, i) => i !== pIdx);
              localStorage.setItem("autoscope_pinned_z", JSON.stringify(allP));
              if (latestVision) renderVisionState(latestVision);
            } catch (_) {}
          });
          el.zPlaneChips.appendChild(btn);
        });
        peaks.slice(0, 5).forEach((pk, idx) => {
          const btn = document.createElement("button");
          btn.type = "button";
          const live = Number(pk.moving_organisms || 0);
          const nearCur = typeof curZ === "number" && Math.abs(curZ - Number(pk.z_deg)) <= 9.0;
          btn.className = `z-plane-chip${live > 0 ? " is-living" : ""}${nearCur ? " is-active" : ""}`;
          const liveTxt = live > 0 ? ` · ${live} live` : (pk.rich_tiles ? ` · ${pk.rich_tiles}t` : "");
          btn.textContent = `P${idx + 1} ${Number(pk.z_deg).toFixed(0)}° (S:${Math.round(pk.sharpness || 0)}${liveTxt})`;
          btn.title = `Click to jump Z directly to Plane ${idx + 1} (${Number(pk.z_deg).toFixed(1)}°)`;
          btn.addEventListener("click", async () => {
            showStageError(null);
            btn.disabled = true;
            try {
              const res = await apiPost("/api/vision/z-jump", { target_z: Number(pk.z_deg), polish: false });
              if (res.vision) renderVisionState(res.vision);
            } catch (err) {
              showStageError(err.message);
            } finally {
              btn.disabled = false;
            }
          });
          el.zPlaneChips.appendChild(btn);
        });
      }
    }

    // Sync AI Mission tab controls
    if (v.mission) {
      const m = v.mission;
      el.missionPresetBtns.forEach((b) => {
        b.classList.toggle("active", b.dataset.missionPreset === m.preset);
      });
      if (el.missionTargetSelect && document.activeElement !== el.missionTargetSelect) {
        el.missionTargetSelect.value = m.target_pref || "balanced";
      }
      if (el.missionZstratSelect && document.activeElement !== el.missionZstratSelect) {
        el.missionZstratSelect.value = m.z_strategy || "dive_oof";
      }
      if (el.missionPaceSelect && document.activeElement !== el.missionPaceSelect) {
        el.missionPaceSelect.value = m.search_pace || "balanced";
      }
      if (el.missionMinsizeSelect && document.activeElement !== el.missionMinsizeSelect) {
        const ms = Number(m.min_size_um || 10);
        el.missionMinsizeSelect.value = ms >= 35 ? "40" : (ms >= 20 ? "24" : (ms >= 11 ? "12" : "8"));
      }
      if (el.missionAutorecChk) el.missionAutorecChk.checked = Boolean(v.auto_record);
      if (el.missionZchaseChk) el.missionZchaseChk.checked = Boolean(v.z_chase_enabled);
    }

    // Sync AI Targets tab count & live table with Lock + Dive Z buttons!
    const visTracks = (v.tracks || []).filter((t) => t.track_id === v.locked_track_id || Number(t.confidence || 0) >= 0.38);
    if (el.aiTargetsTabLabel) {
      el.aiTargetsTabLabel.textContent = `Targets (${visTracks.length})`;
    }
    if (el.aiTargetsTbody) {
      if (visTracks.length === 0) {
        el.aiTargetsTbody.innerHTML = `<tr><td colspan="7" class="muted-cell">No active organisms above confidence gate</td></tr>`;
      } else {
        el.aiTargetsTbody.innerHTML = "";
        for (const tr of visTracks.slice(0, 10)) {
          const isLocked = tr.track_id === v.locked_track_id;
          const isOof = Number(tr.focus_score || 0) < 160;
          const confPct = Math.round(Number(tr.confidence || 0) * 100);
          const pillCol = confCssColor(tr.confidence);
          const row = document.createElement("tr");
          row.innerHTML = `
            <td class="mono">#${tr.track_id}${isLocked ? " ★" : ""}</td>
            <td>${escapeHtml((tr.taxon_label || "Microbe").split("/")[0].trim())}${isOof ? " <span class='muted-inline'>(OOF)</span>" : ""}</td>
            <td class="mono">${Number(tr.equiv_diam_um || 0).toFixed(0)}µm</td>
            <td class="mono">${Number(tr.speed_um_s || 0).toFixed(0)}u/s</td>
            <td class="mono">${Math.round(tr.focus_score || 0)}</td>
            <td><span class="conf-pill" style="background:${pillCol}">${confPct}%</span></td>
            <td style="white-space:nowrap">
              <button type="button" class="ml-btn btn-xs ${isLocked ? "tool-btn-danger" : "btn-run-sm"}" data-ai-lock="${tr.track_id}">${isLocked ? "Drop" : "Lock"}</button>
              <button type="button" class="ml-btn btn-xs primary-btn-sm" data-ai-dive="${tr.track_id}" title="Pull Z onto this organism's focal depth">Dive Z</button>
            </td>
          `;
          row.querySelector("[data-ai-lock]").addEventListener("click", async () => {
            showStageError(null);
            try {
              renderVisionState(await apiPost("/api/vision/lock", { track_id: isLocked ? null : tr.track_id }));
            } catch (err) {
              showStageError(err.message);
            }
          });
          row.querySelector("[data-ai-dive]").addEventListener("click", async (ev) => {
            const b = ev.currentTarget;
            showStageError(null);
            b.disabled = true;
            b.textContent = "Diving…";
            try {
              const res = await apiPost("/api/vision/dive", { track_id: tr.track_id });
              if (res.vision) renderVisionState(res.vision);
            } catch (err) {
              showStageError(err.message);
            } finally {
              b.disabled = false;
              b.textContent = "Dive Z";
            }
          });
          el.aiTargetsTbody.appendChild(row);
        }
      }
    }
  }

  // =========================================================================
  // Live Unified SSE Stream
  // =========================================================================
  function connectEventStream() {
    if (eventSource) {
      eventSource.close();
    }
    eventSource = new EventSource("/api/events");
    eventSource.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        if (typeof data.scan_running === "boolean") {
          if (!latestScanStatus) latestScanStatus = { running: data.scan_running };
          else latestScanStatus.running = data.scan_running;
        }
        if (data.pump) renderPumpState(data.pump);
        if (data.stage) renderStageState(data.stage);
        if (data.vision) renderVisionState(data.vision);
      } catch (err) {
        console.error("Invalid state payload:", err);
      }
    };
    eventSource.onopen = () => {
      // Auto-reattach live MJPEG feed cleanly after any server restart (unless user manually stopped it)
      if (el.cameraModeSelect.value === "server" && !userStoppedCamera) {
        syncServerCameraFeed();
      }
    };
    eventSource.onerror = () => {
      el.connPill.className = "status-pill status-disconnected";
      el.connLabel.textContent = "Reconnecting";
      el.footerStatus.textContent = "Reconnecting";
    };
  }

  // =========================================================================
  // Optical Camera Feed
  // =========================================================================
  function showCameraError(msg) {
    if (!msg) {
      el.cameraErrorBanner.classList.add("hidden");
      el.cameraErrorBanner.textContent = "";
      return;
    }
    el.cameraErrorBanner.textContent = msg;
    el.cameraErrorBanner.classList.remove("hidden");
  }

  function syncViewportAspect(width, height) {
    latestCameraAspect = width > 0 && height > 0 ? `${width} / ${height}` : "16 / 9";
    if (customFeedHeightPx === null) {
      el.viewportAxes.style.aspectRatio = latestCameraAspect;
    }
  }

  function updateCameraChrome(live, resText = "—", fpsText = "—") {
    cameraActive = live;
    el.cameraPlaceholder.classList.toggle("hidden", live);
    el.cameraLamp.className = live ? "ui-lamp lamp-active" : "ui-lamp lamp-idle";
    el.camResVal.textContent = resText;
    el.camFpsVal.textContent = fpsText;
    el.snapshotBtn.disabled = !live;
    if (el.zdivePhotoBtn) el.zdivePhotoBtn.disabled = !live;

    if (live) {
      el.cameraToggleBtn.textContent = "Stop";
      el.cameraToggleBtn.classList.remove("btn-run-sm");
      el.cameraToggleBtn.classList.add("tool-btn-danger");
    } else {
      el.cameraToggleBtn.textContent = "Start";
      el.cameraToggleBtn.classList.remove("tool-btn-danger");
      el.cameraToggleBtn.classList.add("btn-run-sm");
    }
  }

  function sortBrowserDevices(devices) {
    return [...devices].sort((a, b) => {
      const aExt = a.label ? !INTEGRATED_RE.test(a.label) : false;
      const bExt = b.label ? !INTEGRATED_RE.test(b.label) : false;
      return Number(bExt) - Number(aExt);
    });
  }

  async function loadCameras() {
    const mode = el.cameraModeSelect.value;
    const prevValue = el.cameraSelect.value;

    if (mode === "server") {
      try {
        const res = await fetch("/api/cameras");
        const data = await res.json();
        const cams = data.cameras || [];
        el.cameraSelect.innerHTML = "";

        if (cams.length === 0) {
          el.cameraSelect.innerHTML = `<option value="">None</option>`;
        } else {
          for (const c of cams) {
            const opt = document.createElement("option");
            opt.value = String(c.index);
            opt.textContent = `${c.name} (#${c.index})`;
            el.cameraSelect.appendChild(opt);
          }
          if (prevValue && Array.from(el.cameraSelect.options).some((o) => o.value === prevValue)) {
            el.cameraSelect.value = prevValue;
          }
        }
      } catch (err) {
        console.error("Failed to list server cameras:", err);
      }
      return;
    }

    let videoDevices = [];
    if (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) {
      try {
        const all = await navigator.mediaDevices.enumerateDevices();
        videoDevices = sortBrowserDevices(all.filter((d) => d.kind === "videoinput"));
      } catch (err) {
        console.error("enumerateDevices error:", err);
      }
    }

    el.cameraSelect.innerHTML = "";
    const hasLabels = videoDevices.some((d) => d.label && d.label.trim().length > 0);

    if (videoDevices.length === 0) {
      el.cameraSelect.innerHTML = `<option value="">Auto USB</option>`;
      return;
    }

    if (!hasLabels) {
      const autoOpt = document.createElement("option");
      autoOpt.value = "";
      autoOpt.textContent = "Auto USB";
      el.cameraSelect.appendChild(autoOpt);
    }

    videoDevices.forEach((d, i) => {
      const opt = document.createElement("option");
      opt.value = d.deviceId;
      opt.textContent = d.label || `Camera ${i + 1}`;
      el.cameraSelect.appendChild(opt);
    });

    if (prevValue && Array.from(el.cameraSelect.options).some((o) => o.value === prevValue)) {
      el.cameraSelect.value = prevValue;
    }
  }

  function startBrowserFpsMonitor() {
    browserFrameTimes = [];
    if (typeof el.cameraVideo.requestVideoFrameCallback === "function") {
      const onFrame = (now) => {
        if (!cameraActive || activeMode !== "browser") return;
        browserFrameTimes.push(now);
        while (browserFrameTimes.length > 24) browserFrameTimes.shift();
        if (browserFrameTimes.length >= 2) {
          const dt = (browserFrameTimes[browserFrameTimes.length - 1] - browserFrameTimes[0]) / 1000;
          if (dt > 0.15) {
            const fps = (browserFrameTimes.length - 1) / dt;
            el.camFpsVal.textContent = `${fps.toFixed(1)} fps`;
          }
        }
        if (el.cameraVideo.videoWidth && el.cameraVideo.videoHeight) {
          el.camResVal.textContent = `${el.cameraVideo.videoWidth}×${el.cameraVideo.videoHeight}`;
          syncViewportAspect(el.cameraVideo.videoWidth, el.cameraVideo.videoHeight);
        }
        browserFpsHandle = el.cameraVideo.requestVideoFrameCallback(onFrame);
      };
      browserFpsHandle = el.cameraVideo.requestVideoFrameCallback(onFrame);
    }
  }

  async function startBrowserCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Camera API unavailable in this view.");
    }

    let targetDeviceId = el.cameraSelect.value || null;
    const buildConstraints = (deviceId) => ({
      audio: false,
      video: deviceId
        ? { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } }
        : { width: { ideal: 1920 }, height: { ideal: 1080 } },
    });

    let stream = await navigator.mediaDevices.getUserMedia(buildConstraints(targetDeviceId));

    const devices = sortBrowserDevices(
      (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput")
    );

    if (!targetDeviceId && devices.length > 1) {
      const preferred = devices.find((d) => d.label && !INTEGRATED_RE.test(d.label));
      const activeTrack = stream.getVideoTracks()[0];
      const activeDeviceId = activeTrack?.getSettings?.().deviceId;
      if (preferred && preferred.deviceId && preferred.deviceId !== activeDeviceId) {
        stream.getTracks().forEach((t) => t.stop());
        stream = await navigator.mediaDevices.getUserMedia(buildConstraints(preferred.deviceId));
      }
    }

    browserStream = stream;
    activeMode = "browser";

    const track = stream.getVideoTracks()[0];
    const settings = track.getSettings ? track.getSettings() : {};

    await loadCameras();
    if (settings.deviceId) {
      el.cameraSelect.value = settings.deviceId;
    }

    el.cameraMjpeg.classList.add("hidden");
    el.cameraMjpeg.removeAttribute("src");

    el.cameraVideo.srcObject = stream;
    el.cameraVideo.classList.remove("hidden");
    await el.cameraVideo.play();

    const w = el.cameraVideo.videoWidth || settings.width || 0;
    const h = el.cameraVideo.videoHeight || settings.height || 0;
    syncViewportAspect(w, h);
    const resText = w && h ? `${w}×${h}` : "—";
    const fpsText = settings.frameRate ? `${Number(settings.frameRate).toFixed(1)} fps` : "—";

    updateCameraChrome(true, resText, fpsText);
    startBrowserFpsMonitor();

    track.addEventListener("ended", () => {
      if (activeMode === "browser") {
        stopCamera();
        showCameraError("Camera disconnected.");
      }
    });
  }

  let userStoppedCamera = false;

  function attachServerStream(status) {
    activeMode = "server";
    el.cameraVideo.classList.add("hidden");
    el.cameraVideo.srcObject = null;

    if (currentView === "home" || currentView === "watch") {
      el.cameraMjpeg.src = `/api/camera/stream?t=${Date.now()}`;
    } else {
      el.cameraMjpeg.removeAttribute("src");
    }
    el.cameraMjpeg.classList.remove("hidden");

    syncViewportAspect(status.width, status.height);
    const resText = status.width && status.height ? `${status.width}×${status.height}` : "—";
    const fpsText = status.fps ? `${status.fps.toFixed(1)} fps` : "—";
    updateCameraChrome(true, resText, fpsText);

    if (serverStatusPoll) clearInterval(serverStatusPoll);
    serverStatusPoll = setInterval(async () => {
      if (activeMode !== "server") return;
      try {
        const res = await fetch("/api/camera/status");
        const st = await res.json();
        if (!st.streaming) {
          if (cameraActive) {
            updateCameraChrome(false);
            if (st.last_error) showCameraError(st.last_error);
          }
          return;
        }
        if (!cameraActive && !userStoppedCamera) {
          attachServerStream(st);
          return;
        }
        if (st.width && st.height) {
          el.camResVal.textContent = `${st.width}×${st.height}`;
          syncViewportAspect(st.width, st.height);
        }
        if (st.fps) el.camFpsVal.textContent = `${st.fps.toFixed(1)} fps`;
      } catch (err) {
        // Server restarting — stay quiet and reattach on next successful poll/SSE open
      }
    }, 1000);
  }

  async function syncServerCameraFeed() {
    try {
      const res = await fetch("/api/camera/status");
      const st = await res.json();
      if (st.streaming) {
        attachServerStream(st);
      }
    } catch (_err) {
      // Ignore transient boot fetch
    }
  }

  async function startServerCamera() {
    userStoppedCamera = false;
    const idxVal = el.cameraSelect.value;
    const payload = {
      index: idxVal === "" ? null : parseInt(idxVal, 10),
      width: 1920,
      height: 1080,
    };

    const status = await apiPost("/api/camera/start", payload);
    attachServerStream(status);
  }

  async function startCamera() {
    const token = ++cameraOpToken;
    showCameraError(null);
    const mode = el.cameraModeSelect.value;
    el.cameraToggleBtn.disabled = true;

    try {
      if (mode === "browser") {
        await startBrowserCamera();
      } else {
        await startServerCamera();
      }
      if (token !== cameraOpToken) return;
    } catch (err) {
      if (token !== cameraOpToken) return;
      await stopCamera(false);
      showCameraError(err.message || "Unable to start camera.");
    } finally {
      if (token === cameraOpToken) {
        el.cameraToggleBtn.disabled = false;
      }
    }
  }

  async function stopCamera(bumpToken = true) {
    if (bumpToken) cameraOpToken++;
    if (browserFpsHandle && typeof el.cameraVideo.cancelVideoFrameCallback === "function") {
      try {
        el.cameraVideo.cancelVideoFrameCallback(browserFpsHandle);
      } catch (_) {}
      browserFpsHandle = null;
    }
    if (serverStatusPoll) {
      clearInterval(serverStatusPoll);
      serverStatusPoll = null;
    }
    if (browserStream) {
      browserStream.getTracks().forEach((t) => t.stop());
      browserStream = null;
    }
    el.cameraVideo.srcObject = null;
    el.cameraVideo.classList.add("hidden");

    if (activeMode === "server") {
      try {
        await apiPost("/api/camera/stop");
      } catch (_) {}
    }
    el.cameraMjpeg.removeAttribute("src");
    el.cameraMjpeg.classList.add("hidden");

    activeMode = null;
    syncViewportAspect(0, 0);
    updateCameraChrome(false, "—", "—");
  }

  function saveSnapshot() {
    if (!cameraActive) return;
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);

    if (activeMode === "server") {
      const a = document.createElement("a");
      a.href = `/api/camera/snapshot?t=${Date.now()}`;
      a.download = `microscope_${stamp}.jpg`;
      a.click();
      return;
    }

    if (activeMode === "browser" && el.cameraVideo.videoWidth > 0) {
      const canvas = document.createElement("canvas");
      canvas.width = el.cameraVideo.videoWidth;
      canvas.height = el.cameraVideo.videoHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(el.cameraVideo, 0, 0, canvas.width, canvas.height);
      const a = document.createElement("a");
      a.href = canvas.toDataURL("image/png");
      a.download = `microscope_${stamp}.png`;
      a.click();
    }
  }

  // =========================================================================
  // Event Listeners
  // =========================================================================
  // Top ribbon workspace tabs
  el.ribbonTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      switchWorkspaceView(tab.dataset.view || "home");
    });
  });

  // WATCH mode compact controls (Take Control, E-Stop, collapsible Command Log drawer)
  if (el.watchLogToggleBtn) {
    el.watchLogToggleBtn.addEventListener("click", () => {
      setWatchLogOpen(!watchLogOpen);
    });
  }
  if (el.watchLogCloseBtn) {
    el.watchLogCloseBtn.addEventListener("click", () => {
      setWatchLogOpen(false);
    });
  }
  if (el.watchTakeoverBtn) {
    el.watchTakeoverBtn.addEventListener("click", () => takeManualControl());
  }
  if (el.watchEstopBtn) {
    el.watchEstopBtn.addEventListener("click", async () => {
      stopAllHoldJogs();
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/stop", { release_torque: true }));
      } catch (err) {
        showStageError(err.message);
      }
    });
  }

  // CONTROL mode resizable Optical Feed: draggable vertical splitter + Expand Feed preset
  if (el.feedSplitter) {
    let draggingCol = false;
    el.feedSplitter.addEventListener("pointerdown", (evt) => {
      if (evt.button !== 0 || currentView !== "home") return;
      evt.preventDefault();
      draggingCol = true;
      el.feedSplitter.classList.add("is-dragging");
      document.body.classList.add("is-resizing-col");
      try { el.feedSplitter.setPointerCapture(evt.pointerId); } catch (_) {}
    });
    el.feedSplitter.addEventListener("pointermove", (evt) => {
      if (!draggingCol) return;
      const wsRect = el.workspace.getBoundingClientRect();
      const targetSidebar = wsRect.right - evt.clientX - 6;
      applySidebarWidth(targetSidebar, false);
    });
    const endColDrag = () => {
      if (!draggingCol) return;
      draggingCol = false;
      el.feedSplitter.classList.remove("is-dragging");
      document.body.classList.remove("is-resizing-col");
      localStorage.setItem(STORAGE_KEY_SIDEBAR_W, String(sidebarWidthPx));
    };
    el.feedSplitter.addEventListener("pointerup", endColDrag);
    el.feedSplitter.addEventListener("pointercancel", endColDrag);
    el.feedSplitter.addEventListener("dblclick", () => {
      applySidebarWidth(SIDEBAR_DEFAULT_PX, true);
    });
  }

  if (el.feedExpandBtn) {
    el.feedExpandBtn.addEventListener("click", () => {
      if (sidebarWidthPx <= SIDEBAR_MIN_PX + 12) {
        const restore = prevSidebarWidthPx > SIDEBAR_MIN_PX + 20 ? prevSidebarWidthPx : SIDEBAR_DEFAULT_PX;
        applySidebarWidth(restore, true);
      } else {
        prevSidebarWidthPx = sidebarWidthPx;
        applySidebarWidth(SIDEBAR_MIN_PX, true);
      }
    });
  }

  // CONTROL mode resizable Optical Feed height handle (drag height, dblclick resets auto aspect)
  if (el.feedHeightSplitter && el.viewportAxes) {
    let draggingRow = false;
    let dragStartY = 0;
    let dragStartH = 0;
    el.feedHeightSplitter.addEventListener("pointerdown", (evt) => {
      if (evt.button !== 0 || currentView !== "home") return;
      evt.preventDefault();
      draggingRow = true;
      dragStartY = evt.clientY;
      dragStartH = el.viewportAxes.getBoundingClientRect().height;
      el.feedHeightSplitter.classList.add("is-dragging");
      document.body.classList.add("is-resizing-row");
      try { el.feedHeightSplitter.setPointerCapture(evt.pointerId); } catch (_) {}
    });
    el.feedHeightSplitter.addEventListener("pointermove", (evt) => {
      if (!draggingRow) return;
      applyFeedHeight(dragStartH + (evt.clientY - dragStartY), false);
    });
    const endRowDrag = () => {
      if (!draggingRow) return;
      draggingRow = false;
      el.feedHeightSplitter.classList.remove("is-dragging");
      document.body.classList.remove("is-resizing-row");
      if (customFeedHeightPx !== null) {
        localStorage.setItem(STORAGE_KEY_FEED_H, String(customFeedHeightPx));
      }
    };
    el.feedHeightSplitter.addEventListener("pointerup", endRowDrag);
    el.feedHeightSplitter.addEventListener("pointercancel", endRowDrag);
    el.feedHeightSplitter.addEventListener("dblclick", () => {
      applyFeedHeight(null, true);
    });
  }

  window.addEventListener("resize", () => {
    if (currentView === "home") {
      applySidebarWidth(sidebarWidthPx, false);
    }
  });

  // Stage internal dock tabs (Control | Tracker | Homing | ID Setup)
  el.stageTabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.stageTab;
      el.stageTabButtons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      el.stageTabControl.classList.toggle("hidden", target !== "control");
      el.stageTabTracker.classList.toggle("hidden", target !== "tracker");
      el.stageTabHoming.classList.toggle("hidden", target !== "homing");
      el.stageTabSetup.classList.toggle("hidden", target !== "setup");
      if (target === "tracker") loadEncounters();
    });
  });

  // Vision / Autonomy listeners
  el.visionApplyBtn.addEventListener("click", async () => {
    showVisionError(null);
    const mode = el.visionModeSelect.value;
    try {
      // Auto-start Server (OpenCV) camera if enabling vision while camera isn't streaming server-side
      if (mode !== "off" && activeMode !== "server") {
        el.cameraModeSelect.value = "server";
        localStorage.setItem(STORAGE_KEY_CAM_MODE, "server");
        if (cameraActive) await stopCamera();
        await loadCameras();
        await startCamera();
      }
      renderVisionState(
        await apiPost("/api/vision/mode", {
          mode,
          auto_record: el.visionAutorec.checked,
          z_chase_enabled: el.visionZchase.checked,
          overlay_enabled: el.visionHud.checked,
        })
      );
    } catch (err) {
      showVisionError(err.message);
    }
  });

  el.visionObjSelect.addEventListener("change", async () => {
    showVisionError(null);
    showStageError(null);
    try {
      renderStageState(
        await apiPost("/api/stage/objective/switch", {
          objective: el.visionObjSelect.value,
          approach_focus: false,
          apply_parcentric: false,
        })
      );
    } catch (err) {
      showVisionError(err.message);
    }
  });

  // Objective selector chips, safe swap retract, focus approach & Homing envelope buttons
  el.objChips.forEach((chip) => {
    chip.addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(
          await apiPost("/api/stage/objective/switch", {
            objective: chip.dataset.obj,
            approach_focus: false,
            apply_parcentric: false,
          })
        );
      } catch (err) {
        showStageError(err.message);
      }
    });
  });

  el.objRetractBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/objective/retract-swap", {}));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.objApproachBtn.addEventListener("click", async () => {
    showStageError(null);
    const objKey = latestStage?.calibration?.active_objective || "10x";
    try {
      renderStageState(
        await apiPost("/api/stage/objective/switch", {
          objective: objKey,
          approach_focus: true,
          apply_parcentric: false,
        })
      );
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.homingZsignSelect.addEventListener("change", async () => {
    showStageError(null);
    try {
      renderStageState(
        await apiPost("/api/stage/objective/z-sign", { sign: parseInt(el.homingZsignSelect.value, 10) })
      );
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.homingMemFocusBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/objective/memorize-focus", { include_parcentric_xy: false }));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.homingMemFocusXyBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/objective/memorize-focus", { include_parcentric_xy: true }));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.homingZfloorBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/z-bound", { bound: "floor" }));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.homingZceilBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/z-bound", { bound: "ceiling" }));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.homingSwapzBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/objective/set-swap-height", {}));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.crashGuardToggle.addEventListener("change", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/crash-guard", { enabled: el.crashGuardToggle.checked }));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.homingXyBoundBtns.forEach((btn) => {
    btn.addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/objective/xy-bound", { bound: btn.dataset.xyBound }));
      } catch (err) {
        showStageError(err.message);
      }
    });
  });

  el.visionUnlockBtn.addEventListener("click", async () => {
    showVisionError(null);
    try {
      renderVisionState(await apiPost("/api/vision/lock", { track_id: null }));
    } catch (err) {
      showVisionError(err.message);
    }
  });

  el.calZfloorBtn.addEventListener("click", async () => {
    showVisionError(null);
    try {
      renderStageState(await apiPost("/api/stage/z-bound", { bound: "floor" }));
    } catch (err) {
      showVisionError(err.message);
    }
  });

  el.calZceilBtn.addEventListener("click", async () => {
    showVisionError(null);
    try {
      renderStageState(await apiPost("/api/stage/z-bound", { bound: "ceiling" }));
    } catch (err) {
      showVisionError(err.message);
    }
  });

  el.calXyBtn.addEventListener("click", async () => {
    showVisionError(null);
    el.calXyBtn.disabled = true;
    el.calXyBtn.textContent = "Calibrating…";
    try {
      await apiPost("/api/vision/calibrate-xy", { test_step_deg: 4.0 });
    } catch (err) {
      showVisionError(err.message);
    } finally {
      el.calXyBtn.textContent = "Auto-Cal XY";
      el.calXyBtn.disabled = !(latestStage?.online_count > 0);
    }
  });

  el.encountersRefreshBtn.addEventListener("click", () => loadEncounters());
  if (el.openClipsTabBtn) {
    el.openClipsTabBtn.addEventListener("click", () => switchWorkspaceView("clips"));
  }

  // Built-in Clip Viewer controls
  if (el.clipRefreshBtn) {
    el.clipRefreshBtn.addEventListener("click", () => loadEncounters(selectedClipId));
  }
  if (el.clipRegradeBtn) {
    el.clipRegradeBtn.addEventListener("click", async () => {
      el.clipRegradeBtn.disabled = true;
      el.clipRegradeBtn.textContent = "Grading…";
      try {
        const res = await apiPost("/api/encounters/regrade", {});
        await loadEncounters(selectedClipId);
        const n = Number(res?.regraded_count || 0);
        el.clipRegradeBtn.textContent = `Graded ${n}!`;
        setTimeout(() => { el.clipRegradeBtn.textContent = "Re-Grade"; }, 1800);
      } catch (err) {
        console.error("Re-grade failed:", err);
        el.clipRegradeBtn.textContent = "Re-Grade";
      } finally {
        el.clipRegradeBtn.disabled = false;
      }
    });
  }
  if (el.clipRevealBtn) {
    el.clipRevealBtn.addEventListener("click", async () => {
      if (!selectedClipId) return;
      el.clipRevealBtn.disabled = true;
      try {
        await apiPost(`/api/encounters/${encodeURIComponent(selectedClipId)}/reveal`, {});
      } catch (err) {
        console.error("Reveal folder failed:", err);
      } finally {
        el.clipRevealBtn.disabled = !selectedClipId;
      }
    });
  }
  if (el.clipPrevBtn) {
    el.clipPrevBtn.addEventListener("click", () => stepSelectedClip(-1));
  }
  if (el.clipNextBtn) {
    el.clipNextBtn.addEventListener("click", () => stepSelectedClip(1));
  }
  if (el.clipLoopToggle && el.clipVideo) {
    el.clipLoopToggle.addEventListener("change", () => {
      el.clipVideo.loop = Boolean(el.clipLoopToggle.checked);
    });
  }
  el.clipSpeedBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      clipPlaybackRate = parseFloat(btn.dataset.speed || "1") || 1.0;
      el.clipSpeedBtns.forEach((b) => b.classList.toggle("active", b === btn));
      if (el.clipVideo) el.clipVideo.playbackRate = clipPlaybackRate;
    });
  });
  el.clipFilterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      clipFilter = btn.dataset.filter || "all";
      el.clipFilterBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderClipLibrary();
      const list = getFilteredEncounters();
      if (list.length && !list.some((e) => e.id === selectedClipId)) {
        selectClip(list[0].id, false);
      } else if (!list.length) {
        clearClipPlayer();
      }
    });
  });
  if (el.clipSortSelect) {
    el.clipSortSelect.addEventListener("change", () => {
      clipSort = el.clipSortSelect.value || "newest";
      renderClipLibrary();
    });
  }
  if (el.clipStarBtn) {
    el.clipStarBtn.addEventListener("click", async () => {
      if (!selectedClipId) return;
      const cur = allEncounters.find((e) => e.id === selectedClipId);
      if (!cur) return;
      try {
        const updated = await apiPost(`/api/encounters/${encodeURIComponent(selectedClipId)}/star`, {
          starred: !cur.starred,
        });
        const idx = allEncounters.findIndex((e) => e.id === updated.id);
        if (idx >= 0) allEncounters[idx] = updated;
        el.clipStarBtn.classList.toggle("starred", Boolean(updated.starred));
        el.clipStarBtn.innerHTML = updated.starred ? "&#9733; Starred" : "&#9734; Star";
        renderClipLibrary();
      } catch (err) {
        console.error("Star toggle failed:", err);
      }
    });
  }
  if (el.clipSaveNoteBtn) {
    el.clipSaveNoteBtn.addEventListener("click", async () => {
      if (!selectedClipId) return;
      el.clipSaveNoteBtn.disabled = true;
      try {
        const updated = await apiPost(`/api/encounters/${encodeURIComponent(selectedClipId)}/annotate`, {
          taxon_label: (el.clipTaxonInput?.value || "").trim() || "Unclassified",
          agent_notes: (el.clipNotesInput?.value || "").trim(),
        });
        const idx = allEncounters.findIndex((e) => e.id === updated.id);
        if (idx >= 0) allEncounters[idx] = updated;
        renderClipLibrary();
        el.clipSaveNoteBtn.textContent = "Saved!";
        setTimeout(() => { el.clipSaveNoteBtn.textContent = "Save Label"; }, 1100);
      } catch (err) {
        console.error("Save annotation failed:", err);
      } finally {
        el.clipSaveNoteBtn.disabled = false;
      }
    });
  }
  if (el.clipStabilizeBtn) {
    el.clipStabilizeBtn.addEventListener("click", async () => {
      if (!selectedClipId) return;
      const targetId = selectedClipId;
      el.clipStabilizeBtn.disabled = true;
      el.clipStabilizeBtn.textContent = "Stabilizing...";
      try {
        const res = await apiPost(`/api/encounters/${encodeURIComponent(targetId)}/stabilize`, {});
        const updated = res?.encounter;
        if (updated) {
          const idx = allEncounters.findIndex((e) => e.id === updated.id);
          if (idx >= 0) allEncounters[idx] = updated;
          if (selectedClipId === updated.id) {
            selectClip(updated.id, true);
          } else {
            renderClipLibrary();
          }
        }
      } catch (err) {
        console.error("Stabilize failed:", err);
        el.clipStabilizeBtn.textContent = "Stabilize";
        el.clipStabilizeBtn.disabled = false;
      }
    });
  }
  if (el.clipDeleteBtn) {
    el.clipDeleteBtn.addEventListener("click", async () => {
      if (!selectedClipId) return;
      const toDelete = selectedClipId;
      const listBefore = getFilteredEncounters();
      const idxBefore = listBefore.findIndex((e) => e.id === toDelete);
      const nextCand = listBefore[idxBefore + 1]?.id || listBefore[idxBefore - 1]?.id || null;
      el.clipDeleteBtn.disabled = true;
      try {
        const res = await fetch(`/api/encounters/${encodeURIComponent(toDelete)}`, { method: "DELETE" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        selectedClipId = null;
        await loadEncounters(nextCand);
      } catch (err) {
        console.error("Delete clip failed:", err);
        el.clipDeleteBtn.disabled = false;
      }
    });
  }
  if (el.clipPruneBtn) {
    el.clipPruneBtn.addEventListener("click", async () => {
      const junkCount = allEncounters.filter(
        (e) => !e.starred && (Number(e.duration_s || 0) < 2.5 || Number(e.peak_focus || 0) < 140 || (Number(e.avg_speed_um_s || 0) < 2.0 && Number(e.duration_s || 0) < 6.0))
      ).length;
      if (junkCount === 0) {
        el.clipPruneBtn.textContent = "No Junk!";
        setTimeout(() => { el.clipPruneBtn.textContent = "Prune Junk"; }, 1200);
        return;
      }
      if (!window.confirm(`Delete ${junkCount} unstarred blurry/short clip(s) from disk?`)) return;
      el.clipPruneBtn.disabled = true;
      try {
        await apiPost("/api/encounters/prune", { min_duration_s: 2.5, min_peak_focus: 140.0 });
        await loadEncounters();
      } catch (err) {
        console.error("Prune failed:", err);
      } finally {
        el.clipPruneBtn.disabled = false;
      }
    });
  }
  document.addEventListener("keydown", (ev) => {
    if (!el.workspace?.classList.contains("view-clips")) return;
    const tag = (ev.target?.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      stepSelectedClip(-1);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      stepSelectedClip(1);
    } else if (ev.key === " " && el.clipVideo) {
      ev.preventDefault();
      if (el.clipVideo.paused) el.clipVideo.play().catch(() => {});
      else el.clipVideo.pause();
    }
  });

  // Jog step & speed chips
  el.stepChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      jogStepDeg = parseFloat(chip.dataset.step);
      localStorage.setItem(STORAGE_KEY_JOG_STEP, String(jogStepDeg));
      syncStepChips();
    });
  });

  el.speedChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const grp = chip.dataset.speedGroup;
      const spd = chip.dataset.speed || "normal";
      if (grp === "z") {
        jogSpeedZ = spd;
        localStorage.setItem(STORAGE_KEY_JOG_SPEED_Z, jogSpeedZ);
      } else {
        jogSpeedXY = spd;
        localStorage.setItem(STORAGE_KEY_JOG_SPEED_XY, jogSpeedXY);
      }
      syncStepChips();
    });
  });

  // Stage global controls (connect defaults to auto 1 Mbps + factory 57600 upgrade)
  el.stageConnectBtn.addEventListener("click", async () => {
    showStageError(null);
    const port = el.stagePortSelect.value || null;
    try {
      renderStageState(await apiPost("/api/stage/connect", { port }));
      loadPorts();
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.stageRefreshPortsBtn.addEventListener("click", () => loadPorts());

  el.stageEstopBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/stop", { release_torque: true }));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.stageStopBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/stop", { release_torque: false }));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.stageTorqueOnBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/torque", { enable: true }));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.stageTorqueOffBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/torque", { enable: false }));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.stageHomeAllBtn.addEventListener("click", async () => {
    showStageError(null);
    try {
      renderStageState(await apiPost("/api/stage/home", {}));
    } catch (err) {
      showStageError(err.message);
    }
  });

  el.quickFocusBtn.addEventListener("click", async (evt) => {
    showStageError(null);
    el.quickFocusBtn.disabled = true;
    el.quickFocusBtn.textContent = evt.shiftKey ? "Full Scan…" : "Focusing…";
    try {
      const url = evt.shiftKey ? "/api/vision/quick-focus?full_range=true" : "/api/vision/quick-focus";
      const res = await apiPost(url, {});
      if (res.vision) renderVisionState(res.vision);
    } catch (err) {
      showStageError(err.message);
    } finally {
      el.quickFocusBtn.textContent = "Quick Focus";
      el.quickFocusBtn.disabled = !(latestStage?.online_count > 0);
    }
  });

  if (el.fineFocusBtn) {
    el.fineFocusBtn.addEventListener("click", async () => {
      showStageError(null);
      el.fineFocusBtn.disabled = true;
      el.fineFocusBtn.textContent = "Polishing…";
      try {
        const res = await apiPost("/api/vision/fine-focus", {});
        if (res.vision) renderVisionState(res.vision);
      } catch (err) {
        showStageError(err.message);
      } finally {
        el.fineFocusBtn.textContent = "Fine Focus";
        el.fineFocusBtn.disabled = !(latestStage?.online_count > 0);
      }
    });
  }

  if (el.bioPlaneBtn) {
    el.bioPlaneBtn.addEventListener("click", async () => {
      showStageError(null);
      el.bioPlaneBtn.disabled = true;
      el.bioPlaneBtn.textContent = "Finding Bio…";
      try {
        const res = await apiPost("/api/vision/bio-plane", {});
        if (res.vision) renderVisionState(res.vision);
      } catch (err) {
        showStageError(err.message);
      } finally {
        el.bioPlaneBtn.textContent = "Bio Plane";
        el.bioPlaneBtn.disabled = !(latestStage?.online_count > 0);
      }
    });
  }

  el.nextFocusBtn.addEventListener("click", async () => {
    showStageError(null);
    el.nextFocusBtn.disabled = true;
    try {
      const res = await apiPost("/api/vision/next-focus", {});
      if (res.vision) renderVisionState(res.vision);
    } catch (err) {
      showStageError(err.message);
    } finally {
      el.nextFocusBtn.disabled = !(latestStage?.online_count > 0);
    }
  });

  el.holdFocusBtn.addEventListener("click", async () => {
    showStageError(null);
    const nextEnabled = !Boolean(latestVision?.focus?.hold_enabled);
    try {
      renderVisionState(await apiPost("/api/vision/hold-focus", { enabled: nextEnabled }));
    } catch (err) {
      showStageError(err.message);
    }
  });

  const sharpnessHistory = [];

  function drawSharpnessSparkline() {
    const canvas = el.sharpnessCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (sharpnessHistory.length < 2) return;
    const maxV = Math.max(50, ...sharpnessHistory);
    ctx.strokeStyle = "#3ecf72";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    sharpnessHistory.forEach((val, idx) => {
      const x = (idx / Math.max(1, sharpnessHistory.length - 1)) * (w - 8) + 4;
      const y = h - 5 - (Math.max(0, val) / maxV) * (h - 14);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    // Subtle area fill
    ctx.lineTo(w - 4, h - 4);
    ctx.lineTo(4, h - 4);
    ctx.closePath();
    ctx.fillStyle = "rgba(62, 207, 114, 0.14)";
    ctx.fill();
  }

  async function takeManualControl() {
    try {
      try { await apiPost("/api/scans/abort", {}); } catch (_) {}
      await apiPost("/api/stage/stop", { release_torque: false });
      await apiPost("/api/vision/hold-focus", { enabled: false });
      await apiPost("/api/agent/control", { active: false });
      renderVisionState(await apiPost("/api/vision/mode", { mode: "observe", auto_record: false }));
    } catch (err) {
      showStageError(err.message);
    }
  }

  if (el.aiControlPill) {
    el.aiControlPill.addEventListener("click", takeManualControl);
  }
  if (el.aiTakeoverBtn) {
    el.aiTakeoverBtn.addEventListener("click", takeManualControl);
  }

  // AI Control panel 3-tab switcher (Live & Z-Planes | AI Mission | Targets)
  el.aiTabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.aiTab;
      el.aiTabButtons.forEach((b) => {
        const on = b.dataset.aiTab === target;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      Object.entries(el.aiTabPanes).forEach(([key, pane]) => {
        if (pane) pane.classList.toggle("hidden", key !== target);
      });
      if (target === "live" && latestVision) drawZColumnCanvas(latestVision);
    });
  });

  // Click directly on Z-Column canvas to glide straight to that Z depth!
  if (el.zColumnCanvas) {
    el.zColumnCanvas.addEventListener("click", async (evt) => {
      if (isReadOnlyViewer || !lastZColRange || !latestStage?.connected) return;
      const rect = el.zColumnCanvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      const cx = ((evt.clientX - rect.left) / rect.width) * lastZColRange.w;
      const usable = Math.max(1, lastZColRange.w - lastZColRange.padL - lastZColRange.padR);
      const frac = Math.max(0, Math.min(1, (cx - lastZColRange.padL) / usable));
      const targetZ = lastZColRange.zLo + frac * (lastZColRange.zHi - lastZColRange.zLo);
      showStageError(null);
      try {
        const res = await apiPost("/api/vision/z-jump", { target_z: Number(targetZ.toFixed(1)), polish: false });
        if (res.vision) renderVisionState(res.vision);
      } catch (err) {
        showStageError(err.message);
      }
    });
  }

  if (el.zDiveStepBtn) {
    el.zDiveStepBtn.addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/jog", { axis: "Z", delta_deg: -15.0 }));
      } catch (err) { showStageError(err.message); }
    });
  }
  if (el.zRiseStepBtn) {
    el.zRiseStepBtn.addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/jog", { axis: "Z", delta_deg: 15.0 }));
      } catch (err) { showStageError(err.message); }
    });
  }
  if (el.zDiveOofBtn) {
    el.zDiveOofBtn.addEventListener("click", async () => {
      showStageError(null);
      el.zDiveOofBtn.disabled = true;
      el.zDiveOofBtn.textContent = "Diving…";
      try {
        const res = await apiPost("/api/vision/dive", {});
        if (res.vision) renderVisionState(res.vision);
      } catch (err) {
        showStageError(err.message);
      } finally {
        el.zDiveOofBtn.textContent = "Dive to OOF";
        el.zDiveOofBtn.disabled = false;
      }
    });
  }
  if (el.zPinPlaneBtn) {
    el.zPinPlaneBtn.addEventListener("click", () => {
      const curZ = latestStage?.axes?.find((a) => a.name === "Z")?.position_deg;
      if (typeof curZ !== "number") return;
      const objKey = latestVision?.active_objective || "10x";
      try {
        const allP = JSON.parse(localStorage.getItem("autoscope_pinned_z") || "{}");
        const arr = Array.isArray(allP[objKey]) ? allP[objKey] : [];
        if (arr.some((p) => Math.abs(Number(p.z_deg) - curZ) < 4.0)) return;
        const lbl = arr.length === 0 ? "Plane A" : (arr.length === 1 ? "Plane B" : `Pin ${arr.length + 1}`);
        arr.push({ z_deg: Number(curZ.toFixed(1)), label: lbl });
        allP[objKey] = arr.slice(-4);
        localStorage.setItem("autoscope_pinned_z", JSON.stringify(allP));
        if (latestVision) renderVisionState(latestVision);
      } catch (_) {}
    });
  }
  if (el.zScanLayersBtn) {
    el.zScanLayersBtn.addEventListener("click", async () => {
      showStageError(null);
      el.zScanLayersBtn.disabled = true;
      el.zScanLayersBtn.textContent = "Scanning…";
      try {
        const res = await apiPost("/api/vision/bio-plane", {});
        if (res.vision) renderVisionState(res.vision);
      } catch (err) {
        showStageError(err.message);
      } finally {
        el.zScanLayersBtn.textContent = "Scan Z Layers";
        el.zScanLayersBtn.disabled = false;
      }
    });
  }

  async function pushMissionUpdate(extra = {}) {
    showStageError(null);
    try {
      const payload = {
        target_pref: el.missionTargetSelect?.value || "balanced",
        z_strategy: el.missionZstratSelect?.value || "dive_oof",
        search_pace: el.missionPaceSelect?.value || "balanced",
        min_size_um: Number(el.missionMinsizeSelect?.value || 10),
        auto_record: Boolean(el.missionAutorecChk?.checked),
        z_chase_enabled: Boolean(el.missionZchaseChk?.checked),
        ...extra,
      };
      renderVisionState(await apiPost("/api/vision/mission", payload));
    } catch (err) {
      showStageError(err.message);
    }
  }

  el.missionPresetBtns.forEach((btn) => {
    btn.addEventListener("click", async () => {
      showStageError(null);
      try {
        renderVisionState(await apiPost("/api/vision/mission", { preset: btn.dataset.missionPreset }));
      } catch (err) { showStageError(err.message); }
    });
  });
  [el.missionTargetSelect, el.missionZstratSelect, el.missionPaceSelect, el.missionMinsizeSelect, el.missionAutorecChk, el.missionZchaseChk]
    .filter(Boolean)
    .forEach((ctrl) => ctrl.addEventListener("change", () => pushMissionUpdate()));

  if (el.missionObserveBtn) {
    el.missionObserveBtn.addEventListener("click", () => pushMissionUpdate({ mode: "observe" }));
  }
  if (el.missionTripodBtn) {
    el.missionTripodBtn.addEventListener("click", async () => {
      showStageError(null);
      try {
        renderVisionState(
          await apiPost("/api/vision/mission", {
            preset: "habitat",
            mode: "track_live",
            camp_xy: true,
            z_strategy: "hold_plane",
            auto_record: true,
            z_chase_enabled: false,
            min_size_um: Number(el.missionMinsizeSelect?.value || 18),
          })
        );
      } catch (err) {
        showStageError(err.message);
      }
    });
  }
  if (el.missionTrackBtn) {
    el.missionTrackBtn.addEventListener("click", () => pushMissionUpdate({ mode: "track_live", camp_xy: false }));
  }
  if (el.missionPatrolBtn) {
    el.missionPatrolBtn.addEventListener("click", () => pushMissionUpdate({ mode: "autonomous" }));
  }

  if (el.spotLifeBtn) {
    el.spotLifeBtn.addEventListener("click", async () => {
      showStageError(null);
      const isActive = Boolean(latestVision && latestVision.mode && latestVision.mode !== "off");
      try {
        renderVisionState(
          await apiPost("/api/vision/mode", {
            mode: isActive ? "off" : "observe",
            auto_record: false,
          })
        );
      } catch (err) {
        showStageError(err.message);
      }
    });
  }

  el.stageScanBtn.addEventListener("click", async () => {
    showStageError(null);
    el.stageScanBtn.disabled = true;
    el.stageScanBtn.textContent = "Scanning…";
    try {
      const res = await apiPost("/api/stage/scan", {
        max_id: 20,
        scan_all_bauds: el.stageScanAllBauds.checked,
      });
      renderScanTable(res.found || []);
      if (res.status) renderStageState(res.status);
    } catch (err) {
      showStageError(err.message);
    } finally {
      el.stageScanBtn.textContent = "Scan Bus";
      el.stageScanBtn.disabled = !latestStage?.connected;
    }
  });

  el.assignIdBtn.addEventListener("click", async () => {
    showStageError(null);
    const currentId = parseInt(el.assignCurrentId.value, 10);
    const [axis, newIdStr] = (el.assignAxisSelect.value || "Y:2").split(":");
    const newId = parseInt(newIdStr, 10);
    if (Number.isNaN(currentId) || Number.isNaN(newId)) return;

    el.assignIdBtn.disabled = true;
    try {
      const st = await apiPost("/api/stage/assign-id", {
        current_id: currentId,
        new_id: newId,
        target_axis: axis,
      });
      renderStageState(st);
      // Re-scan to refresh table cleanly
      const scanRes = await apiPost("/api/stage/scan", { max_id: 20, scan_all_bauds: false });
      renderScanTable(scanRes.found || []);
    } catch (err) {
      showStageError(err.message);
    } finally {
      el.assignIdBtn.disabled = !latestStage?.connected;
    }
  });

  // Pump / Relay listeners
  el.secondsInput.addEventListener("input", () => {
    localStorage.setItem(STORAGE_KEY_SECONDS, el.secondsInput.value);
    syncDurationControls();
  });

  el.secondsInput.addEventListener("blur", () => {
    setConfiguredSeconds(getConfiguredSeconds());
  });

  el.decBtn.addEventListener("click", () => {
    const cur = getConfiguredSeconds();
    const step = cur <= 2 ? 0.5 : cur <= 10 ? 1 : 5;
    setConfiguredSeconds(cur - step);
  });

  el.incBtn.addEventListener("click", () => {
    const cur = getConfiguredSeconds();
    const step = cur < 2 ? 0.5 : cur < 10 ? 1 : 5;
    setConfiguredSeconds(cur + step);
  });

  el.presetChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      setConfiguredSeconds(parseFloat(chip.dataset.seconds));
    });
  });

  el.clearBtn.addEventListener("click", async () => {
    const seconds = getConfiguredSeconds();
    setConfiguredSeconds(seconds);
    showError(null);
    try {
      renderPumpState(await apiPost("/api/pump/clear", { seconds }));
    } catch (err) {
      showError(err.message);
    }
  });

  el.stopBtn.addEventListener("click", async () => {
    showError(null);
    try {
      renderPumpState(await apiPost("/api/pump/stop"));
    } catch (err) {
      showError(err.message);
    }
  });

  el.connectBtn.addEventListener("click", async () => {
    showError(null);
    const chosenPort = el.portSelect.value || null;
    try {
      renderPumpState(await apiPost("/api/pump/connect", { port: chosenPort }));
      loadPorts();
    } catch (err) {
      showError(err.message);
    }
  });

  el.refreshPortsBtn.addEventListener("click", () => loadPorts());

  // Camera listeners
  el.cameraModeSelect.addEventListener("change", async () => {
    localStorage.setItem(STORAGE_KEY_CAM_MODE, el.cameraModeSelect.value);
    const wasActive = cameraActive;
    if (wasActive) await stopCamera();
    await loadCameras();
    if (wasActive) await startCamera();
  });

  el.cameraSelect.addEventListener("change", async () => {
    if (cameraActive) {
      await stopCamera();
      await startCamera();
    }
  });

  el.refreshCamerasBtn.addEventListener("click", () => loadCameras());

  el.cameraToggleBtn.addEventListener("click", () => {
    if (cameraActive) {
      userStoppedCamera = true;
      stopCamera();
    } else {
      userStoppedCamera = false;
      startCamera();
    }
  });

  el.cameraMjpeg.addEventListener("error", () => {
    if (activeMode === "server" && !userStoppedCamera) {
      setTimeout(() => {
        if (!userStoppedCamera && el.cameraModeSelect.value === "server") {
          syncServerCameraFeed();
        }
      }, 1200);
    }
  });

  el.placeholderStartBtn.addEventListener("click", () => startCamera());
  el.snapshotBtn.addEventListener("click", () => saveSnapshot());

  async function setHudOverlay(enabled) {
    try {
      renderVisionState(await apiPost("/api/vision/overlay", { enabled: Boolean(enabled) }));
    } catch (err) {
      showVisionError(err.message);
    }
  }

  if (el.hudToggle) {
    el.hudToggle.addEventListener("change", () => setHudOverlay(el.hudToggle.checked));
  }
  if (el.visionHud) {
    el.visionHud.addEventListener("change", () => setHudOverlay(el.visionHud.checked));
  }
  if (el.visionAutorec) {
    el.visionAutorec.addEventListener("change", async () => {
      try {
        const mode = (latestVision && latestVision.mode) || el.visionModeSelect.value || "off";
        renderVisionState(await apiPost("/api/vision/mode", { mode, auto_record: el.visionAutorec.checked }));
      } catch (err) {
        showVisionError(err.message);
      }
    });
  }
  if (el.visionZchase) {
    el.visionZchase.addEventListener("change", async () => {
      try {
        const mode = (latestVision && latestVision.mode) || el.visionModeSelect.value || "off";
        renderVisionState(await apiPost("/api/vision/mode", { mode, z_chase_enabled: el.visionZchase.checked }));
      } catch (err) {
        showVisionError(err.message);
      }
    });
  }

  if (el.enhanceToggle) {
    el.enhanceToggle.addEventListener("change", async () => {
      try {
        renderVisionState(await apiPost("/api/vision/enhance", { enabled: el.enhanceToggle.checked }));
      } catch (err) {
        showVisionError(err.message);
      }
    });
  }
  if (el.lookSelect) {
    el.lookSelect.addEventListener("change", async () => {
      try {
        renderVisionState(await apiPost("/api/vision/optics", { look_mode: el.lookSelect.value }));
      } catch (err) {
        showVisionError(err.message);
      }
    });
  }
  if (el.zoomSelect) {
    el.zoomSelect.addEventListener("change", async () => {
      try {
        renderVisionState(await apiPost("/api/vision/optics", { digital_zoom: el.zoomSelect.value }));
      } catch (err) {
        showVisionError(err.message);
      }
    });
  }

  el.reticleToggle.addEventListener("change", () => {
    el.reticleOverlay.classList.toggle("hidden", !el.reticleToggle.checked);
  });

  // Interactive Drag-to-Box User ROI on Optical Feed (pulls focus on object + lets user label it)
  if (el.viewportAxes && el.roiDragBox) {
    let roiDragging = false;
    let panModeActive = false;
    let spacePanHeld = false;
    let panDragging = false;
    let panStart = null;
    let panLastSent = null;
    let panLastSendMs = 0;
    let panInFlight = false;
    let dragStart = null;
    let dragShift = false;

    function getActiveFeedMedia() {
      return activeMode === "browser" ? el.cameraVideo : el.cameraMjpeg;
    }

    function getDisplayMetrics(rect) {
      const natW = activeMode === "browser"
        ? (el.cameraVideo.videoWidth || 1280)
        : (el.cameraMjpeg.naturalWidth || 1280);
      const natH = activeMode === "browser"
        ? (el.cameraVideo.videoHeight || 720)
        : (el.cameraMjpeg.naturalHeight || 720);
      const scale = Math.min(rect.width / natW, rect.height / natH);
      const dispW = Math.max(1, natW * scale);
      const dispH = Math.max(1, natH * scale);
      const offX = (rect.width - dispW) / 2;
      const offY = (rect.height - dispH) / 2;
      return { natW, natH, dispW, dispH, offX, offY };
    }

    function setFeedGhostOffset(dx, dy) {
      const media = getActiveFeedMedia();
      if (!media) return;
      if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5) {
        media.style.transform = "";
      } else {
        const cx = Math.max(-220, Math.min(220, dx));
        const cy = Math.max(-160, Math.min(160, dy));
        media.style.transform = `translate(${cx.toFixed(1)}px, ${cy.toFixed(1)}px)`;
      }
    }

    function syncPanCursor() {
      const active = panModeActive || spacePanHeld;
      el.viewportAxes.classList.toggle("pan-mode", active);
      el.viewportAxes.classList.toggle("pan-grabbing", panDragging);
      if (el.panModeBtn) {
        el.panModeBtn.classList.toggle("active", panModeActive);
        el.panModeBtn.setAttribute("aria-pressed", panModeActive ? "true" : "false");
      }
    }

    if (el.panModeBtn) {
      el.panModeBtn.addEventListener("click", () => {
        panModeActive = !panModeActive;
        syncPanCursor();
      });
    }

    window.addEventListener("keydown", (evt) => {
      if (evt.code !== "Space" || evt.repeat) return;
      const tag = (document.activeElement?.tagName || "").toUpperCase();
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (!cameraActive || isReadOnlyViewer) return;
      spacePanHeld = true;
      syncPanCursor();
    });
    window.addEventListener("keyup", (evt) => {
      if (evt.code !== "Space") return;
      spacePanHeld = false;
      syncPanCursor();
    });
    window.addEventListener("blur", () => {
      spacePanHeld = false;
      syncPanCursor();
    });

    async function sendPanDelta(dxPx, dyPx, dispW, dispH, streamFlag) {
      const dxNorm = dxPx / Math.max(1, dispW);
      const dyNorm = dyPx / Math.max(1, dispH);
      if (Math.hypot(dxPx, dyPx) < 6) return;
      panInFlight = true;
      try {
        await apiPost("/api/vision/pan-px", {
          dx_norm: Number(dxNorm.toFixed(5)),
          dy_norm: Number(dyNorm.toFixed(5)),
          backlash_comp: true,
          stream: Boolean(streamFlag),
        });
      } catch (err) {
        showStageError(err.message);
      } finally {
        panInFlight = false;
      }
    }

    el.viewportAxes.addEventListener("pointerdown", (evt) => {
      if (isReadOnlyViewer || evt.button !== 0 || !cameraActive) return;
      if (evt.target && evt.target.closest("button")) return;
      const rect = el.viewportAxes.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      evt.preventDefault();
      try { el.viewportAxes.setPointerCapture(evt.pointerId); } catch (_) {}

      if (panModeActive || spacePanHeld) {
        panDragging = true;
        panStart = { x: evt.clientX, y: evt.clientY };
        panLastSent = { x: evt.clientX, y: evt.clientY };
        panLastSendMs = performance.now();
        syncPanCursor();
        return;
      }

      roiDragging = true;
      dragShift = evt.shiftKey;
      dragStart = {
        x: Math.max(0, Math.min(rect.width, evt.clientX - rect.left)),
        y: Math.max(0, Math.min(rect.height, evt.clientY - rect.top)),
      };
      el.roiDragBox.style.left = `${dragStart.x}px`;
      el.roiDragBox.style.top = `${dragStart.y}px`;
      el.roiDragBox.style.width = "0px";
      el.roiDragBox.style.height = "0px";
      el.roiDragBox.classList.remove("hidden");
    });

    el.viewportAxes.addEventListener("pointermove", (evt) => {
      if (panDragging && panStart && panLastSent) {
        const dxGhost = evt.clientX - panLastSent.x;
        const dyGhost = evt.clientY - panLastSent.y;
        setFeedGhostOffset(dxGhost, dyGhost);
        const nowMs = performance.now();
        // Continuous Google-Maps streaming pan during long drags (>=85px every ~240ms)
        if (!panInFlight && Math.hypot(dxGhost, dyGhost) >= 85 && (nowMs - panLastSendMs) >= 240) {
          const rect = el.viewportAxes.getBoundingClientRect();
          const { dispW, dispH } = getDisplayMetrics(rect);
          panLastSent = { x: evt.clientX, y: evt.clientY };
          panLastSendMs = nowMs;
          setFeedGhostOffset(0, 0);
          sendPanDelta(dxGhost, dyGhost, dispW, dispH, true);
        }
        return;
      }
      if (!roiDragging || !dragStart) return;
      const rect = el.viewportAxes.getBoundingClientRect();
      const cx = Math.max(0, Math.min(rect.width, evt.clientX - rect.left));
      const cy = Math.max(0, Math.min(rect.height, evt.clientY - rect.top));
      const x0 = Math.min(dragStart.x, cx);
      const y0 = Math.min(dragStart.y, cy);
      el.roiDragBox.style.left = `${x0}px`;
      el.roiDragBox.style.top = `${y0}px`;
      el.roiDragBox.style.width = `${Math.abs(cx - dragStart.x)}px`;
      el.roiDragBox.style.height = `${Math.abs(cy - dragStart.y)}px`;
    });

    async function finishRoiDrag(evt) {
      if (panDragging) {
        panDragging = false;
        const lastP = panLastSent;
        panStart = null;
        panLastSent = null;
        setFeedGhostOffset(0, 0);
        syncPanCursor();
        if (lastP) {
          const rect = el.viewportAxes.getBoundingClientRect();
          const { dispW, dispH } = getDisplayMetrics(rect);
          const dxRem = evt.clientX - lastP.x;
          const dyRem = evt.clientY - lastP.y;
          if (Math.hypot(dxRem, dyRem) >= 6) {
            showStageError(null);
            await sendPanDelta(dxRem, dyRem, dispW, dispH, false);
          }
        }
        return;
      }
      if (!roiDragging || !dragStart) return;
      roiDragging = false;
      el.roiDragBox.classList.add("hidden");
      const rect = el.viewportAxes.getBoundingClientRect();
      const cx = Math.max(0, Math.min(rect.width, evt.clientX - rect.left));
      const cy = Math.max(0, Math.min(rect.height, evt.clientY - rect.top));
      const x0 = Math.min(dragStart.x, cx);
      const y0 = Math.min(dragStart.y, cy);
      const bw = Math.abs(cx - dragStart.x);
      const bh = Math.abs(cy - dragStart.y);
      dragStart = null;

      // Map CSS viewport point/box -> exact live frame coordinates (accounting for object-fit: contain letterboxing)
      const { natW, natH, dispW, dispH, offX, offY } = getDisplayMetrics(rect);

      // Single Click (not a box drag!) -> select clicked detection box, pull Z focus & track XYZ!
      // (Hold Shift+Click to lock & focus Z only without enabling live XY tracking)
      if (bw < 12 && bh < 12) {
        const pxRel = cx - offX;
        const pyRel = cy - offY;
        if (pxRel < 0 || pyRel < 0 || pxRel > dispW || pyRel > dispH) return;
        const ring = document.createElement("div");
        ring.className = "click-focus-ripple";
        ring.style.left = `${cx}px`;
        ring.style.top = `${cy}px`;
        el.viewportAxes.appendChild(ring);
        setTimeout(() => ring.remove(), 550);
        showStageError(null);
        try {
          const res = await apiPost("/api/vision/click-focus", {
            norm_x: Number((pxRel / dispW).toFixed(5)),
            norm_y: Number((pyRel / dispH).toFixed(5)),
            auto_focus: true,
            track_xy: !dragShift,
          });
          if (res.vision) renderVisionState(res.vision);
        } catch (err) {
          showStageError(err.message);
        }
        return;
      }

      if (bw < 12 || bh < 12) return;
      const rx0 = Math.max(0, Math.min(dispW, x0 - offX));
      const ry0 = Math.max(0, Math.min(dispH, y0 - offY));
      const rx1 = Math.max(0, Math.min(dispW, x0 + bw - offX));
      const ry1 = Math.max(0, Math.min(dispH, y0 + bh - offY));
      const rbw = rx1 - rx0;
      const rbh = ry1 - ry0;
      if (rbw < 8 || rbh < 8) return;

      const payload = {
        x: Math.round((rx0 / dispW) * natW),
        y: Math.round((ry0 / dispH) * natH),
        w: Math.round((rbw / dispW) * natW),
        h: Math.round((rbh / dispH) * natH),
        norm_x: Number((rx0 / dispW).toFixed(5)),
        norm_y: Number((ry0 / dispH).toFixed(5)),
        norm_w: Number((rbw / dispW).toFixed(5)),
        norm_h: Number((rbh / dispH).toFixed(5)),
        label: (el.roiLabelInput?.value || "").trim(),
        auto_focus: false,
      };
      showStageError(null);
      try {
        const res = await apiPost("/api/vision/roi", payload);
        if (res.vision) renderVisionState(res.vision);
        if (el.roiLabelInput) el.roiLabelInput.focus();
      } catch (err) {
        showStageError(err.message);
      }
    }

    el.viewportAxes.addEventListener("pointerup", finishRoiDrag);
    el.viewportAxes.addEventListener("contextmenu", async (evt) => {
      if (!latestVision?.user_roi) return;
      evt.preventDefault();
      try {
        const res = await fetch("/api/vision/roi", { method: "DELETE" });
        const data = await res.json();
        if (res.ok) renderVisionState(data);
      } catch (_) {}
    });
    el.viewportAxes.addEventListener("pointercancel", () => {
      roiDragging = false;
      panDragging = false;
      panStart = null;
      panLastSent = null;
      dragStart = null;
      setFeedGhostOffset(0, 0);
      syncPanCursor();
      el.roiDragBox.classList.add("hidden");
    });
  }

  async function saveUserRoiLabel(labelStr) {
    const txt = (labelStr || "").trim();
    if (!txt) return;
    showStageError(null);
    try {
      const res = await apiPost("/api/vision/roi/label", { label: txt });
      if (res.vision) renderVisionState(res.vision);
      if (el.roiLabelInput) el.roiLabelInput.value = "";
    } catch (err) {
      showStageError(err.message);
    }
  }

  if (el.roiSaveLabelBtn) {
    el.roiSaveLabelBtn.addEventListener("click", () => saveUserRoiLabel(el.roiLabelInput.value));
  }
  if (el.roiLabelInput) {
    el.roiLabelInput.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter") {
        evt.preventDefault();
        saveUserRoiLabel(el.roiLabelInput.value);
      }
    });
  }
  el.roiQuickTags.forEach((btn) => {
    btn.addEventListener("click", () => saveUserRoiLabel(btn.dataset.tag));
  });
  if (el.roiFocusBtn) {
    el.roiFocusBtn.addEventListener("click", async () => {
      showStageError(null);
      try {
        const res = await apiPost("/api/vision/roi/focus", {});
        if (res.vision) renderVisionState(res.vision);
      } catch (err) {
        showStageError(err.message);
      }
    });
  }
  if (el.roiClearBtn) {
    el.roiClearBtn.addEventListener("click", async () => {
      showStageError(null);
      try {
        const res = await fetch("/api/vision/roi", { method: "DELETE" });
        const data = await res.json();
        if (res.ok) renderVisionState(data);
      } catch (err) {
        showStageError(err.message);
      }
    });
  }

  // Global keyboard hold-to-jog & Escape E-Stop
  const KEY_TO_JOG = {
    ArrowLeft: ["X", -1],
    ArrowRight: ["X", 1],
    ArrowDown: ["Y", -1],
    ArrowUp: ["Y", 1],
    PageDown: ["Z", -1],
    PageUp: ["Z", 1],
    "[": ["Z", -1],
    "]": ["Z", 1],
  };

  function isTypingTarget(target) {
    if (!target) return false;
    const tag = (target.tagName || "").toUpperCase();
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
  }

  document.addEventListener("keydown", (evt) => {
    if (isReadOnlyViewer) return;
    if (evt.key === "Escape") {
      stopAllHoldJogs();
      el.stopBtn.click();
      if (latestStage?.connected) {
        apiPost("/api/stage/stop", { release_torque: false })
          .then(renderStageState)
          .catch(() => {});
      }
      return;
    }

    const mapping = KEY_TO_JOG[evt.key];
    if (!mapping || currentView === "clips" || currentView === "scan" || isTypingTarget(evt.target) || !latestStage?.connected) return;
    evt.preventDefault();
    if (evt.repeat) return;
    const [axisName, dir] = mapping;
    const dom = axisControlDom[axisName];
    const btn = dom ? (dir < 0 ? dom.jogNeg : dom.jogPos) : null;
    startHoldJog(axisName, dir, effectiveHoldSpeed(axisName, evt), btn);
  });

  document.addEventListener("keyup", (evt) => {
    const mapping = KEY_TO_JOG[evt.key];
    if (!mapping) return;
    const [axisName] = mapping;
    if (activeHoldJogs[axisName]) {
      stopHoldJog(axisName, true);
    }
  });

  window.addEventListener("blur", () => {
    stopAllHoldJogs();
  });

  // Restore saved resizable Optical Feed layout preferences
  const savedSidebarW = parseInt(localStorage.getItem(STORAGE_KEY_SIDEBAR_W) || "", 10);
  if (!Number.isNaN(savedSidebarW) && savedSidebarW >= SIDEBAR_MIN_PX) {
    applySidebarWidth(savedSidebarW, false);
  } else {
    applySidebarWidth(SIDEBAR_DEFAULT_PX, false);
  }
  const savedFeedH = parseInt(localStorage.getItem(STORAGE_KEY_FEED_H) || "", 10);
  if (!Number.isNaN(savedFeedH) && savedFeedH >= FEED_H_MIN_PX) {
    applyFeedHeight(savedFeedH, false);
  }

  // =========================================================================
  // Objective Rotation Clearance Controls (Z Height, Fallback Delta & Min X)
  // =========================================================================
  if (el.clearanceZSaveBtn && el.clearanceZInput) {
    el.clearanceZSaveBtn.addEventListener("click", async () => {
      const val = parseFloat(el.clearanceZInput.value);
      if (Number.isNaN(val)) return;
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/objective/clearance", { z_swap_retract_deg: val }));
      } catch (err) {
        showStageError(err.message);
      }
    });
  }
  if (el.clearanceZAutoBtn) {
    el.clearanceZAutoBtn.addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/objective/clearance", { clear_absolute: true }));
      } catch (err) {
        showStageError(err.message);
      }
    });
  }
  if (el.clearanceXSaveBtn && el.clearanceXInput) {
    el.clearanceXSaveBtn.addEventListener("click", async () => {
      const val = parseFloat(el.clearanceXInput.value);
      if (Number.isNaN(val)) return;
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/objective/clearance", { x_swap_min_deg: val }));
      } catch (err) {
        showStageError(err.message);
      }
    });
  }
  if (el.clearanceXHereBtn) {
    el.clearanceXHereBtn.addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/objective/clearance", { use_current_x: true }));
      } catch (err) {
        showStageError(err.message);
      }
    });
  }
  if (el.clearanceXClearBtn) {
    el.clearanceXClearBtn.addEventListener("click", async () => {
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/objective/clearance", { clear_x_min: true }));
      } catch (err) {
        showStageError(err.message);
      }
    });
  }
  if (el.clearanceDeltaSaveBtn && el.clearanceDeltaInput) {
    el.clearanceDeltaSaveBtn.addEventListener("click", async () => {
      const val = parseFloat(el.clearanceDeltaInput.value);
      if (Number.isNaN(val) || val <= 0) return;
      showStageError(null);
      try {
        renderStageState(await apiPost("/api/stage/objective/clearance", { swap_drop_delta_deg: val }));
      } catch (err) {
        showStageError(err.message);
      }
    });
  }

  // =========================================================================
  // Whole-Slide Autofocused Photogrammetry / Stitched Slide Map
  // =========================================================================
  let allScans = [];
  let selectedScanId = null;
  let scanPollTimer = null;
  let scanGotoArmed = false;
  let scanSpecimens = [];
  let selectedSpecimenId = null;
  let scanPinsVisible = true;
  let mapTransform = { tx: 0, ty: 0, scale: 1 };
  let mapDragging = false;
  let mapDragMoved = false;
  let mapDragStart = { x: 0, y: 0, tx: 0, ty: 0 };

  function showScanError(msg) {
    if (!el.scanErrorBanner) return;
    if (msg) {
      el.scanErrorBanner.textContent = msg;
      el.scanErrorBanner.classList.remove("hidden");
    } else {
      el.scanErrorBanner.textContent = "";
      el.scanErrorBanner.classList.add("hidden");
    }
  }

  function applyMapTransform() {
    if (!el.scanMapStage) return;
    el.scanMapStage.style.transform = `translate(${mapTransform.tx.toFixed(1)}px, ${mapTransform.ty.toFixed(1)}px) scale(${mapTransform.scale.toFixed(4)})`;
    const inv = 1.0 / Math.max(0.03, mapTransform.scale);
    el.scanMapStage.style.setProperty("--map-inv-scale", inv.toFixed(4));
  }

  function zoomToScanNorm(normX, normY) {
    if (!el.scanMapViewport || !el.scanMapImg || !el.scanMapImg.naturalWidth) return;
    const vw = el.scanMapViewport.clientWidth;
    const vh = el.scanMapViewport.clientHeight;
    const iw = el.scanMapImg.naturalWidth;
    const ih = el.scanMapImg.naturalHeight;
    if (!vw || !vh || !iw || !ih) return;
    // Zoom in so ~320 native px (~500 um on full mosaic) fill the viewport cleanly
    const targetSpanPx = Math.max(180, Math.min(iw * 0.16, 420));
    const targetScale = Math.max(0.08, Math.min(4.5, Math.min(vw, vh) / targetSpanPx));
    mapTransform.scale = targetScale;
    mapTransform.tx = vw * 0.5 - normX * iw * targetScale;
    mapTransform.ty = vh * 0.5 - normY * ih * targetScale;
    applyMapTransform();
  }

  async function gotoSpecimenLive(spec) {
    if (!spec || !selectedScanId || isReadOnlyViewer) return;
    if (latestScanStatus?.running) {
      showScanError("Slide scan is currently running — zoomed to specimen on map (wait for scan to finish before moving stage).");
      return;
    }
    showScanError(null);
    try {
      const res = await apiPost(`/api/scans/${encodeURIComponent(selectedScanId)}/goto`, {
        norm_x: spec.norm_x,
        norm_y: spec.norm_y,
        move_z: true,
      });
      if (res.stage) renderStageState(res.stage);
      if (el.footerStatus && res.target) {
        el.footerStatus.textContent = `Looking at ${spec.label} -> X=${res.target.x_deg}°, Y=${res.target.y_deg}°, Z=${res.target.z_deg}°`;
      }
      switchWorkspaceView("home");
    } catch (err) {
      showScanError(err.message);
    }
  }

  function renderScanSpecimenPins() {
    if (!el.scanSpecimenPins) return;
    el.scanSpecimenPins.innerHTML = "";
    el.scanSpecimenPins.classList.toggle("hidden", !scanPinsVisible);
    if (!scanPinsVisible || !scanSpecimens.length) return;
    for (const sp of scanSpecimens) {
      const pin = document.createElement("button");
      pin.type = "button";
      const isActive = sp.id === selectedSpecimenId;
      pin.className = `scan-specimen-pin${sp.source === "map" ? " pin-map" : " pin-clip"}${isActive ? " active" : ""}`;
      pin.style.left = `${(Number(sp.norm_x || 0) * 100).toFixed(3)}%`;
      pin.style.top = `${(Number(sp.norm_y || 0) * 100).toFixed(3)}%`;
      pin.title = `${sp.label}${sp.size_um ? ` (${sp.size_um} µm)` : ""} — click to focus on map`;
      pin.innerHTML = `<span class="pin-dot"></span><span class="pin-tag">${escapeHtml(sp.label)}</span>`;
      pin.addEventListener("pointerdown", (e) => e.stopPropagation());
      pin.addEventListener("click", (e) => {
        e.stopPropagation();
        selectedSpecimenId = sp.id;
        zoomToScanNorm(Number(sp.norm_x), Number(sp.norm_y));
        renderScanSpecimensList();
        renderScanSpecimenPins();
      });
      el.scanSpecimenPins.appendChild(pin);
    }
  }

  function renderScanSpecimensList() {
    if (!el.scanSpecimensList) return;
    if (el.scanSpecimensCount) el.scanSpecimensCount.textContent = String(scanSpecimens.length);
    if (!scanSpecimens.length) {
      el.scanSpecimensList.innerHTML = `<div class="muted-cell" style="padding:10px;text-align:center;">No confirmed IDs on this map yet</div>`;
      return;
    }
    el.scanSpecimensList.innerHTML = "";
    for (const sp of scanSpecimens) {
      const row = document.createElement("div");
      row.className = `scan-specimen-card${sp.id === selectedSpecimenId ? " active" : ""}`;
      const badgeCls = sp.source === "map" ? "spec-badge-map" : "spec-badge-clip";
      const badgeTxt = sp.source === "map" ? "MAP ID" : `Q:${Math.round(Number(sp.quality_score || 0))}`;
      const sizeTxt = Number(sp.size_um || 0) > 0 ? `${Number(sp.size_um).toFixed(0)} µm` : "";
      const liveBtnHtml = !isReadOnlyViewer
        ? `<button type="button" class="ml-btn btn-xs spec-live-btn" title="Drive X, Y, Z stage straight to this organism and open Live View">Look Live</button>`
        : "";
      row.innerHTML = `
        <img class="scan-specimen-thumb" src="${escapeHtml(sp.crop_url || "")}" alt="" loading="lazy" />
        <div class="scan-specimen-body">
          <div class="scan-specimen-top">
            <strong class="scan-specimen-name">${escapeHtml(sp.label)}</strong>
            <span class="spec-badge ${badgeCls}">${escapeHtml(badgeTxt)}</span>
          </div>
          <div class="scan-specimen-sub">
            <span>${escapeHtml(sizeTxt)}${sizeTxt ? " · " : ""}X${Number(sp.x_deg || 0).toFixed(0)}° Y${Number(sp.y_deg || 0).toFixed(0)}°</span>
            ${liveBtnHtml}
          </div>
        </div>
      `;
      row.addEventListener("click", () => {
        selectedSpecimenId = sp.id;
        zoomToScanNorm(Number(sp.norm_x), Number(sp.norm_y));
        renderScanSpecimensList();
        renderScanSpecimenPins();
      });
      const liveBtn = row.querySelector(".spec-live-btn");
      if (liveBtn) {
        liveBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          selectedSpecimenId = sp.id;
          zoomToScanNorm(Number(sp.norm_x), Number(sp.norm_y));
          gotoSpecimenLive(sp);
        });
      }
      el.scanSpecimensList.appendChild(row);
    }
  }

  async function loadScanSpecimens(scanId) {
    scanSpecimens = [];
    selectedSpecimenId = null;
    renderScanSpecimensList();
    renderScanSpecimenPins();
    if (!scanId) return;
    try {
      const res = await fetch(`/api/scans/${encodeURIComponent(scanId)}/specimens`);
      if (!res.ok) return;
      const data = await res.json();
      if (selectedScanId !== scanId) return;
      scanSpecimens = Array.isArray(data.specimens) ? data.specimens : [];
      renderScanSpecimensList();
      renderScanSpecimenPins();
    } catch (_) {}
  }

  if (el.scanPinsToggleBtn) {
    el.scanPinsToggleBtn.addEventListener("click", () => {
      scanPinsVisible = !scanPinsVisible;
      el.scanPinsToggleBtn.textContent = scanPinsVisible ? "IDs: ON" : "IDs: OFF";
      el.scanPinsToggleBtn.classList.toggle("btn-active-pill", scanPinsVisible);
      el.scanPinsToggleBtn.setAttribute("aria-pressed", String(scanPinsVisible));
      renderScanSpecimenPins();
    });
  }

  let scanLookReqToken = 0;

  function fitScanMapToViewport() {
    if (!el.scanMapViewport || !el.scanMapImg) return;
    const vw = el.scanMapViewport.clientWidth;
    const vh = el.scanMapViewport.clientHeight;
    const iw = el.scanMapImg.naturalWidth;
    const ih = el.scanMapImg.naturalHeight;
    if (!vw || !vh || !iw || !ih) return;
    const sc = Math.min((vw - 24) / iw, (vh - 24) / ih, 1.0);
    mapTransform.scale = Math.max(0.03, sc);
    mapTransform.tx = (vw - iw * mapTransform.scale) * 0.5;
    mapTransform.ty = (vh - ih * mapTransform.scale) * 0.5;
    applyMapTransform();
  }

  function setScanGotoArmed(armed) {
    scanGotoArmed = Boolean(armed);
    if (el.scanGotoToggleBtn) {
      el.scanGotoToggleBtn.textContent = scanGotoArmed ? "Click-to-GoTo: ON" : "Click-to-GoTo: OFF";
      el.scanGotoToggleBtn.classList.toggle("btn-active-pill", scanGotoArmed);
      el.scanGotoToggleBtn.setAttribute("aria-pressed", String(scanGotoArmed));
    }
    if (el.scanMapViewport) {
      el.scanMapViewport.classList.toggle("goto-armed", scanGotoArmed);
    }
  }

  function applyScanMapLook(meta, lookMode, refitView = false) {
    if (!meta) return;
    const reqToken = ++scanLookReqToken;
    const rawLook = (lookMode || meta.look_mode || "raw").toLowerCase();
    const look = ["raw", "darkfield", "brightfield", "dic", "rheinberg"].includes(rawLook) ? rawLook : "raw";
    const qLook = encodeURIComponent(look);
    const cacheTag = encodeURIComponent(meta.created_at || "");
    const fullUrl = `/api/scans/${encodeURIComponent(meta.id)}/image?look=${qLook}&t=${cacheTag}`;
    const prevUrl = `/api/scans/${encodeURIComponent(meta.id)}/image?preview=1&look=${qLook}&t=${cacheTag}`;

    el.scanLookPills.forEach((btn) => {
      btn.disabled = false;
      btn.classList.toggle("active", btn.dataset.look === look);
    });
    if (el.scanPostFilterStatus) {
      el.scanPostFilterStatus.textContent = "Loading preview…";
    }
    if (el.scanDownloadLink) {
      el.scanDownloadLink.href = `/api/scans/${encodeURIComponent(meta.id)}/image?look=${qLook}`;
      el.scanDownloadLink.setAttribute("download", `${meta.id}_${look}_full.jpg`);
      el.scanDownloadLink.classList.remove("disabled-link");
    }
    if (el.scanMapImg) {
      const prevNaturalW = el.scanMapImg.naturalWidth || 0;
      const startFullUpgrade = () => {
        const hi = new Image();
        hi.onload = () => {
          if (reqToken !== scanLookReqToken || !el.scanMapImg) return;
          const oldW = el.scanMapImg.naturalWidth || 0;
          const newW = hi.naturalWidth || 0;
          const newH = hi.naturalHeight || 0;
          el.scanMapImg.onload = null;
          el.scanMapImg.src = fullUrl;
          if (oldW > 0 && newW > 0 && oldW !== newW) {
            // Preserve exact visible pan/zoom viewport when swapping 2048px preview -> Full 55+ MP master!
            mapTransform.scale *= oldW / newW;
            applyMapTransform();
          }
          if (el.scanPostFilterStatus) {
            const mp = ((newW * newH) / 1e6).toFixed(1);
            el.scanPostFilterStatus.textContent = `Showing ${look.toUpperCase()} · Full-Res ${newW}×${newH} (${mp} MP)`;
          }
        };
        hi.src = fullUrl;
      };

      el.scanMapImg.onload = () => {
        if (reqToken !== scanLookReqToken) return;
        const curW = el.scanMapImg.naturalWidth || 0;
        if (refitView) {
          fitScanMapToViewport();
        } else if (prevNaturalW > 0 && curW > 0 && prevNaturalW !== curW) {
          mapTransform.scale *= prevNaturalW / curW;
          applyMapTransform();
        }
        if (el.scanPostFilterStatus) {
          el.scanPostFilterStatus.textContent = `Showing ${look.toUpperCase()} · Upgrading to Full-Res (${meta.width_px}×${meta.height_px})…`;
        }
        startFullUpgrade();
      };
      el.scanMapImg.src = prevUrl;
    }
  }

  function selectScan(scanId) {
    const meta = allScans.find((s) => s.id === scanId) || null;
    selectedScanId = meta ? meta.id : null;
    renderScanHistory();
    if (!meta) {
      if (el.scanMapTitle) el.scanMapTitle.textContent = "Interactive High-Res Slide Map";
      if (el.scanMapMeta) el.scanMapMeta.textContent = "—";
      if (el.scanMapStage) el.scanMapStage.classList.add("hidden");
      if (el.scanMapEmpty) el.scanMapEmpty.classList.remove("hidden");
      el.scanLookPills.forEach((btn) => { btn.disabled = true; });
      if (el.scanPostFilterStatus) el.scanPostFilterStatus.textContent = "";
      if (el.scanDownloadLink) {
        el.scanDownloadLink.href = "#";
        el.scanDownloadLink.classList.add("disabled-link");
      }
      if (el.scanDeleteBtn) el.scanDeleteBtn.disabled = true;
      return;
    }

    const mm = Array.isArray(meta.physical_mm) ? `${meta.physical_mm[0]}×${meta.physical_mm[1]} mm` : "";
    const grid = Array.isArray(meta.grid) ? `${meta.grid[0]}×${meta.grid[1]}` : "";
    const qLbl = meta.quality_label ? ` · ${meta.quality_label}` : "";
    if (el.scanMapTitle) el.scanMapTitle.textContent = `${meta.id} (${meta.objective || "?"})${qLbl}`;
    if (el.scanMapMeta) {
      el.scanMapMeta.textContent = `${meta.width_px}×${meta.height_px} (${meta.megapixels} MP) · ${mm} · ${grid} · ${(meta.autofocus_mode || "").toUpperCase()}`;
    }
    if (el.scanDeleteBtn) {
      el.scanDeleteBtn.disabled = Boolean(latestScanStatus?.running && latestScanStatus.active_scan_id === meta.id);
    }
    if (el.scanMapEmpty) el.scanMapEmpty.classList.add("hidden");
    if (el.scanMapStage) el.scanMapStage.classList.remove("hidden");
    const initLook = meta.look_mode || "raw";
    applyScanMapLook(meta, initLook, true);
    loadScanSpecimens(meta.id);
  }

  let lastScanHistorySig = "";

  function renderScanHistory(force = false) {
    if (!el.scanHistoryList) return;
    if (el.scansCountBadge) el.scansCountBadge.textContent = String(allScans.length);
    const sig = `${selectedScanId || ""}|${allScans.map((s) => `${s.id}:${s.quality_label || ""}:${s.blind_verdict || ""}`).join(",")}`;
    if (!force && sig === lastScanHistorySig) return;
    lastScanHistorySig = sig;
    if (!allScans.length) {
      el.scanHistoryList.innerHTML = `<div class="muted-cell" style="padding:14px;text-align:center;">No slide maps captured yet</div>`;
      return;
    }
    el.scanHistoryList.innerHTML = "";
    for (const sc of allScans) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = `scan-item-card${sc.id === selectedScanId ? " active" : ""}`;
      const grid = Array.isArray(sc.grid) ? `${sc.grid[0]}×${sc.grid[1]}` : "";
      const mm = Array.isArray(sc.physical_mm) ? `${sc.physical_mm[0]}×${sc.physical_mm[1]}mm` : "";
      const verdict = String(sc.blind_verdict || "").toUpperCase();
      const qColor = verdict === "PASS" ? "#34d399" : (verdict === "MARGINAL" ? "#fbbf24" : "#f87171");
      const qHtml = sc.quality_label
        ? `<div class="scan-item-sub" style="color:${qColor};font-weight:600;margin-top:2px;">${escapeHtml(sc.quality_label)}</div>`
        : "";
      card.innerHTML = `
        <div class="scan-item-row">
          <img class="scan-item-thumb" src="/api/scans/${encodeURIComponent(sc.id)}/image?preview=1&look=${encodeURIComponent(sc.look_mode === "raw" ? "darkfield" : (sc.look_mode || "darkfield"))}" alt="" loading="lazy" />
          <div class="scan-item-body">
            <div class="scan-item-title">
              <strong>${escapeHtml(sc.id.replace(/^scan_/, ""))}</strong>
              <span class="mono-readout">${escapeHtml(sc.objective || "?")} · ${escapeHtml(sc.megapixels || "?")} MP</span>
            </div>
            <div class="scan-item-sub">
              <span>${escapeHtml(grid)} · ${escapeHtml((sc.autofocus_mode || "").toUpperCase())}</span>
              <span>${escapeHtml(mm)}</span>
            </div>
            ${qHtml}
          </div>
        </div>
      `;
      card.addEventListener("click", () => selectScan(sc.id));
      el.scanHistoryList.appendChild(card);
    }
  }

  function renderScanStatus(st) {
    if (!st) return;
    const prevRunning = Boolean(latestScanStatus?.running);
    latestScanStatus = st;
    allScans = Array.isArray(st.scans) ? st.scans : [];
    if (el.scansCountBadge) el.scansCountBadge.textContent = String(allScans.length);

    const running = Boolean(st.running);
    const stateTxt = st.state || "IDLE";
    if (el.scanStateBadge) {
      el.scanStateBadge.textContent = stateTxt;
      el.scanStateBadge.className = `axis-badge ${
        running ? "badge-homed" : stateTxt === "ERROR" ? "badge-error" : stateTxt === "DONE" ? "badge-restored" : ""
      }`;
    }
    if (el.scanLamp) {
      el.scanLamp.className = `ui-lamp ${
        running ? "lamp-active" : stateTxt === "ERROR" ? "lamp-error" : "lamp-idle"
      }`;
    }
    if (el.scanStartBtn) el.scanStartBtn.disabled = running;
    if (el.scanAbortBtn) el.scanAbortBtn.disabled = !running;

    const pct = Number(st.progress_pct || 0);
    const etaStr = running && st.eta_s > 0 ? ` · ETA ~${Math.round(st.eta_s)}s` : "";
    if (el.scanProgressMsg) el.scanProgressMsg.textContent = (st.message || "Ready to scan") + etaStr;
    if (el.scanProgressPct) el.scanProgressPct.textContent = `${pct.toFixed(0)}%`;
    if (el.scanProgressFill) el.scanProgressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    showScanError(st.last_error);

    renderScanHistory();

    // Auto-select newly completed scan or latest available scan
    if ((prevRunning && !running && st.latest_scan_id) || (!selectedScanId && allScans.length > 0)) {
      selectScan(st.latest_scan_id || allScans[0].id);
    } else if (selectedScanId && !allScans.some((s) => s.id === selectedScanId)) {
      selectScan(allScans[0]?.id || null);
    }

    if (running && !scanPollTimer) {
      scanPollTimer = setInterval(() => loadScanStatus(), 1200);
    } else if (!running && scanPollTimer) {
      clearInterval(scanPollTimer);
      scanPollTimer = null;
    }
  }

  async function loadScanStatus() {
    try {
      const res = await fetch("/api/scans/status");
      if (!res.ok) return;
      renderScanStatus(await res.json());
    } catch (_) {}
  }

  el.scanPresetBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      el.scanPresetBtns.forEach((b) => b.classList.toggle("active", b === btn));
      if (el.scanColsInput) el.scanColsInput.value = btn.dataset.cols || "4";
      if (el.scanRowsInput) el.scanRowsInput.value = btn.dataset.rows || "3";
    });
  });

  if (el.scanStartBtn) {
    el.scanStartBtn.addEventListener("click", async () => {
      showScanError(null);
      const body = {
        cols: Math.max(1, Math.min(24, parseInt(el.scanColsInput?.value || "4", 10) || 4)),
        rows: Math.max(1, Math.min(24, parseInt(el.scanRowsInput?.value || "3", 10) || 3)),
        overlap: parseFloat(el.scanOverlapSelect?.value || "0.22") || 0.22,
        scope: el.scanScopeSelect?.value || "local",
        autofocus_mode: el.scanAfSelect?.value || "fast",
        look_mode: el.scanLookSelect?.value || null,
      };
      try {
        renderScanStatus(await apiPost("/api/scans/start", body));
      } catch (err) {
        showScanError(err.message);
      }
    });
  }

  if (el.scanAbortBtn) {
    el.scanAbortBtn.addEventListener("click", async () => {
      try {
        renderScanStatus(await apiPost("/api/scans/abort", {}));
      } catch (err) {
        showScanError(err.message);
      }
    });
  }

  if (el.scanRefreshBtn) {
    el.scanRefreshBtn.addEventListener("click", () => loadScanStatus());
  }

  el.scanLookPills.forEach((btn) => {
    btn.addEventListener("click", () => {
      const meta = allScans.find((s) => s.id === selectedScanId) || null;
      if (meta && btn.dataset.look) applyScanMapLook(meta, btn.dataset.look, false);
    });
  });

  if (el.scanGotoToggleBtn) {
    el.scanGotoToggleBtn.addEventListener("click", () => setScanGotoArmed(!scanGotoArmed));
  }

  function zoomScanMapBy(factor) {
    if (!el.scanMapViewport || !selectedScanId || !el.scanMapImg || !el.scanMapImg.naturalWidth) return;
    const vw = el.scanMapViewport.clientWidth;
    const vh = el.scanMapViewport.clientHeight;
    const cx = vw * 0.5;
    const cy = vh * 0.5;
    const nextScale = Math.max(0.03, Math.min(8.0, mapTransform.scale * factor));
    const ratio = nextScale / mapTransform.scale;
    mapTransform.tx = cx - (cx - mapTransform.tx) * ratio;
    mapTransform.ty = cy - (cy - mapTransform.ty) * ratio;
    mapTransform.scale = nextScale;
    applyMapTransform();
  }

  if (el.scanZoomResetBtn) {
    el.scanZoomResetBtn.addEventListener("click", () => fitScanMapToViewport());
  }
  if (el.scanZoomInBtn) {
    el.scanZoomInBtn.addEventListener("click", () => zoomScanMapBy(1.38));
  }
  if (el.scanZoomOutBtn) {
    el.scanZoomOutBtn.addEventListener("click", () => zoomScanMapBy(1 / 1.38));
  }
  if (el.scanZoomFitBtn) {
    el.scanZoomFitBtn.addEventListener("click", () => fitScanMapToViewport());
  }

  if (el.viewerFullscreenBtn) {
    el.viewerFullscreenBtn.addEventListener("click", () => {
      const target = el.viewportAxes || el.cameraMjpeg;
      if (!target) return;
      if (document.fullscreenElement) {
        document.exitFullscreen?.().catch(() => {});
      } else if (target.requestFullscreen) {
        target.requestFullscreen().catch(() => {});
      } else if (target.webkitRequestFullscreen) {
        target.webkitRequestFullscreen();
      }
    });
  }

  if (el.scanDeleteBtn) {
    el.scanDeleteBtn.addEventListener("click", async () => {
      if (!selectedScanId) return;
      if (!window.confirm(`Delete slide map ${selectedScanId} from disk?`)) return;
      showScanError(null);
      try {
        const res = await fetch(`/api/scans/${encodeURIComponent(selectedScanId)}`, { method: "DELETE" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        selectedScanId = null;
        await loadScanStatus();
      } catch (err) {
        showScanError(err.message);
      }
    });
  }

  if (el.scanMapViewport) {
    const activeMapPointers = new Map();
    let pinchStartDist = 0;
    let pinchStartScale = 1;
    let pinchStartMid = { x: 0, y: 0 };
    let pinchStartTx = 0;
    let pinchStartTy = 0;

    el.scanMapViewport.addEventListener(
      "wheel",
      (evt) => {
        if (!selectedScanId || !el.scanMapImg || !el.scanMapImg.naturalWidth) return;
        evt.preventDefault();
        const rect = el.scanMapViewport.getBoundingClientRect();
        const mx = evt.clientX - rect.left;
        const my = evt.clientY - rect.top;
        const factor = evt.deltaY < 0 ? 1.18 : 1 / 1.18;
        const nextScale = Math.max(0.03, Math.min(8.0, mapTransform.scale * factor));
        const ratio = nextScale / mapTransform.scale;
        mapTransform.tx = mx - (mx - mapTransform.tx) * ratio;
        mapTransform.ty = my - (my - mapTransform.ty) * ratio;
        mapTransform.scale = nextScale;
        applyMapTransform();
      },
      { passive: false }
    );

    el.scanMapViewport.addEventListener("pointerdown", (evt) => {
      if (!selectedScanId) return;
      if (evt.pointerType === "mouse" && evt.button !== 0) return;
      if (evt.target && evt.target.closest(".scan-map-zoom-fab")) return;
      activeMapPointers.set(evt.pointerId, { x: evt.clientX, y: evt.clientY });
      try {
        el.scanMapViewport.setPointerCapture(evt.pointerId);
      } catch (_) {}

      if (activeMapPointers.size === 1) {
        mapDragging = true;
        mapDragMoved = false;
        mapDragStart = { x: evt.clientX, y: evt.clientY, tx: mapTransform.tx, ty: mapTransform.ty };
      } else if (activeMapPointers.size === 2) {
        mapDragging = false;
        mapDragMoved = true;
        const pts = Array.from(activeMapPointers.values());
        const rect = el.scanMapViewport.getBoundingClientRect();
        pinchStartDist = Math.max(10, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
        pinchStartScale = mapTransform.scale;
        pinchStartMid = {
          x: (pts[0].x + pts[1].x) * 0.5 - rect.left,
          y: (pts[0].y + pts[1].y) * 0.5 - rect.top,
        };
        pinchStartTx = mapTransform.tx;
        pinchStartTy = mapTransform.ty;
      }
    });

    el.scanMapViewport.addEventListener("pointermove", (evt) => {
      if (!activeMapPointers.has(evt.pointerId)) return;
      activeMapPointers.set(evt.pointerId, { x: evt.clientX, y: evt.clientY });

      if (activeMapPointers.size === 2 && pinchStartDist > 0) {
        const pts = Array.from(activeMapPointers.values());
        const rect = el.scanMapViewport.getBoundingClientRect();
        const curDist = Math.max(10, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
        const curMidX = (pts[0].x + pts[1].x) * 0.5 - rect.left;
        const curMidY = (pts[0].y + pts[1].y) * 0.5 - rect.top;
        const nextScale = Math.max(0.03, Math.min(8.0, pinchStartScale * (curDist / pinchStartDist)));
        const ratio = nextScale / pinchStartScale;
        mapTransform.scale = nextScale;
        mapTransform.tx = curMidX - (pinchStartMid.x - pinchStartTx) * ratio;
        mapTransform.ty = curMidY - (pinchStartMid.y - pinchStartTy) * ratio;
        applyMapTransform();
        return;
      }

      if (!mapDragging) return;
      const dx = evt.clientX - mapDragStart.x;
      const dy = evt.clientY - mapDragStart.y;
      if (Math.hypot(dx, dy) > 4) mapDragMoved = true;
      mapTransform.tx = mapDragStart.tx + dx;
      mapTransform.ty = mapDragStart.ty + dy;
      applyMapTransform();
    });

    const releaseMapPointer = async (evt, allowGoto) => {
      activeMapPointers.delete(evt.pointerId);
      try {
        el.scanMapViewport.releasePointerCapture(evt.pointerId);
      } catch (_) {}
      if (activeMapPointers.size === 1) {
        // Transition smoothly from 2-finger pinch back to 1-finger pan
        const [rem] = Array.from(activeMapPointers.values());
        mapDragging = true;
        mapDragMoved = true;
        mapDragStart = { x: rem.x, y: rem.y, tx: mapTransform.tx, ty: mapTransform.ty };
        return;
      }
      if (!mapDragging) return;
      mapDragging = false;
      if (
        allowGoto &&
        !isReadOnlyViewer &&
        !mapDragMoved &&
        scanGotoArmed &&
        selectedScanId &&
        el.scanMapImg &&
        el.scanMapImg.naturalWidth > 0
      ) {
        const rect = el.scanMapViewport.getBoundingClientRect();
        const vx = evt.clientX - rect.left;
        const vy = evt.clientY - rect.top;
        const ix = (vx - mapTransform.tx) / mapTransform.scale;
        const iy = (vy - mapTransform.ty) / mapTransform.scale;
        const normX = ix / el.scanMapImg.naturalWidth;
        const normY = iy / el.scanMapImg.naturalHeight;
        if (normX >= 0 && normX <= 1 && normY >= 0 && normY <= 1) {
          showScanError(null);
          try {
            const res = await apiPost(`/api/scans/${encodeURIComponent(selectedScanId)}/goto`, {
              norm_x: normX,
              norm_y: normY,
              move_z: true,
            });
            if (res.stage) renderStageState(res.stage);
            if (el.footerStatus && res.target) {
              el.footerStatus.textContent = `Slide Map GoTo -> X=${res.target.x_deg}°, Y=${res.target.y_deg}°, Z=${res.target.z_deg}°`;
            }
            setScanGotoArmed(false);
            switchWorkspaceView("home");
          } catch (err) {
            showScanError(err.message);
          }
        }
      }
    };

    el.scanMapViewport.addEventListener("pointerup", (evt) => releaseMapPointer(evt, true));
    el.scanMapViewport.addEventListener("pointercancel", (evt) => releaseMapPointer(evt, false));
  }

  // =========================================================================
  // Z-Dive Lucky-Focus & Motion-Gated EDF Photo Mode
  // =========================================================================
  let allPhotos = [];
  let selectedPhotoId = null;
  let activePhotoVariant = "edf";
  let activePhotoLook = "darkfield";

  function showPhotosError(msg) {
    if (!el.photosErrorBanner) return;
    if (!msg) {
      el.photosErrorBanner.classList.add("hidden");
      el.photosErrorBanner.textContent = "";
      return;
    }
    el.photosErrorBanner.textContent = msg;
    el.photosErrorBanner.classList.remove("hidden");
  }

  function updatePhotoStageImage() {
    const p = allPhotos.find((item) => item.id === selectedPhotoId);
    const has = Boolean(p);
    el.photoVariantPills.forEach((b) => {
      b.disabled = !has;
      b.classList.toggle("active", b.dataset.variant === activePhotoVariant);
    });
    el.photoLookPills.forEach((b) => {
      b.disabled = !has;
      b.classList.toggle("active", b.dataset.look === activePhotoLook);
    });
    if (el.photoDeleteBtn) el.photoDeleteBtn.disabled = !has || isReadOnlyViewer;
    if (!has) {
      if (el.photoViewerImg) {
        el.photoViewerImg.classList.add("hidden");
        el.photoViewerImg.removeAttribute("src");
      }
      if (el.photoViewerEmpty) el.photoViewerEmpty.classList.remove("hidden");
      if (el.photoViewTitle) el.photoViewTitle.textContent = "Z-Dive High-Res Still";
      if (el.photoViewMeta) el.photoViewMeta.textContent = "—";
      if (el.photoDownloadLink) {
        el.photoDownloadLink.href = "#";
        el.photoDownloadLink.classList.add("disabled-link");
      }
      return;
    }
    const url = `/api/photos/${encodeURIComponent(p.id)}/image?variant=${encodeURIComponent(activePhotoVariant)}&look=${encodeURIComponent(activePhotoLook)}`;
    if (el.photoViewerImg) {
      el.photoViewerImg.src = url;
      el.photoViewerImg.classList.remove("hidden");
    }
    if (el.photoViewerEmpty) el.photoViewerEmpty.classList.add("hidden");
    const tsShort = p.created_at ? String(p.created_at).replace("T", " ") : p.id;
    if (el.photoViewTitle) el.photoViewTitle.textContent = p.note ? `${p.note} · ${tsShort}` : `Z-Dive Still · ${tsShort}`;
    if (el.photoViewMeta) {
      el.photoViewMeta.textContent =
        `${p.objective || "10x"} · Z=${p.best_z_deg}° (span ${p.z_span_deg}°, ${p.n_frames} frm) · F4=${p.peak_vollath_f4} · EDF ${p.edf_gain_pct >= 0 ? "+" : ""}${p.edf_gain_pct}%`;
    }
    if (el.photoDownloadLink) {
      el.photoDownloadLink.href = url;
      el.photoDownloadLink.download = `${p.id}_${activePhotoVariant}_${activePhotoLook}.jpg`;
      el.photoDownloadLink.classList.remove("disabled-link");
    }
  }

  function renderPhotosList() {
    if (el.photosCountBadge) el.photosCountBadge.textContent = String(allPhotos.length);
    if (el.photosLibSummary) el.photosLibSummary.textContent = `${allPhotos.length} photo${allPhotos.length === 1 ? "" : "s"}`;
    if (!el.photosHistoryList) return;
    if (!allPhotos.length) {
      el.photosHistoryList.innerHTML = `<div class="muted-cell" style="padding:14px;text-align:center;">No Z-Dive photos captured yet</div>`;
      return;
    }
    el.photosHistoryList.innerHTML = "";
    for (const p of allPhotos) {
      const card = document.createElement("div");
      card.className = `scan-history-card${p.id === selectedPhotoId ? " active" : ""}`;
      const ts = p.created_at ? String(p.created_at).replace("T", " ").slice(5) : p.id;
      const gainStr = p.edf_gain_pct != null ? `EDF ${p.edf_gain_pct >= 0 ? "+" : ""}${p.edf_gain_pct}%` : "";
      card.innerHTML = `
        <div class="scan-card-top">
          <span class="scan-card-title">${p.note || p.id}</span>
          <span class="scan-card-badge">${p.objective || "10x"} · ${p.n_frames || 1}f</span>
        </div>
        <div class="scan-card-sub">${ts} · Z ${p.best_z_deg}° · F4 ${p.peak_vollath_f4} · ${gainStr}</div>
      `;
      card.addEventListener("click", () => {
        selectedPhotoId = p.id;
        activePhotoLook = p.default_look || "darkfield";
        renderPhotosList();
        updatePhotoStageImage();
      });
      el.photosHistoryList.appendChild(card);
    }
  }

  async function loadPhotos(preferId = null) {
    try {
      const res = await fetch("/api/photos?limit=60");
      const data = await res.json();
      allPhotos = data.photos || [];
      if (preferId && allPhotos.some((p) => p.id === preferId)) {
        selectedPhotoId = preferId;
      } else if (!selectedPhotoId || !allPhotos.some((p) => p.id === selectedPhotoId)) {
        selectedPhotoId = allPhotos.length ? allPhotos[0].id : null;
        if (allPhotos.length) activePhotoLook = allPhotos[0].default_look || "darkfield";
      }
      renderPhotosList();
      updatePhotoStageImage();
    } catch (err) {
      showPhotosError(err.message);
    }
  }

  async function triggerZDivePhoto() {
    if (isReadOnlyViewer) return;
    showPhotosError(null);
    const spanDeg = Number(el.photoSpanSelect?.value || 18);
    const note = (el.photoNoteInput?.value || "").trim();
    const lookMode = el.lookSelect?.value || "darkfield";
    const btns = [el.zdivePhotoBtn, el.photosCaptureBtn].filter(Boolean);
    btns.forEach((b) => { b.disabled = true; });
    if (el.zdivePhotoBtn) el.zdivePhotoBtn.textContent = "Diving…";
    if (el.photosCaptureBtn) el.photosCaptureBtn.textContent = "Capturing Z-Dive…";
    try {
      const res = await apiPost("/api/photos/z-dive", {
        span_deg: spanDeg,
        look_mode: lookMode,
        note,
        return_to_best: true,
      });
      if (res.photos) allPhotos = res.photos;
      if (res.photo?.id) {
        selectedPhotoId = res.photo.id;
        activePhotoLook = res.photo.default_look || lookMode;
        activePhotoVariant = "edf";
      }
      if (el.photoNoteInput) el.photoNoteInput.value = "";
      renderPhotosList();
      updatePhotoStageImage();
      if (el.footerStatus && res.photo) {
        el.footerStatus.textContent = `Z-Dive Photo saved (${res.photo.n_frames} frames · Best Z=${res.photo.best_z_deg}° · F4=${res.photo.peak_vollath_f4})`;
      }
    } catch (err) {
      showPhotosError(err.message);
      showCameraError(err.message);
    } finally {
      if (el.zdivePhotoBtn) {
        el.zdivePhotoBtn.textContent = "Z-Dive Photo";
        el.zdivePhotoBtn.disabled = !cameraActive;
      }
      if (el.photosCaptureBtn) {
        el.photosCaptureBtn.textContent = "Capture Z-Dive Photo";
        el.photosCaptureBtn.disabled = false;
      }
    }
  }

  if (el.zdivePhotoBtn) el.zdivePhotoBtn.addEventListener("click", triggerZDivePhoto);
  if (el.photosCaptureBtn) el.photosCaptureBtn.addEventListener("click", triggerZDivePhoto);
  if (el.photosRefreshBtn) el.photosRefreshBtn.addEventListener("click", () => loadPhotos(selectedPhotoId));
  el.photoVariantPills.forEach((btn) => {
    btn.addEventListener("click", () => {
      activePhotoVariant = btn.dataset.variant || "edf";
      updatePhotoStageImage();
    });
  });
  el.photoLookPills.forEach((btn) => {
    btn.addEventListener("click", () => {
      activePhotoLook = btn.dataset.look || "darkfield";
      updatePhotoStageImage();
    });
  });
  if (el.photoDeleteBtn) {
    el.photoDeleteBtn.addEventListener("click", async () => {
      if (!selectedPhotoId || isReadOnlyViewer) return;
      try {
        await apiDelete(`/api/photos/${encodeURIComponent(selectedPhotoId)}`);
        selectedPhotoId = null;
        await loadPhotos();
      } catch (err) {
        showPhotosError(err.message);
      }
    });
  }

  // Initialize (detect LAN View-Only mode before attaching streams & views)
  async function initApp() {
    syncDurationControls();
    syncStepChips();
    const forceViewerParam = new URLSearchParams(window.location.search).get("viewer") === "1";
    try {
      const vmRes = await fetch("/api/viewer/mode");
      if (vmRes.ok) {
        const vm = await vmRes.json();
        isReadOnlyViewer = Boolean(vm.read_only || forceViewerParam);
        if (isReadOnlyViewer) {
          document.body.classList.add("viewer-readonly");
          document.title = "AutoScope Live";
          if (el.readonlyBadge) el.readonlyBadge.classList.remove("hidden");
          const watchTab = el.ribbonTabs.find((t) => t.dataset.view === "watch");
          if (watchTab) watchTab.textContent = "LIVE";
          if (el.reticleOverlay) el.reticleOverlay.classList.add("hidden");
          setScanGotoArmed(false);
          switchWorkspaceView("watch");
        } else if (el.lanSharePill && vm.lan_url && vm.lan_ip && vm.lan_ip !== "127.0.0.1") {
          el.lanSharePill.textContent = `LAN View-Only: ${vm.lan_url}`;
          el.lanSharePill.classList.remove("hidden");
        }
      }
    } catch (_) {
      if (forceViewerParam) {
        isReadOnlyViewer = true;
        document.body.classList.add("viewer-readonly");
        if (el.readonlyBadge) el.readonlyBadge.classList.remove("hidden");
        switchWorkspaceView("watch");
      }
    }

    if (!isReadOnlyViewer) {
      loadPorts();
    }
    loadEncounters();
    loadPhotos();
    loadScanStatus();

    if (isReadOnlyViewer) {
      // Pure read-only stream attach (never POSTs /api/camera/start!)
      const attachReadOnlyCamera = async () => {
        try {
          const res = await fetch("/api/camera/status");
          const st = await res.json();
          if (st.streaming) {
            attachServerStream(st);
            return true;
          }
        } catch (_) {}
        return false;
      };
      if (!(await attachReadOnlyCamera())) {
        const retryTimer = setInterval(async () => {
          if (await attachReadOnlyCamera()) clearInterval(retryTimer);
        }, 3000);
      }
    } else {
      loadCameras().then(async () => {
        if (el.cameraModeSelect.value === "server") {
          try {
            const res = await fetch("/api/camera/status");
            const st = await res.json();
            if (st.streaming) {
              attachServerStream(st);
              return;
            }
          } catch (_) {}
        }
        startCamera();
      });
    }
    connectEventStream();
  }

  initApp();
})();
