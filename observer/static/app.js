(() => {
  const STORAGE_KEY_SECONDS = "observer.slideClearSeconds";
  const STORAGE_KEY_CAM_MODE = "observer.cameraMode";
  const INTEGRATED_RE = /integrated|built-in|facetime|ir camera|studio effects/i;

  const el = {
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

    // Camera elements
    cameraModeSelect: document.getElementById("camera-mode-select"),
    cameraSelect: document.getElementById("camera-select"),
    refreshCamerasBtn: document.getElementById("refresh-cameras-btn"),
    cameraToggleBtn: document.getElementById("camera-toggle-btn"),
    snapshotBtn: document.getElementById("snapshot-btn"),
    cameraLamp: document.getElementById("camera-lamp"),
    cameraStatusText: document.getElementById("camera-status-text"),
    reticleToggle: document.getElementById("reticle-toggle"),
    reticleOverlay: document.getElementById("reticle-overlay"),
    axesTitle: document.getElementById("axes-title"),
    viewportAxes: document.getElementById("viewport-axes"),
    cameraVideo: document.getElementById("camera-video"),
    cameraMjpeg: document.getElementById("camera-mjpeg"),
    cameraPlaceholder: document.getElementById("camera-placeholder"),
    cameraPlaceholderTitle: document.getElementById("camera-placeholder-title"),
    cameraPlaceholderDesc: document.getElementById("camera-placeholder-desc"),
    placeholderStartBtn: document.getElementById("placeholder-start-btn"),
    cameraErrorBanner: document.getElementById("camera-error-banner"),
    camResVal: document.getElementById("cam-res-val"),
    camFpsVal: document.getElementById("cam-fps-val"),
    camSrcVal: document.getElementById("cam-src-val"),
  };

  let latestState = null;
  let eventSource = null;

  // Camera runtime state
  let cameraActive = false;
  let activeMode = null; // "browser" | "server"
  let browserStream = null;
  let serverStatusPoll = null;
  let browserFpsHandle = null;
  let browserFrameTimes = [];
  let cameraOpToken = 0;

  // Restore saved preferences
  const savedSeconds = localStorage.getItem(STORAGE_KEY_SECONDS);
  if (savedSeconds && !Number.isNaN(Number(savedSeconds))) {
    el.secondsInput.value = savedSeconds;
  }
  const savedCamMode = localStorage.getItem(STORAGE_KEY_CAM_MODE);
  if (savedCamMode === "browser" || savedCamMode === "server") {
    el.cameraModeSelect.value = savedCamMode;
  }

  // =========================================================================
  // Fluidics / Relay Controls
  // =========================================================================
  function getConfiguredSeconds() {
    const val = parseFloat(el.secondsInput.value);
    if (Number.isNaN(val)) return 5;
    return Math.min(600, Math.max(0.1, Math.round(val * 10) / 10));
  }

  function setConfiguredSeconds(val) {
    const clamped = Math.min(600, Math.max(0.1, Math.round(val * 10) / 10));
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

    if (!latestState || !latestState.running) {
      el.clearBtnText.textContent = `Clear Slide (${secs.toFixed(1)} s)`;
      el.countdownReadout.textContent = `0.0 s / ${secs.toFixed(1)} s`;
    }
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

  function renderEvents(events) {
    if (!events || events.length === 0) {
      el.eventLog.innerHTML = `<li class="log-empty">&gt;&gt; No relay events yet.</li>`;
      return;
    }
    el.eventLog.innerHTML = "";
    for (const item of events) {
      const li = document.createElement("li");

      const prompt = document.createElement("span");
      prompt.className = "log-prompt";
      prompt.textContent = ">>";

      const ts = document.createElement("span");
      ts.className = "log-ts";
      ts.textContent = `[${item.timestamp}]`;

      const msg = document.createElement("span");
      msg.className = `log-msg-${item.level || "info"}`;
      msg.textContent = item.message;

      li.appendChild(prompt);
      li.appendChild(ts);
      li.appendChild(msg);
      el.eventLog.appendChild(li);
    }
  }

  function renderState(state) {
    latestState = state;
    const secs = getConfiguredSeconds();

    if (state.connected) {
      el.connPill.className = "status-pill status-connected";
      el.connLabel.textContent = `${state.port} · Connected`;
      el.portMeta.textContent = `${state.port} · ${state.baudrate} 8N1`;
      el.footerHardware.textContent = `${state.device_model} · ${state.port} · ${state.baudrate} 8N1`;
      el.connectBtn.textContent = "Reconnect";
    } else {
      el.connPill.className = "status-pill status-disconnected";
      el.connLabel.textContent = "Disconnected";
      el.portMeta.textContent = "Disconnected";
      el.footerHardware.textContent = `${state.device_model} · Disconnected`;
      el.connectBtn.textContent = "Connect";
    }

    const active = Boolean(state.relay_on || state.running);
    el.pumpCard.classList.toggle("is-pumping", active);
    if (el.relayLamp) {
      el.relayLamp.className = active ? "ui-lamp lamp-active" : "ui-lamp lamp-idle";
    }
    if (active) {
      el.relayBadge.className = "relay-state relay-on";
      el.relayBadge.textContent = "RELAY CLOSED · ON";
    } else {
      el.relayBadge.className = "relay-state relay-off";
      el.relayBadge.textContent = "RELAY OPEN · IDLE";
    }

    const lockInputs = Boolean(state.running);
    el.secondsInput.disabled = lockInputs;
    el.decBtn.disabled = lockInputs;
    el.incBtn.disabled = lockInputs;
    el.presetChips.forEach((chip) => {
      chip.disabled = lockInputs;
    });

    if (state.running) {
      const pct = Math.min(100, Math.max(0, state.progress * 100));
      el.progressStatus.textContent = "Pumping — Clearing Slide…";
      el.countdownReadout.textContent = `${state.remaining_s.toFixed(1)} s left (${state.elapsed_s.toFixed(1)} s / ${state.duration_s.toFixed(1)} s)`;
      el.progressFill.style.width = `${pct}%`;

      el.clearBtn.disabled = true;
      el.clearBtn.classList.add("running");
      el.clearBtnText.textContent = `Clearing (${state.remaining_s.toFixed(1)} s)…`;

      el.stopBtn.classList.add("urgent");
      el.stopBtnText.textContent = "Stop Pump (Esc)";

      el.footerStatus.textContent = `Busy — Slide clear active (${state.remaining_s.toFixed(1)} s remaining)`;
    } else {
      el.progressStatus.textContent = state.connected ? "Ready" : "Waiting for USB relay";
      el.countdownReadout.textContent = `0.0 s / ${secs.toFixed(1)} s`;
      el.progressFill.style.width = "0%";

      el.clearBtn.disabled = !state.connected;
      el.clearBtn.classList.remove("running");
      el.clearBtnText.textContent = `Clear Slide (${secs.toFixed(1)} s)`;

      el.stopBtn.classList.remove("urgent");
      el.stopBtnText.textContent = "Stop Pump (Esc)";

      el.footerStatus.textContent = state.connected ? "Ready" : "Disconnected — Connect SH-UR01A relay";
    }

    showError(state.last_error);
    renderEvents(state.events);
  }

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

  async function loadPorts() {
    try {
      const res = await fetch("/api/ports");
      const data = await res.json();
      const currentValue = el.portSelect.value;

      el.portSelect.innerHTML = `<option value="">Auto-detect</option>`;
      for (const p of data.ports || []) {
        const opt = document.createElement("option");
        opt.value = p.device;
        const badge = p.is_cp210x ? " [SH-UR01A]" : "";
        opt.textContent = `${p.device}${badge}`;
        opt.title = `${p.device} — ${p.description}`;
        el.portSelect.appendChild(opt);
      }

      if (currentValue && Array.from(el.portSelect.options).some((o) => o.value === currentValue)) {
        el.portSelect.value = currentValue;
      } else if (latestState?.port) {
        el.portSelect.value = latestState.port;
      }
    } catch (err) {
      console.error("Failed to list ports:", err);
    }
  }

  function connectEventStream() {
    if (eventSource) {
      eventSource.close();
    }
    eventSource = new EventSource("/api/events");
    eventSource.onmessage = (evt) => {
      try {
        const state = JSON.parse(evt.data);
        renderState(state);
      } catch (err) {
        console.error("Invalid state payload:", err);
      }
    };
    eventSource.onerror = () => {
      el.connPill.className = "status-pill status-disconnected";
      el.connLabel.textContent = "Server Reconnecting…";
      el.footerStatus.textContent = "Reconnecting to local observer server…";
    };
  }

  // =========================================================================
  // Optical Camera Feed (Browser Direct + OpenCV Server)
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
    if (width > 0 && height > 0) {
      el.viewportAxes.style.aspectRatio = `${width} / ${height}`;
    } else {
      el.viewportAxes.style.aspectRatio = "16 / 9";
    }
  }

  function updateCameraChrome(live, label = "STANDBY", resText = "—", fpsText = "—", srcText = "Standby") {
    cameraActive = live;
    el.viewportAxes.classList.toggle("is-live", live);
    el.cameraPlaceholder.classList.toggle("hidden", live);
    el.cameraLamp.className = live ? "ui-lamp lamp-active" : "ui-lamp lamp-idle";
    el.cameraStatusText.textContent = label;
    el.camResVal.textContent = resText;
    el.camFpsVal.textContent = fpsText;
    el.camSrcVal.textContent = srcText;
    el.snapshotBtn.disabled = !live;

    if (live) {
      el.cameraToggleBtn.textContent = "Stop Feed";
      el.cameraToggleBtn.classList.remove("tool-btn-primary");
      el.cameraToggleBtn.classList.add("tool-btn-danger");
    } else {
      el.cameraToggleBtn.textContent = "Start Feed";
      el.cameraToggleBtn.classList.remove("tool-btn-danger");
      el.cameraToggleBtn.classList.add("tool-btn-primary");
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
          el.cameraSelect.innerHTML = `<option value="">No cameras detected</option>`;
        } else {
          for (const c of cams) {
            const opt = document.createElement("option");
            opt.value = String(c.index);
            const tag = c.is_external ? " [USB]" : "";
            opt.textContent = `${c.name}${tag} (#${c.index})`;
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

    // Browser Direct mode: enumerate MediaDevices (plus server fallback labels before permission granted)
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
      el.cameraSelect.innerHTML = `<option value="">Default USB Camera</option>`;
      return;
    }

    if (!hasLabels) {
      // Browser hides device labels until permission is granted once; offer Auto option
      const autoOpt = document.createElement("option");
      autoOpt.value = "";
      autoOpt.textContent = "Auto-select USB Microscope Camera";
      el.cameraSelect.appendChild(autoOpt);
    }

    videoDevices.forEach((d, i) => {
      const opt = document.createElement("option");
      opt.value = d.deviceId;
      const label = d.label || `Camera ${i + 1}`;
      const tag = d.label && !INTEGRATED_RE.test(d.label) ? " [USB]" : "";
      opt.textContent = `${label}${tag}`;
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
          el.camResVal.textContent = `${el.cameraVideo.videoWidth} × ${el.cameraVideo.videoHeight}`;
          syncViewportAspect(el.cameraVideo.videoWidth, el.cameraVideo.videoHeight);
        }
        browserFpsHandle = el.cameraVideo.requestVideoFrameCallback(onFrame);
      };
      browserFpsHandle = el.cameraVideo.requestVideoFrameCallback(onFrame);
    }
  }

  async function startBrowserCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error(
        "Browser camera API (getUserMedia) is unavailable in this view. Switch Source to 'Server (OpenCV)' or open http://127.0.0.1:8000 in Chrome/Edge."
      );
    }

    let targetDeviceId = el.cameraSelect.value || null;

    // If we don't know device labels yet, request initial permission and then switch to the external USB camera (e.g. PC Camera)
    const buildConstraints = (deviceId) => ({
      audio: false,
      video: deviceId
        ? { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } }
        : { width: { ideal: 1920 }, height: { ideal: 1080 } },
    });

    let stream = await navigator.mediaDevices.getUserMedia(buildConstraints(targetDeviceId));

    // Refresh device list now that labels are unlocked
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
        targetDeviceId = preferred.deviceId;
      }
    }

    browserStream = stream;
    activeMode = "browser";

    const track = stream.getVideoTracks()[0];
    const settings = track.getSettings ? track.getSettings() : {};
    const label = track.label || "USB Camera";

    // Repopulate dropdown with real labels & select active camera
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
    const resText = w && h ? `${w} × ${h}` : "Detecting…";
    const fpsText = settings.frameRate ? `${Number(settings.frameRate).toFixed(1)} fps` : "Live";

    el.axesTitle.textContent = `Microscope Camera Feed — ${label}`;
    updateCameraChrome(true, "LIVE", resText, fpsText, `${label} (Browser)`);
    startBrowserFpsMonitor();

    track.addEventListener("ended", () => {
      if (activeMode === "browser") {
        stopCamera();
        showCameraError("Camera stream ended (device disconnected).");
      }
    });
  }

  async function startServerCamera() {
    const idxVal = el.cameraSelect.value;
    const payload = {
      index: idxVal === "" ? null : parseInt(idxVal, 10),
      width: 1280,
      height: 720,
    };

    const status = await apiPost("/api/camera/start", payload);
    activeMode = "server";

    el.cameraVideo.classList.add("hidden");
    el.cameraVideo.srcObject = null;

    el.cameraMjpeg.src = `/api/camera/stream?t=${Date.now()}`;
    el.cameraMjpeg.classList.remove("hidden");

    const name = status.name || `Camera ${status.index}`;
    syncViewportAspect(status.width, status.height);
    const resText = status.width && status.height ? `${status.width} × ${status.height}` : "—";
    const fpsText = status.fps ? `${status.fps.toFixed(1)} fps` : "Live";

    el.axesTitle.textContent = `Microscope Camera Feed — ${name}`;
    updateCameraChrome(true, "LIVE", resText, fpsText, `${name} (OpenCV)`);

    if (serverStatusPoll) clearInterval(serverStatusPoll);
    serverStatusPoll = setInterval(async () => {
      if (!cameraActive || activeMode !== "server") return;
      try {
        const res = await fetch("/api/camera/status");
        const st = await res.json();
        if (!st.streaming) {
          stopCamera();
          if (st.last_error) showCameraError(st.last_error);
          return;
        }
        if (st.width && st.height) {
          el.camResVal.textContent = `${st.width} × ${st.height}`;
          syncViewportAspect(st.width, st.height);
        }
        if (st.fps) el.camFpsVal.textContent = `${st.fps.toFixed(1)} fps`;
      } catch (err) {
        console.error("Camera status poll failed:", err);
      }
    }, 1000);
  }

  async function startCamera() {
    const token = ++cameraOpToken;
    showCameraError(null);
    const mode = el.cameraModeSelect.value;
    el.cameraToggleBtn.disabled = true;
    el.cameraStatusText.textContent = "STARTING…";

    try {
      if (mode === "browser") {
        await startBrowserCamera();
      } else {
        await startServerCamera();
      }
      if (token !== cameraOpToken) {
        // A newer start/stop superseded this attempt
        return;
      }
    } catch (err) {
      if (token !== cameraOpToken) {
        return;
      }
      await stopCamera(false);
      showCameraError(err.message || "Unable to start camera feed.");
    } finally {
      if (token === cameraOpToken) {
        el.cameraToggleBtn.disabled = false;
      }
    }
  }

  async function stopCamera(bumpToken = true) {
    if (bumpToken) {
      cameraOpToken++;
    }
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
    el.axesTitle.textContent = "Microscope Camera Feed";
    updateCameraChrome(false, "STANDBY", "—", "—", "Standby");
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
      const state = await apiPost("/api/pump/clear", { seconds });
      renderState(state);
    } catch (err) {
      showError(err.message);
    }
  });

  el.stopBtn.addEventListener("click", async () => {
    showError(null);
    try {
      const state = await apiPost("/api/pump/stop");
      renderState(state);
    } catch (err) {
      showError(err.message);
    }
  });

  el.connectBtn.addEventListener("click", async () => {
    showError(null);
    const chosenPort = el.portSelect.value || null;
    try {
      const state = await apiPost("/api/pump/connect", { port: chosenPort });
      renderState(state);
      loadPorts();
    } catch (err) {
      showError(err.message);
    }
  });

  el.refreshPortsBtn.addEventListener("click", () => {
    loadPorts();
  });

  // Camera listeners
  el.cameraModeSelect.addEventListener("change", async () => {
    localStorage.setItem(STORAGE_KEY_CAM_MODE, el.cameraModeSelect.value);
    const wasActive = cameraActive;
    if (wasActive) {
      await stopCamera();
    }
    await loadCameras();
    if (wasActive) {
      await startCamera();
    }
  });

  el.cameraSelect.addEventListener("change", async () => {
    if (cameraActive) {
      await stopCamera();
      await startCamera();
    }
  });

  el.refreshCamerasBtn.addEventListener("click", () => {
    loadCameras();
  });

  el.cameraToggleBtn.addEventListener("click", () => {
    if (cameraActive) {
      stopCamera();
    } else {
      startCamera();
    }
  });

  el.placeholderStartBtn.addEventListener("click", () => {
    startCamera();
  });

  el.snapshotBtn.addEventListener("click", () => {
    saveSnapshot();
  });

  el.reticleToggle.addEventListener("change", () => {
    el.reticleOverlay.classList.toggle("hidden", !el.reticleToggle.checked);
  });

  // Safety shortcut: Escape immediately stops the pump
  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape") {
      el.stopBtn.click();
    }
  });

  // Initialize
  syncDurationControls();
  loadPorts();
  loadCameras().then(() => {
    if (el.cameraModeSelect.value === "browser") {
      startCamera();
    }
  });
  connectEventStream();
})();
