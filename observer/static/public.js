(() => {
  "use strict";

  // ========================================================================
  // Utilities & Strict XSS Sanitization
  // ========================================================================
  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatObjective(obj) {
    const clean = String(obj || "").trim().toLowerCase();
    if (!clean) return "10\u00d7";
    return clean.endsWith("x") ? `${clean.slice(0, -1)}\u00d7` : `${clean}\u00d7`;
  }

  const LOOK_LABELS = {
    darkfield: "Darkfield",
    raw: "Raw",
    raw_wb: "Natural Raw",
    dic: "DIC 3D",
    rheinberg: "Rheinberg",
    brightfield: "Brightfield",
  };

  function formatLookName(look) {
    const k = String(look || "darkfield").trim().toLowerCase();
    return LOOK_LABELS[k] || "Darkfield";
  }

  function formatDuration(sec) {
    const n = Number(sec);
    if (!Number.isFinite(n) || n <= 0) return "0.0s";
    if (n < 60) return `${n.toFixed(1)}s`;
    const mins = Math.floor(n / 60);
    const rem = Math.round(n % 60);
    return `${mins}m ${String(rem).padStart(2, "0")}s`;
  }

  function formatTimestamp(isoStr, compact = false) {
    if (!isoStr) return "";
    const raw = String(isoStr).trim();
    const dt = new Date(raw);
    if (Number.isNaN(dt.getTime())) {
      return raw.replace("T", " ").slice(0, 16);
    }
    const now = new Date();
    const sameDay =
      dt.getFullYear() === now.getFullYear() &&
      dt.getMonth() === now.getMonth() &&
      dt.getDate() === now.getDate();

    const timePart = dt.toLocaleTimeString(undefined, {
      hour: "numeric",
      minute: "2-digit",
    });

    if (sameDay) {
      return compact ? `Today \u00b7 ${timePart}` : `Today, ${timePart}`;
    }

    const datePart = dt.toLocaleDateString(undefined, {
      month: "short",
      day: "numeric",
    });
    return compact ? `${datePart} \u00b7 ${timePart}` : `${datePart}, ${timePart}`;
  }

  function parseIsoTimestampMs(raw) {
    if (raw == null) return 0;
    const s = String(raw).trim();
    if (!s) return 0;
    // Normalize space separator ("YYYY-MM-DD HH:MM:SS") to ISO-8601 "T" for Safari/Firefox consistency
    const normalized = s.indexOf("T") === -1 && /^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}/.test(s)
      ? s.replace(/\s+/, "T")
      : s;
    const ms = Date.parse(normalized);
    if (Number.isFinite(ms)) return ms;
    // Fallback: manually parse YYYY-MM-DD[T ]HH:MM:SS as local time
    const m = normalized.match(/^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?/);
    if (m) {
      const dt = new Date(
        Number(m[1]),
        Number(m[2]) - 1,
        Number(m[3]),
        Number(m[4]),
        Number(m[5]),
        Number(m[6] || 0)
      );
      const t = dt.getTime();
      return Number.isFinite(t) ? t : 0;
    }
    return 0;
  }

  function parseEncounterTimestampMs(enc) {
    if (!enc || typeof enc !== "object") return 0;
    const startMs = parseIsoTimestampMs(enc.started_at);
    if (startMs > 0) return startMs;
    const endMs = parseIsoTimestampMs(enc.ended_at);
    if (endMs > 0) return endMs;
    const idStr = String(enc.id || "");
    const m = idStr.match(/(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/);
    if (m) {
      const dt = new Date(
        Number(m[1]),
        Number(m[2]) - 1,
        Number(m[3]),
        Number(m[4]),
        Number(m[5]),
        Number(m[6])
      );
      const t = dt.getTime();
      return Number.isFinite(t) ? t : 0;
    }
    return 0;
  }

  function compareNewestDesc(a, b) {
    const dt = parseEncounterTimestampMs(b) - parseEncounterTimestampMs(a);
    if (dt !== 0) return dt;
    const de = parseIsoTimestampMs(b?.ended_at) - parseIsoTimestampMs(a?.ended_at);
    if (de !== 0) return de;
    const idA = String(a?.id || "");
    const idB = String(b?.id || "");
    if (idB > idA) return 1;
    if (idB < idA) return -1;
    return 0;
  }

  function formatSpecimenTitle(enc) {
    const label = String(enc?.taxon_label || "").trim();
    if (label && label.toLowerCase() !== "unclassified") {
      return label;
    }
    const fallbackId = String(enc?.id || "Specimen").replace(/^enc_/, "");
    return `Pond Organism ${fallbackId}`;
  }

  function parseBehaviorTags(rawTags) {
    if (Array.isArray(rawTags)) return rawTags.map((t) => String(t).trim()).filter(Boolean);
    if (typeof rawTags === "string" && rawTags.trim()) {
      try {
        const parsed = JSON.parse(rawTags);
        if (Array.isArray(parsed)) return parsed.map((t) => String(t).trim()).filter(Boolean);
      } catch (_) {
        return rawTags.split(",").map((t) => t.trim()).filter(Boolean);
      }
    }
    return [];
  }

  function hasTripodTag(enc) {
    return parseBehaviorTags(enc?.behavior_tags).includes("cinema_tripod_fixed");
  }

  function prettifyTag(tag) {
    if (tag === "cinema_tripod_fixed") return "Tripod Lock";
    return tag.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  }

  // ========================================================================
  // Public Showcase Curation, Rarity & Organism Type Filter Engine
  // ========================================================================
  const SHORT_CLIP_THRESHOLD_S = 7.5;
  const RARE_SHORT_MIN_QUALITY = 70;
  const CLIPS_FILTER_STORAGE_KEY = "autoscope_public_filters_v1";

  const DEFAULT_CLIPS_FILTER_STATE = Object.freeze({
    minQuality: 65,
    minDuration: 7.5,
    keepRareShort: true,
    typeFilter: "all",
    objectiveFilter: "all",
    sort: "curated",
  });

  const PRESET_FILTER_STATES = Object.freeze({
    curated: Object.freeze({
      minQuality: 65,
      minDuration: 7.5,
      keepRareShort: true,
      typeFilter: "all",
      objectiveFilter: "all",
      sort: "curated",
    }),
    featured: Object.freeze({
      minQuality: 60,
      minDuration: 0,
      keepRareShort: true,
      typeFilter: "rare",
      objectiveFilter: "all",
      sort: "curated",
    }),
    all: Object.freeze({
      minQuality: 0,
      minDuration: 0,
      keepRareShort: true,
      typeFilter: "all",
      objectiveFilter: "all",
      sort: "curated",
    }),
  });

  const VALID_TYPE_FILTERS = new Set([
    "all",
    "rotifer",
    "ciliate",
    "flagellate",
    "algae",
    "macro",
    "rare",
  ]);
  const VALID_OBJECTIVE_FILTERS = new Set(["all", "40x", "10x"]);
  const VALID_SORT_MODES = new Set(["curated", "quality", "unique", "longest", "newest"]);
  const VALID_MIN_DURATIONS = new Set([0, 5, 7.5, 10, 15]);

  const ARTIFACT_LABEL_PATTERNS = [
    "artifact",
    "false lock",
    "empty brightfield",
    "severely blurred",
    "severe blur",
    "bokeh artifact",
    "stage-pan",
    "out-of-focus green bokeh",
    "missing video",
    "corrupt encounter",
  ];

  const RARE_BEHAVIOR_TAGS = new Set([
    "rotifer",
    "rotifer_present",
    "predation",
    "feeding_strike",
    "feeding",
    "cell_division",
    "dividing",
    "budding",
    "conjugation",
    "3d_tumbling",
    "colonial_algae",
  ]);

  const RARE_KEYWORDS = [
    "rotifer",
    "predat",
    "feeding",
    "strike",
    "stentor",
    "frontonia",
    "spirostomum",
    "vorticella",
    "pandorina",
    "gonium",
    "cosmarium",
    "desmid",
    "synura",
    "volvox",
    "micrasterias",
    "closterium",
    "tardigrade",
    "nematode",
    "gastrotrich",
    "budding",
    "dividing",
    "conjugat",
  ];

  const ORGANISM_TYPE_KEYWORDS = {
    rotifer: ["rotifer", "predat", "feeding", "strike", "telescoping"],
    ciliate: [
      "ciliate",
      "stentor",
      "paramecium",
      "frontonia",
      "spirostomum",
      "vorticella",
      "colpoda",
      "holotrich",
      "protist",
      "graz",
    ],
    flagellate: ["flagellate", "euglen", "micro-flagellate", "agile flagellate"],
    algae: [
      "gonium",
      "pandorina",
      "alga",
      "diatom",
      "synedra",
      "desmid",
      "cosmarium",
      "filament",
      "oscillatoria",
      "spirogyra",
      "chlorella",
      "bilobed",
      "colonial",
    ],
  };

  function normalizeObjective(obj) {
    const clean = String(obj || "")
      .trim()
      .toLowerCase()
      .replace(/\u00d7/g, "x");
    if (!clean) return "";
    return clean.endsWith("x") ? clean : `${clean}x`;
  }

  function hasMacroRevealTag(enc) {
    if (!enc || typeof enc !== "object") return false;
    const tags = parseBehaviorTags(enc.behavior_tags);
    for (let i = 0; i < tags.length; i++) {
      if (tags[i].toLowerCase() === "macro_reveal") return true;
    }
    const label = String(enc.taxon_label || "").toLowerCase();
    return label.indexOf("macro reveal") !== -1;
  }

  function isGiantFlybyEncounter(enc) {
    if (!enc || isArtifactEncounter(enc)) return false;
    const tags = parseBehaviorTags(enc.behavior_tags);
    for (let i = 0; i < tags.length; i++) {
      if (tags[i].toLowerCase() === "giant_flyby") return true;
    }
    return false;
  }

  function isArtifactEncounter(enc) {
    if (!enc || typeof enc !== "object") return true;
    const label = String(enc.taxon_label || "").toLowerCase();
    for (let i = 0; i < ARTIFACT_LABEL_PATTERNS.length; i++) {
      if (label.indexOf(ARTIFACT_LABEL_PATTERNS[i]) !== -1) return true;
    }
    const tags = parseBehaviorTags(enc.behavior_tags);
    for (let i = 0; i < tags.length; i++) {
      if (tags[i].toLowerCase().indexOf("audit_flagged_") === 0) return true;
    }
    return false;
  }

  function isRareEncounter(enc) {
    if (!enc || isArtifactEncounter(enc)) return false;
    if (Boolean(enc.starred)) return true;
    const macro = hasMacroRevealTag(enc);
    if (
      !macro &&
      Number(enc.uniqueness_score || 0) >= 72 &&
      Number(enc.quality_score || 0) >= 82
    ) {
      return true;
    }
    const tags = parseBehaviorTags(enc.behavior_tags);
    for (let i = 0; i < tags.length; i++) {
      const tLow = tags[i].toLowerCase();
      if (macro && tLow === "colonial_algae") continue;
      if (RARE_BEHAVIOR_TAGS.has(tLow)) return true;
    }
    // Match rare keywords strictly against taxonomic title, never free-form agent_notes
    const labelText = String(enc.taxon_label || "").toLowerCase();
    for (let i = 0; i < RARE_KEYWORDS.length; i++) {
      if (labelText.indexOf(RARE_KEYWORDS[i]) !== -1) return true;
    }
    return false;
  }

  function classifyOrganismTypes(enc) {
    const types = new Set();
    if (!enc || isArtifactEncounter(enc)) return types;

    const tags = parseBehaviorTags(enc.behavior_tags).map((t) => t.toLowerCase());
    const label = String(enc.taxon_label || "").toLowerCase();
    const notes = String(enc.agent_notes || "").toLowerCase();
    const primaryText = `${label} ${tags.join(" ")}`;
    const primaryKeys = ["rotifer", "ciliate", "flagellate", "algae"];

    let matchedPrimary = false;
    for (let i = 0; i < primaryKeys.length; i++) {
      const cat = primaryKeys[i];
      const kws = ORGANISM_TYPE_KEYWORDS[cat];
      for (let j = 0; j < kws.length; j++) {
        if (primaryText.indexOf(kws[j]) !== -1) {
          types.add(cat);
          matchedPrimary = true;
          break;
        }
      }
    }

    // Fall back to agent notes only when label/tags didn't identify a primary organism group
    if (!matchedPrimary && notes) {
      for (let i = 0; i < primaryKeys.length; i++) {
        const cat = primaryKeys[i];
        const kws = ORGANISM_TYPE_KEYWORDS[cat];
        for (let j = 0; j < kws.length; j++) {
          if (notes.indexOf(kws[j]) !== -1) {
            types.add(cat);
            break;
          }
        }
      }
    }

    if (hasMacroRevealTag(enc)) {
      types.add("macro");
    }
    if (isRareEncounter(enc)) {
      types.add("rare");
    }
    return types;
  }

  function computeCuratedScore(enc) {
    const q = Number(enc?.quality_score || 0);
    const u = enc?.uniqueness_score != null ? Number(enc.uniqueness_score) : 50;
    const dur = Number(enc?.duration_s || 0);
    const rare = isRareEncounter(enc);
    const macro = hasMacroRevealTag(enc);

    let score = q;
    if (enc?.starred) score += 4;
    if (macro) score += 3;
    if (rare && u >= 65) score += Math.min(4, (u - 65) * 0.15);
    if (dur >= 12) score += 2.5;
    else if (dur >= SHORT_CLIP_THRESHOLD_S) score += 1.0;

    // Short routine clips (< 7.5s and not rare) sink naturally below sustained arcs & rare highlights
    if (dur < SHORT_CLIP_THRESHOLD_S && !rare) {
      score -= 18;
    }
    return score;
  }

  function compareCuratedDesc(a, b) {
    const dc = computeCuratedScore(b) - computeCuratedScore(a);
    if (Math.abs(dc) > 1e-6) return dc;
    const dq = Number(b.quality_score || 0) - Number(a.quality_score || 0);
    if (dq !== 0) return dq;
    const ds = (b.starred ? 1 : 0) - (a.starred ? 1 : 0);
    if (ds !== 0) return ds;
    const dd = Number(b.duration_s || 0) - Number(a.duration_s || 0);
    if (dd !== 0) return dd;
    return compareNewestDesc(a, b);
  }

  function sanitizeClipsFilterState(raw) {
    const src = raw && typeof raw === "object" ? raw : {};
    const qRaw = Number(src.minQuality);
    const minQuality = Number.isFinite(qRaw)
      ? Math.max(0, Math.min(90, Math.round(qRaw / 5) * 5))
      : DEFAULT_CLIPS_FILTER_STATE.minQuality;

    const dRaw = Number(src.minDuration);
    const minDuration = VALID_MIN_DURATIONS.has(dRaw)
      ? dRaw
      : DEFAULT_CLIPS_FILTER_STATE.minDuration;

    const keepRareShort =
      typeof src.keepRareShort === "boolean"
        ? src.keepRareShort
        : DEFAULT_CLIPS_FILTER_STATE.keepRareShort;

    const tRaw = String(src.typeFilter || "").toLowerCase();
    const typeFilter = VALID_TYPE_FILTERS.has(tRaw)
      ? tRaw
      : DEFAULT_CLIPS_FILTER_STATE.typeFilter;

    const oRaw = src.objectiveFilter === "all" ? "all" : normalizeObjective(src.objectiveFilter);
    const objectiveFilter = VALID_OBJECTIVE_FILTERS.has(oRaw)
      ? oRaw
      : DEFAULT_CLIPS_FILTER_STATE.objectiveFilter;

    const sRaw = String(src.sort || "").toLowerCase();
    const sort = VALID_SORT_MODES.has(sRaw) ? sRaw : DEFAULT_CLIPS_FILTER_STATE.sort;

    return {
      minQuality,
      minDuration,
      keepRareShort,
      typeFilter,
      objectiveFilter,
      sort,
    };
  }

  function matchesClipFilters(enc, state, options = {}) {
    if (isArtifactEncounter(enc)) return false;

    const cfg = state || DEFAULT_CLIPS_FILTER_STATE;
    const minQ = Number(cfg.minQuality ?? DEFAULT_CLIPS_FILTER_STATE.minQuality);
    const minDur = Number(cfg.minDuration ?? DEFAULT_CLIPS_FILTER_STATE.minDuration);
    const keepRare = cfg.keepRareShort !== false;
    const typeFilter = String(cfg.typeFilter || "all").toLowerCase();
    const objFilter = cfg.objectiveFilter === "all" ? "" : normalizeObjective(cfg.objectiveFilter);

    const q = Number(enc?.quality_score || 0);
    const dur = Number(enc?.duration_s || 0);

    if (minQ > 0 && q < minQ) return false;

    if (minDur > 0 && dur < minDur) {
      const giantFlybyPass = keepRare && isGiantFlybyEncounter(enc) && q >= minQ;
      const rarePass = keepRare && isRareEncounter(enc) && q >= Math.max(minQ, RARE_SHORT_MIN_QUALITY);
      if (!giantFlybyPass && !rarePass) return false;
    }

    if (!options.ignoreObjective && objFilter) {
      if (normalizeObjective(enc?.objective) !== objFilter) return false;
    }

    if (!options.ignoreType && typeFilter && typeFilter !== "all") {
      if (!classifyOrganismTypes(enc).has(typeFilter)) return false;
    }

    return true;
  }

  function filterAndSortEncounters(encounters, state) {
    const src = Array.isArray(encounters) ? encounters : [];
    const cfg = state || DEFAULT_CLIPS_FILTER_STATE;
    const filtered = src.filter((e) => matchesClipFilters(e, cfg));
    const sorted = [...filtered];
    const sortMode = String(cfg.sort || "curated").toLowerCase();

    if (sortMode === "newest") {
      sorted.sort(compareNewestDesc);
    } else if (sortMode === "unique") {
      sorted.sort((a, b) => {
        const du = Number(b.uniqueness_score ?? 50) - Number(a.uniqueness_score ?? 50);
        if (du !== 0) return du;
        return Number(b.quality_score || 0) - Number(a.quality_score || 0);
      });
    } else if (sortMode === "longest") {
      sorted.sort((a, b) => {
        const dd = Number(b.duration_s || 0) - Number(a.duration_s || 0);
        if (dd !== 0) return dd;
        return Number(b.quality_score || 0) - Number(a.quality_score || 0);
      });
    } else if (sortMode === "quality") {
      sorted.sort((a, b) => {
        const dq = Number(b.quality_score || 0) - Number(a.quality_score || 0);
        if (dq !== 0) return dq;
        return compareNewestDesc(a, b);
      });
    } else {
      sorted.sort(compareCuratedDesc);
    }

    return sorted;
  }

  function computeTypeCounts(encounters, state) {
    const counts = {
      all: 0,
      rotifer: 0,
      ciliate: 0,
      flagellate: 0,
      algae: 0,
      macro: 0,
      rare: 0,
    };
    const src = Array.isArray(encounters) ? encounters : [];
    const cfg = state || DEFAULT_CLIPS_FILTER_STATE;

    for (let i = 0; i < src.length; i++) {
      const enc = src[i];
      if (!matchesClipFilters(enc, cfg, { ignoreType: true })) continue;
      counts.all += 1;
      const types = classifyOrganismTypes(enc);
      types.forEach((t) => {
        if (t in counts) counts[t] += 1;
      });
    }
    return counts;
  }

  function selectTopHighlights(encounters, limit = 6) {
    const clean = (Array.isArray(encounters) ? encounters : []).filter((e) => !isArtifactEncounter(e));
    if (!clean.length) return [];
    const preferred = clean
      .filter((e) => Number(e.duration_s || 0) >= SHORT_CLIP_THRESHOLD_S || isRareEncounter(e) || isGiantFlybyEncounter(e))
      .sort(compareCuratedDesc);
    if (preferred.length >= limit) return preferred.slice(0, limit);
    const seen = new Set(preferred.map((e) => e.id));
    const rest = clean.filter((e) => !seen.has(e.id)).sort(compareCuratedDesc);
    return preferred.concat(rest).slice(0, limit);
  }

  function getActivePresetKey(state) {
    const cfg = state || DEFAULT_CLIPS_FILTER_STATE;
    const keys = Object.keys(PRESET_FILTER_STATES);
    for (let i = 0; i < keys.length; i++) {
      const key = keys[i];
      const p = PRESET_FILTER_STATES[key];
      if (
        cfg.minQuality === p.minQuality &&
        cfg.minDuration === p.minDuration &&
        cfg.keepRareShort === p.keepRareShort &&
        cfg.typeFilter === p.typeFilter &&
        cfg.objectiveFilter === p.objectiveFilter
      ) {
        return key;
      }
    }
    return "";
  }

  function countActiveFilters(state) {
    const cfg = state || DEFAULT_CLIPS_FILTER_STATE;
    let count = 0;
    if (cfg.minQuality > 0) count += 1;
    if (cfg.minDuration > 0) count += 1;
    if (cfg.typeFilter !== "all") count += 1;
    if (cfg.objectiveFilter !== "all") count += 1;
    return count;
  }

  function isDefaultFilterState(state) {
    const cfg = state || DEFAULT_CLIPS_FILTER_STATE;
    return (
      cfg.minQuality === DEFAULT_CLIPS_FILTER_STATE.minQuality &&
      cfg.minDuration === DEFAULT_CLIPS_FILTER_STATE.minDuration &&
      cfg.keepRareShort === DEFAULT_CLIPS_FILTER_STATE.keepRareShort &&
      cfg.typeFilter === DEFAULT_CLIPS_FILTER_STATE.typeFilter &&
      cfg.objectiveFilter === DEFAULT_CLIPS_FILTER_STATE.objectiveFilter &&
      cfg.sort === DEFAULT_CLIPS_FILTER_STATE.sort
    );
  }

  const PUBLIC_SHOWCASE_FILTERS_API = Object.freeze({
    LOOK_LABELS: Object.freeze({ ...LOOK_LABELS }),
    DEFAULT_CLIPS_FILTER_STATE,
    PRESET_FILTER_STATES,
    SHORT_CLIP_THRESHOLD_S,
    RARE_SHORT_MIN_QUALITY,
    CLIPS_FILTER_STORAGE_KEY,
    formatLookName,
    normalizeObjective,
    parseBehaviorTags,
    hasMacroRevealTag,
    isGiantFlybyEncounter,
    isArtifactEncounter,
    isRareEncounter,
    classifyOrganismTypes,
    computeCuratedScore,
    compareCuratedDesc,
    parseIsoTimestampMs,
    parseEncounterTimestampMs,
    compareNewestDesc,
    sanitizeClipsFilterState,
    matchesClipFilters,
    filterAndSortEncounters,
    computeTypeCounts,
    selectTopHighlights,
    getActivePresetKey,
    countActiveFilters,
    isDefaultFilterState,
  });

  if (typeof window !== "undefined") {
    window.AutoScopeShowcaseFilters = PUBLIC_SHOWCASE_FILTERS_API;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = PUBLIC_SHOWCASE_FILTERS_API;
  }
  if (typeof document === "undefined") {
    return;
  }

  function safeFilename(str) {
    return String(str || "autoscope")
      .replace(/[^a-zA-Z0-9._-]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 80) || "autoscope";
  }

  function setBadgeCount(desktopEl, mobileEl, count) {
    const n = Number(count) || 0;
    const text = n > 99 ? "99+" : String(n);
    [desktopEl, mobileEl].forEach((el) => {
      if (!el) return;
      el.textContent = text;
      el.classList.toggle("hidden", n <= 0);
    });
  }

  function attachEncounterThumbFallback(imgEl, encId) {
    if (!imgEl) return;
    imgEl.addEventListener("error", () => {
      if (!imgEl.dataset.fallbackTried) {
        imgEl.dataset.fallbackTried = "1";
        imgEl.src = `/api/encounters/${encodeURIComponent(encId)}/thumbnail?kind=frame`;
      } else {
        imgEl.classList.add("hidden");
      }
    });
  }

  // ========================================================================
  // DOM Element References
  // ========================================================================
  const $ = (id) => document.getElementById(id);

  const el = {
    // Header & nav
    brandHomeLink: $("brand-home-link"),
    headerLiveDot: $("header-live-dot"),
    headerObjPill: $("header-obj-pill"),
    headerStatePill: $("header-state-pill"),
    headerStateText: $("header-state-text"),
    navButtons: Array.from(document.querySelectorAll("[data-tab]")),
    viewSections: Array.from(document.querySelectorAll(".view-section")),
    desktopBadgeClips: $("desktop-badge-clips"),
    desktopBadgeMaps: $("desktop-badge-maps"),
    desktopBadgePhotos: $("desktop-badge-photos"),
    mobileBadgeClips: $("mobile-badge-clips"),
    mobileBadgeMaps: $("mobile-badge-maps"),
    mobileBadgePhotos: $("mobile-badge-photos"),

    // Live view
    liveTheaterShell: $("live-theater-shell"),
    liveStage: $("live-stage"),
    liveStreamImg: $("live-stream-img"),
    stageLiveChip: $("stage-live-chip"),
    stageLiveLabel: $("stage-live-label"),
    stageObjChip: $("stage-obj-chip"),
    stageLookChip: $("stage-look-chip"),
    stageFpsChip: $("stage-fps-chip"),
    stageRecChip: $("stage-rec-chip"),
    liveFallback: $("live-fallback"),
    liveFallbackTitle: $("live-fallback-title"),
    liveFallbackSub: $("live-fallback-sub"),
    liveRetryBtn: $("live-retry-btn"),
    liveModeCaption: $("live-mode-caption"),
    liveResCaption: $("live-res-caption"),
    hudToggleBtn: $("hud-toggle-btn"),
    hudToggleLabel: $("hud-toggle-label"),
    snapshotBtn: $("snapshot-btn"),
    fullscreenBtn: $("fullscreen-btn"),
    fsIconExpand: $("fs-icon-expand"),
    fsIconCompress: $("fs-icon-compress"),
    pseudoFsCloseBtn: $("pseudo-fs-close-btn"),
    liveScanBanner: $("live-scan-banner"),
    liveOrganismsBar: $("live-organisms-bar"),
    organismsCountLabel: $("organisms-count-label"),
    liveOrganismsList: $("live-organisms-list"),
    highlightsStrip: $("highlights-strip"),
    highlightsSeeAllBtn: $("highlights-see-all-btn"),

    // Clips view
    clipPlayerCard: $("clip-player-card"),
    clipVideo: $("clip-video"),
    clipVideoBuffering: $("clip-video-buffering"),
    clipVideoEmpty: $("clip-video-empty"),
    clipVideoError: $("clip-video-error"),
    clipRetryBtn: $("clip-retry-btn"),
    speedBtns: Array.from(document.querySelectorAll("[data-speed]")),
    clipLoopBtn: $("clip-loop-btn"),
    clipPrevBtn: $("clip-prev-btn"),
    clipNextBtn: $("clip-next-btn"),
    clipDownloadBtn: $("clip-download-btn"),
    clipTitle: $("clip-title"),
    clipTimestamp: $("clip-timestamp"),
    clipBadges: $("clip-badges"),
    clipMetricsRow: $("clip-metrics-row"),
    clipNotes: $("clip-notes"),
    clipTags: $("clip-tags"),
    clipsToolbar: $("clips-toolbar"),
    presetPills: Array.from(document.querySelectorAll("#clips-preset-pills [data-preset]")),
    filtersToggleBtn: $("clips-filters-toggle-btn"),
    activeFilterCount: $("clips-active-filter-count"),
    filtersDrawer: $("clips-filters-drawer"),
    typePills: Array.from(document.querySelectorAll("#clips-type-pills [data-type]")),
    qualitySlider: $("clips-quality-slider"),
    qualityValue: $("clips-quality-value"),
    durationPills: Array.from(document.querySelectorAll("#clips-duration-pills [data-min-dur]")),
    keepRareBtn: $("clips-keep-rare-btn"),
    keepRareLabel: $("clips-keep-rare-label"),
    objectivePills: Array.from(document.querySelectorAll("#clips-objective-pills [data-objective]")),
    clipsResetBtn: $("clips-reset-btn"),
    clipsShowAllBtn: $("clips-show-all-btn"),
    clipsSummary: $("clips-summary"),
    clipsSortSelect: $("clips-sort-select"),
    clipsList: $("clips-list"),

    // Maps view
    mapsRunningPill: $("maps-running-pill"),
    mapsRunningText: $("maps-running-text"),
    mapLookPillsWrap: $("map-look-pills"),
    mapLookPills: Array.from(document.querySelectorAll("#map-look-pills .look-pill")),
    mapOpenFullBtn: $("map-open-full-btn"),
    mapDownloadBtn: $("map-download-btn"),
    mapViewport: $("map-viewport"),
    mapImg: $("map-img"),
    mapEmpty: $("map-empty"),
    mapEmptyText: $("map-empty-text"),
    mapLoadingPill: $("map-loading-pill"),
    mapLoadingText: $("map-loading-text"),
    mapZoomIn: $("map-zoom-in"),
    mapZoomOut: $("map-zoom-out"),
    mapZoomNative: $("map-zoom-native"),
    mapZoomFit: $("map-zoom-fit"),
    mapZoomReadout: $("map-zoom-readout"),
    mapActiveTitle: $("map-active-title"),
    mapResStatus: $("map-res-status"),
    mapActiveSpecs: $("map-active-specs"),
    mapsCountLabel: $("maps-count-label"),
    mapsList: $("maps-list"),
    mapSpecReticle: $("public-map-reticle"),
    mapSpecReticleTag: $("public-map-reticle-tag"),
    mapSpecimensPanel: $("public-map-specimens-panel"),
    mapSpecimensCount: $("public-specimens-count"),
    mapSpecimensList: $("public-specimens-list"),

    // Photos view
    photosCountLabel: $("photos-count-label"),
    photosEmptyState: $("photos-empty-state"),
    photosContent: $("photos-content"),
    photoVariantPills: Array.from(document.querySelectorAll("#photo-variant-pills .look-pill")),
    photoLookPills: Array.from(document.querySelectorAll("#photo-look-pills .look-pill")),
    photoDownloadBtn: $("photo-download-btn"),
    photoViewerImg: $("photo-viewer-img"),
    photoLoadingPill: $("photo-loading-pill"),
    photoActiveTitle: $("photo-active-title"),
    photoActiveSpecs: $("photo-active-specs"),
    photosGrid: $("photos-grid"),
  };

  // ========================================================================
  // Application State
  // ========================================================================
  const VALID_TABS = new Set(["live", "clips", "maps", "photos"]);
  let activeTab = "live";

  // Live optical stream & telemetry state (overlay=1 delivers Full-360° Obsidian Darkfield + live boxes)
  let hudOverlayEnabled = true;
  let streamConnected = false;
  let streamRetryTimer = null;
  let streamRetryDelayMs = 2000;
  let streamActiveToken = 0;
  let eventSource = null;
  let sseReopenTimer = null;
  let lastSseMsgAt = 0;
  let lastTracksSig = "";

  const telemetry = {
    streaming: null,
    width: 0,
    height: 0,
    cameraFps: 0,
    visionFps: 0,
    objective: "10x",
    lookMode: "darkfield",
    mode: "observe",
    autoState: "",
    recording: false,
    scanRunning: false,
    trackCount: 0,
    tracks: [],
    lockedTrackId: null,
  };

  // Clips state
  const CLIP_LOOP_STORAGE_KEY = "autoscope_public_loop";
  let allEncounters = [];
  let encountersLoaded = false;
  let lastEncountersSig = "";
  let clipsFilters = readClipsFilterState();
  let filtersDrawerOpen = false;
  let selectedClipId = null;
  let playbackSpeed = 1;
  let clipLoopEnabled = readClipLoopPref();
  let clipLoopFallbackTimer = null;
  let clipLoopToken = 0;
  let clipLoopActiveEndTime = NaN;

  // Slide maps state
  let allScans = [];
  let scansLoaded = false;
  let selectedScanId = null;
  let activeMapLook = "darkfield";
  let mapReqToken = 0;
  let mapHasUserInteracted = false;
  let mapIsFullRes = false;
  let pendingMapFullUpgrade = null;
  let publicMapSpecimens = [];
  let activePublicSpecimen = null;

  const mapView = {
    scale: 1,
    fitScale: 1,
    tx: 0,
    ty: 0,
  };

  // Photos state
  let allPhotos = [];
  let photosLoaded = false;
  let selectedPhotoId = null;
  let activePhotoVariant = "edf";
  let activePhotoLook = "darkfield";
  let photoReqToken = 0;

  // ========================================================================
  // Tab Navigation & Hash Routing
  // ========================================================================
  function parseInitialTab() {
    const raw = (window.location.hash || "").replace(/^#/, "").split("/")[0].toLowerCase();
    return VALID_TABS.has(raw) ? raw : "live";
  }

  function switchTab(tabName, options = {}) {
    const target = VALID_TABS.has(tabName) ? tabName : "live";
    const prevTab = activeTab;
    activeTab = target;

    el.navButtons.forEach((btn) => {
      const isMatch = btn.dataset.tab === target;
      btn.classList.toggle("active", isMatch);
      if (isMatch) {
        btn.setAttribute("aria-current", "page");
      } else {
        btn.removeAttribute("aria-current");
      }
    });

    el.viewSections.forEach((sec) => {
      sec.classList.toggle("active", sec.dataset.view === target);
    });

    if (!options.skipHash && window.location.hash !== `#${target}`) {
      try {
        history.replaceState(null, "", `#${target}`);
      } catch (_) {
        window.location.hash = target;
      }
    }

    // Pause MJPEG stream when away from Live to conserve mobile bandwidth & connection slots
    if (target === "live") {
      connectLiveStream(true);
    } else if (prevTab === "live") {
      disconnectLiveStream();
    }

    // Pause clip playback when navigating away from Clips
    if (prevTab === "clips" && target !== "clips") {
      clipLoopToken++;
      clearClipLoopFallback();
      if (el.clipVideo && !el.clipVideo.paused) {
        el.clipVideo.pause();
      }
    }

    if (target === "clips") {
      if (!encountersLoaded) {
        loadEncounters();
      } else if (!selectedClipId) {
        const visible = getFilteredSortedClips();
        if (visible.length) selectClip(visible[0].id, false);
      }
    } else if (target === "maps") {
      if (!scansLoaded) {
        loadScans();
      } else {
        if (el.mapImg && el.mapImg.naturalWidth > 0 && !mapHasUserInteracted) {
          requestAnimationFrame(() => fitMapToViewport());
        }
        maybeStartPendingMapFullUpgrade();
      }
    } else if (target === "photos") {
      if (!photosLoaded) {
        loadPhotos();
      }
    }

    if (!options.preserveScroll) {
      window.scrollTo({ top: 0, behavior: "instant" });
    }
  }

  // ========================================================================
  // Live Stream Connection, HUD Toggle, Snapshot & Fullscreen
  // ========================================================================
  function clearStreamRetry() {
    if (streamRetryTimer) {
      clearTimeout(streamRetryTimer);
      streamRetryTimer = null;
    }
  }

  function buildStreamUrl() {
    const ov = hudOverlayEnabled ? "1" : "0";
    return `/api/camera/stream?overlay=${ov}&public_view=1&t=${Date.now()}`;
  }

  function showLiveFallback(title, subtitle, showRetry, isOffline = false) {
    if (!el.liveFallback) return;
    el.liveFallback.classList.remove("hidden");
    el.liveFallback.classList.toggle("is-offline", isOffline);
    if (el.liveFallbackTitle) el.liveFallbackTitle.textContent = title;
    if (el.liveFallbackSub) el.liveFallbackSub.textContent = subtitle;
    if (el.liveRetryBtn) el.liveRetryBtn.classList.toggle("hidden", !showRetry);
  }

  function hideLiveFallback() {
    if (el.liveFallback) el.liveFallback.classList.add("hidden");
  }

  function connectLiveStream(forceRefresh = false) {
    if (!el.liveStreamImg || activeTab !== "live" || document.hidden) return;
    clearStreamRetry();

    if (telemetry.streaming === false) {
      streamConnected = false;
      el.liveStreamImg.classList.remove("is-loaded");
      showLiveFallback(
        "Microscope camera is currently paused",
        "Explore curated Top Highlights, Clips, or Slide Maps below.",
        true,
        true
      );
      renderLiveTelemetry();
      return;
    }

    if (!forceRefresh && streamConnected && el.liveStreamImg.src) return;

    const token = ++streamActiveToken;
    streamConnected = false;
    el.liveStreamImg.classList.remove("is-loaded");
    showLiveFallback("Connecting to optical feed\u2026", "Live darkfield pond microscopy", false, false);

    el.liveStreamImg.onload = () => {
      if (token !== streamActiveToken) return;
      streamConnected = true;
      streamRetryDelayMs = 2000;
      el.liveStreamImg.classList.add("is-loaded");
      hideLiveFallback();
      renderLiveTelemetry();
    };

    el.liveStreamImg.onerror = () => {
      if (token !== streamActiveToken) return;
      streamConnected = false;
      el.liveStreamImg.classList.remove("is-loaded");
      showLiveFallback(
        "Optical stream temporarily unavailable",
        "Reconnecting automatically\u2026",
        true,
        true
      );
      renderLiveTelemetry();
      scheduleStreamReconnect();
    };

    el.liveStreamImg.src = buildStreamUrl();
  }

  function disconnectLiveStream() {
    clearStreamRetry();
    streamActiveToken++;
    streamConnected = false;
    if (el.liveStreamImg) {
      el.liveStreamImg.onload = null;
      el.liveStreamImg.onerror = null;
      el.liveStreamImg.classList.remove("is-loaded");
      el.liveStreamImg.removeAttribute("src");
    }
  }

  function scheduleStreamReconnect() {
    clearStreamRetry();
    if (activeTab !== "live" || document.hidden) return;
    const wait = streamRetryDelayMs;
    streamRetryDelayMs = Math.min(10000, Math.round(streamRetryDelayMs * 1.6));
    streamRetryTimer = setTimeout(() => {
      if (activeTab === "live" && !document.hidden) {
        connectLiveStream(true);
      }
    }, wait);
  }

  function updateHudToggleUi() {
    if (!el.hudToggleBtn) return;
    el.hudToggleBtn.classList.toggle("active", hudOverlayEnabled);
    el.hudToggleBtn.setAttribute("aria-pressed", String(hudOverlayEnabled));
    if (el.hudToggleLabel) {
      el.hudToggleLabel.textContent = hudOverlayEnabled ? "CV Boxes" : "Clean View";
    }
  }

  function isFullscreenActive() {
    return Boolean(
      document.fullscreenElement ||
      document.webkitFullscreenElement ||
      (el.liveTheaterShell && el.liveTheaterShell.classList.contains("pseudo-fullscreen"))
    );
  }

  function updateFullscreenIcon() {
    const active = isFullscreenActive();
    if (el.fsIconExpand) el.fsIconExpand.classList.toggle("hidden", active);
    if (el.fsIconCompress) el.fsIconCompress.classList.toggle("hidden", !active);
  }

  function exitPseudoFullscreen() {
    if (el.liveTheaterShell) {
      el.liveTheaterShell.classList.remove("pseudo-fullscreen");
    }
    document.body.classList.remove("no-scroll");
    updateFullscreenIcon();
  }

  async function toggleFullscreen() {
    if (el.liveTheaterShell && el.liveTheaterShell.classList.contains("pseudo-fullscreen")) {
      exitPseudoFullscreen();
      return;
    }

    if (document.fullscreenElement || document.webkitFullscreenElement) {
      try {
        if (document.exitFullscreen) await document.exitFullscreen();
        else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
      } catch (_) {}
      updateFullscreenIcon();
      return;
    }

    const target = el.liveStage;
    if (target) {
      const req = target.requestFullscreen || target.webkitRequestFullscreen;
      if (typeof req === "function") {
        try {
          await req.call(target);
          updateFullscreenIcon();
          return;
        } catch (_) {
          // Fall through to pseudo-fullscreen on iOS Safari / restricted embeds
        }
      }
    }

    if (el.liveTheaterShell) {
      el.liveTheaterShell.classList.add("pseudo-fullscreen");
      document.body.classList.add("no-scroll");
      updateFullscreenIcon();
    }
  }

  // ========================================================================
  // Live Telemetry Ingestion (SSE + Resilient 5s Fallback Poll)
  // ========================================================================
  function ingestStatusPayload(data) {
    if (!data || typeof data !== "object") return;

    const vision = data.vision && typeof data.vision === "object" ? data.vision : null;
    const stage = data.stage && typeof data.stage === "object" ? data.stage : null;
    const cam = data.camera && typeof data.camera === "object" ? data.camera : null;

    if (cam) {
      if (typeof cam.streaming === "boolean") telemetry.streaming = cam.streaming;
      if (Number(cam.width) > 0) telemetry.width = Number(cam.width);
      if (Number(cam.height) > 0) telemetry.height = Number(cam.height);
      if (Number(cam.fps) >= 0) telemetry.cameraFps = Number(cam.fps);
    }
    if (typeof data.streaming === "boolean") telemetry.streaming = data.streaming;
    if (Number(data.width) > 0) telemetry.width = Number(data.width);
    if (Number(data.height) > 0) telemetry.height = Number(data.height);
    if (Number(data.fps) > 0) telemetry.cameraFps = Number(data.fps);

    const objFromVision = vision?.active_objective || data.active_objective;
    const objFromStage = stage?.calibration?.active_objective;
    if (objFromVision || objFromStage) {
      telemetry.objective = objFromVision || objFromStage;
    }

    if (vision) {
      if (vision.mode != null) telemetry.mode = String(vision.mode);
      if (vision.auto_state != null) telemetry.autoState = String(vision.auto_state);
      if (vision.look_mode != null) telemetry.lookMode = String(vision.look_mode);
      if (typeof vision.recording === "boolean") telemetry.recording = vision.recording;
      if (Number.isFinite(Number(vision.vision_fps))) telemetry.visionFps = Number(vision.vision_fps);
      if (Array.isArray(vision.tracks)) {
        telemetry.tracks = vision.tracks;
        telemetry.trackCount = Number.isFinite(Number(vision.track_count))
          ? Number(vision.track_count)
          : vision.tracks.length;
      } else if (Number.isFinite(Number(vision.track_count))) {
        telemetry.trackCount = Number(vision.track_count);
      }
      if ("locked_track_id" in vision) telemetry.lockedTrackId = vision.locked_track_id;
    } else {
      // Support flat payload shape from /api/public/status if returned flat
      if (data.mode != null) telemetry.mode = String(data.mode);
      if (data.auto_state != null) telemetry.autoState = String(data.auto_state);
      if (data.look_mode != null) telemetry.lookMode = String(data.look_mode);
      if (typeof data.recording === "boolean") telemetry.recording = data.recording;
      if (Number.isFinite(Number(data.vision_fps))) telemetry.visionFps = Number(data.vision_fps);
      if (Array.isArray(data.tracks)) {
        telemetry.tracks = data.tracks;
        telemetry.trackCount = Number.isFinite(Number(data.track_count))
          ? Number(data.track_count)
          : data.tracks.length;
      }
      if ("locked_track_id" in data) telemetry.lockedTrackId = data.locked_track_id;
    }

    if (typeof data.scan_running === "boolean") {
      telemetry.scanRunning = data.scan_running;
    }

    renderLiveTelemetry();

    // If camera just came back online while on Live tab, reconnect automatically
    if (telemetry.streaming === true && activeTab === "live" && !streamConnected && !document.hidden) {
      connectLiveStream(true);
    } else if (telemetry.streaming === false && activeTab === "live" && streamConnected) {
      disconnectLiveStream();
      showLiveFallback(
        "Microscope camera is currently paused",
        "Explore curated Top Highlights, Clips, or Slide Maps below.",
        true,
        true
      );
    }
  }

  function describeLiveState() {
    if (telemetry.streaming === false) {
      return { pill: "Offline", caption: "Camera stream paused", active: false, recording: false };
    }
    if (telemetry.scanRunning) {
      return { pill: "Scanning", caption: "Capturing high-resolution slide mosaic", active: true, recording: false };
    }
    const raw = String(telemetry.autoState || "").toUpperCase();
    if (telemetry.recording) {
      return { pill: "Recording", caption: "Recording active living organism", active: true, recording: true };
    }
    if (raw === "CHASE" || raw === "EXIT-CHASE") {
      return { pill: "Tracking", caption: "Autonomously following a living specimen", active: true, recording: false };
    }
    if (raw === "PATROL") {
      return { pill: "Patrolling", caption: "Exploring pond slide for living microbes", active: true, recording: false };
    }
    if (raw === "CALIBRATING") {
      return { pill: "Focusing", caption: "Optical auto-focus calibration", active: true, recording: false };
    }
    if (raw === "REPLENISH") {
      return { pill: "Refreshing", caption: "Sampling fresh pond water", active: true, recording: false };
    }
    if (streamConnected || telemetry.streaming === true) {
      return { pill: "Live", caption: "Live autonomous darkfield microscopy", active: true, recording: false };
    }
    return { pill: "Connecting", caption: "Connecting to AutoScope observatory", active: false, recording: false };
  }

  function renderLiveTelemetry() {
    const objLabel = formatObjective(telemetry.objective);
    const lookLabel = formatLookName(telemetry.lookMode);
    const state = describeLiveState();
    const isOffline = telemetry.streaming === false;

    if (el.headerObjPill) el.headerObjPill.textContent = objLabel;
    if (el.stageObjChip) el.stageObjChip.textContent = objLabel;
    if (el.stageLookChip) el.stageLookChip.textContent = lookLabel;

    if (el.headerStateText) el.headerStateText.textContent = state.pill;
    if (el.headerStatePill) {
      el.headerStatePill.classList.toggle("is-active", state.active && !state.recording);
      el.headerStatePill.classList.toggle("is-recording", state.recording);
    }

    if (el.headerLiveDot) {
      el.headerLiveDot.classList.toggle("is-offline", isOffline);
      el.headerLiveDot.classList.toggle("is-recording", state.recording);
    }

    if (el.stageLiveChip && el.stageLiveLabel) {
      el.stageLiveChip.classList.toggle("is-offline", isOffline);
      el.stageLiveLabel.textContent = isOffline ? "OFFLINE" : (streamConnected ? "LIVE" : "CONNECTING");
    }

    if (el.stageRecChip) {
      el.stageRecChip.classList.toggle("hidden", !telemetry.recording);
    }

    const fpsVal = telemetry.cameraFps > 0 ? telemetry.cameraFps : telemetry.visionFps;
    if (el.stageFpsChip) {
      if (fpsVal > 0 && !isOffline) {
        el.stageFpsChip.textContent = `${Math.round(fpsVal)} fps`;
        el.stageFpsChip.classList.remove("hidden");
      } else {
        el.stageFpsChip.classList.add("hidden");
      }
    }

    if (el.liveModeCaption) {
      el.liveModeCaption.textContent = state.caption;
    }

    if (el.liveResCaption) {
      if (telemetry.width > 0 && telemetry.height > 0) {
        el.liveResCaption.textContent = `${telemetry.width}\u00d7${telemetry.height}`;
      } else {
        el.liveResCaption.textContent = "HD Optical";
      }
    }

    if (el.liveScanBanner) {
      el.liveScanBanner.classList.toggle("hidden", !telemetry.scanRunning);
    }

    renderLiveOrganisms();
  }

  function renderLiveOrganisms() {
    if (!el.liveOrganismsBar || !el.liveOrganismsList) return;
    const tracks = Array.isArray(telemetry.tracks) ? telemetry.tracks : [];
    if (tracks.length === 0) {
      if (lastTracksSig !== "") {
        lastTracksSig = "";
        el.liveOrganismsBar.classList.add("hidden");
        el.liveOrganismsList.innerHTML = "";
      }
      return;
    }

    const sig = tracks
      .map((t) => `${t.track_id ?? ""}:${t.taxon_label ?? ""}:${Math.round(Number(t.equiv_diam_um || 0))}:${Math.round(Number(t.speed_um_s || 0))}:${t.track_id === telemetry.lockedTrackId ? 1 : 0}`)
      .join("|");
    if (sig === lastTracksSig) return;
    lastTracksSig = sig;

    el.liveOrganismsBar.classList.remove("hidden");
    if (el.organismsCountLabel) {
      const n = telemetry.trackCount || tracks.length;
      el.organismsCountLabel.textContent = `Spotted Live (${n})`;
    }

    const html = tracks
      .slice(0, 10)
      .map((tr) => {
        const rawTaxon = String(tr?.taxon_label || "").trim();
        const name = rawTaxon && rawTaxon.toLowerCase() !== "unclassified" ? rawTaxon : "Living Microbe";
        const diam = Number(tr?.equiv_diam_um);
        const speed = Number(tr?.speed_um_s);
        const metrics = [];
        if (Number.isFinite(diam) && diam > 0) metrics.push(`${Math.round(diam)} \u00b5m`);
        if (Number.isFinite(speed) && speed >= 0) metrics.push(`${Math.round(speed)} \u00b5m/s`);
        const isLocked = telemetry.lockedTrackId != null && tr?.track_id === telemetry.lockedTrackId;
        return `
          <div class="organism-pill${isLocked ? " is-locked" : ""}">
            <span class="organism-name">${escapeHtml(name)}</span>
            ${metrics.length ? `<span class="organism-metrics">${escapeHtml(metrics.join(" \u00b7 "))}</span>` : ""}
          </div>
        `;
      })
      .join("");

    el.liveOrganismsList.innerHTML = html;
  }

  function connectEventSource() {
    if (typeof EventSource === "undefined") return;
    if (eventSource) {
      try { eventSource.close(); } catch (_) {}
      eventSource = null;
    }
    if (sseReopenTimer) {
      clearTimeout(sseReopenTimer);
      sseReopenTimer = null;
    }

    try {
      const es = new EventSource("/api/events");
      eventSource = es;

      es.onmessage = (evt) => {
        lastSseMsgAt = Date.now();
        try {
          const payload = JSON.parse(evt.data);
          ingestStatusPayload(payload);
        } catch (_) {}
      };

      es.onerror = () => {
        if (es.readyState === EventSource.CLOSED) {
          eventSource = null;
          if (!sseReopenTimer && !document.hidden) {
            sseReopenTimer = setTimeout(() => {
              sseReopenTimer = null;
              connectEventSource();
            }, 6000);
          }
        }
      };
    } catch (_) {
      eventSource = null;
    }
  }

  async function fetchCameraStatusOnce() {
    try {
      const res = await fetch("/api/camera/status", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      ingestStatusPayload({ camera: data });
    } catch (_) {}
  }

  async function pollPublicStatusFallback(force = false) {
    if (document.hidden) return;
    if (
      !force &&
      eventSource &&
      eventSource.readyState === EventSource.OPEN &&
      Date.now() - lastSseMsgAt < 10000
    ) {
      return;
    }

    try {
      const res = await fetch("/api/public/status", { cache: "no-store" });
      if (res.ok) {
        const data = await res.json();
        ingestStatusPayload(data);
        return;
      }
    } catch (_) {}

    // Fallback to public camera status endpoint if /api/public/status momentarily fails
    await fetchCameraStatusOnce();
  }

  // ========================================================================
  // Top Highlights & Clips Gallery
  // ========================================================================
  function readClipsFilterState() {
    try {
      const raw = window.localStorage.getItem(CLIPS_FILTER_STORAGE_KEY);
      if (raw) {
        return sanitizeClipsFilterState(JSON.parse(raw));
      }
    } catch (_) {}
    return sanitizeClipsFilterState(DEFAULT_CLIPS_FILTER_STATE);
  }

  function saveClipsFilterState(state) {
    try {
      window.localStorage.setItem(CLIPS_FILTER_STORAGE_KEY, JSON.stringify(sanitizeClipsFilterState(state)));
    } catch (_) {}
  }

  function syncClipsFilterUi() {
    const activePreset = getActivePresetKey(clipsFilters);
    el.presetPills.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === activePreset);
    });

    el.typePills.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.type === clipsFilters.typeFilter);
    });

    if (el.qualitySlider) {
      el.qualitySlider.value = String(clipsFilters.minQuality);
      const pct = Math.round((clipsFilters.minQuality / 90) * 100);
      el.qualitySlider.style.setProperty("--slider-pct", `${pct}%`);
    }
    if (el.qualityValue) {
      const isAny = clipsFilters.minQuality <= 0;
      el.qualityValue.textContent = isAny ? "Any" : `Q \u2265 ${clipsFilters.minQuality}`;
      el.qualityValue.classList.toggle("is-any", isAny);
    }

    el.durationPills.forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.minDur) === clipsFilters.minDuration);
    });

    if (el.keepRareBtn) {
      const hasMinDur = clipsFilters.minDuration > 0;
      el.keepRareBtn.classList.toggle("active", clipsFilters.keepRareShort);
      el.keepRareBtn.classList.toggle("is-inactive-length", !hasMinDur);
      el.keepRareBtn.setAttribute("aria-pressed", String(clipsFilters.keepRareShort));
    }
    if (el.keepRareLabel) {
      el.keepRareLabel.textContent =
        clipsFilters.minDuration > 0
          ? `Keep Rare <${clipsFilters.minDuration}s`
          : "Keep Rare Short";
    }

    el.objectivePills.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.objective === clipsFilters.objectiveFilter);
    });

    if (el.clipsSortSelect && el.clipsSortSelect.value !== clipsFilters.sort) {
      el.clipsSortSelect.value = clipsFilters.sort;
    }

    const activeCount = countActiveFilters(clipsFilters);
    if (el.activeFilterCount) {
      el.activeFilterCount.textContent = String(activeCount);
      el.activeFilterCount.classList.toggle("is-zero", activeCount === 0);
    }

    if (el.clipsResetBtn) {
      el.clipsResetBtn.classList.toggle("hidden", isDefaultFilterState(clipsFilters));
    }
    if (el.clipsShowAllBtn) {
      const isShowingAll =
        clipsFilters.minQuality === 0 &&
        clipsFilters.minDuration === 0 &&
        clipsFilters.typeFilter === "all" &&
        clipsFilters.objectiveFilter === "all";
      el.clipsShowAllBtn.classList.toggle("hidden", isShowingAll);
    }
  }

  function updateTypePillCounts() {
    const counts = computeTypeCounts(allEncounters, clipsFilters);
    el.typePills.forEach((btn) => {
      const key = btn.dataset.type || "all";
      const n = counts[key] || 0;
      const countEl = btn.querySelector("[data-type-count]");
      if (countEl) {
        countEl.textContent = encountersLoaded ? String(n) : "";
      }
      btn.classList.toggle("is-empty", encountersLoaded && key !== "all" && n === 0);
    });
  }

  function applyClipsFilterChange(options = {}) {
    if (!options.skipSave) {
      saveClipsFilterState(clipsFilters);
    }
    syncClipsFilterUi();
    renderClipsList();
    if (!options.keepSelection) {
      const visible = getFilteredSortedClips();
      if (visible.length && !visible.some((c) => c.id === selectedClipId)) {
        selectClip(visible[0].id, false);
      }
    }
  }

  function computeEncountersSignature(list) {
    if (!Array.isArray(list) || !list.length) return "0";
    return list
      .map((e) => {
        const tags = Array.isArray(e.behavior_tags) ? e.behavior_tags.join(",") : String(e.behavior_tags || "");
        return `${e.id}|${e.started_at || ""}|${e.quality_score || 0}|${e.uniqueness_score ?? ""}|${e.duration_s || 0}|${e.starred ? 1 : 0}|${e.taxon_label || ""}|${tags}`;
      })
      .join(";");
  }

  async function loadEncounters() {
    try {
      const res = await fetch("/api/encounters?limit=500", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const incoming = Array.isArray(data?.encounters) ? data.encounters : [];
      const nextSig = computeEncountersSignature(incoming);
      const changed = !encountersLoaded || nextSig !== lastEncountersSig;

      allEncounters = incoming;
      encountersLoaded = true;
      lastEncountersSig = nextSig;

      if (!changed) {
        return;
      }

      const prevScrollTop = el.clipsList ? el.clipsList.scrollTop : 0;

      const cleanCount = allEncounters.filter((e) => !isArtifactEncounter(e)).length;
      const curatedCount = filterAndSortEncounters(allEncounters, DEFAULT_CLIPS_FILTER_STATE).length;
      setBadgeCount(
        el.desktopBadgeClips,
        el.mobileBadgeClips,
        curatedCount > 0 ? curatedCount : cleanCount
      );

      syncClipsFilterUi();
      renderHighlights();
      renderClipsList();

      if (el.clipsList && prevScrollTop > 0) {
        el.clipsList.scrollTop = prevScrollTop;
      }

      if (activeTab === "clips" && !selectedClipId) {
        const list = getFilteredSortedClips();
        if (list.length > 0) selectClip(list[0].id, false);
      }
    } catch (_) {
      if (!encountersLoaded) {
        if (el.highlightsStrip) {
          el.highlightsStrip.innerHTML = `<div class="inline-empty" style="width:100%;">Unable to load highlights right now.</div>`;
        }
        if (el.clipsList) {
          el.clipsList.innerHTML = `<div class="inline-empty">Unable to load specimen clips. Pull to refresh.</div>`;
        }
      }
    }
  }

  function renderHighlights() {
    if (!el.highlightsStrip) return;
    const topSix = selectTopHighlights(allEncounters, 6);
    if (!topSix.length) {
      el.highlightsStrip.innerHTML = `<div class="inline-empty" style="width:100%;">Curated encounters will appear here automatically as AutoScope discovers living microbes.</div>`;
      return;
    }

    el.highlightsStrip.innerHTML = "";

    for (const enc of topSix) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "highlight-card";
      btn.setAttribute("role", "listitem");

      const title = formatSpecimenTitle(enc);
      const qual = Math.round(Number(enc.quality_score || 0));
      const dur = formatDuration(enc.duration_s);
      const obj = formatObjective(enc.objective);
      const ts = formatTimestamp(enc.started_at, true);
      const tripod = hasTripodTag(enc);
      const rare = isRareEncounter(enc);
      const macro = hasMacroRevealTag(enc);
      const flyby = isGiantFlybyEncounter(enc);
      const thumbUrl = `/api/encounters/${encodeURIComponent(enc.id)}/thumbnail?kind=crop`;

      btn.innerHTML = `
        <div class="highlight-thumb-wrap">
          <img class="highlight-thumb" src="${thumbUrl}" alt="${escapeHtml(title)}" loading="lazy" decoding="async" />
          <div class="thumb-overlay-tl">
            <span class="badge-pill badge-quality mono">Q:${qual}</span>
            ${enc.starred ? `<span class="badge-pill badge-star" aria-label="Featured">&#9733;</span>` : ""}
            ${flyby ? `<span class="badge-pill badge-flyby">FLYBY</span>` : ""}
            ${macro ? `<span class="badge-pill badge-macro">MACRO</span>` : ""}
            ${rare && !macro && !flyby ? `<span class="badge-pill badge-rare">RARE</span>` : ""}
            ${tripod && !rare && !macro && !flyby ? `<span class="badge-pill badge-tripod">TRIPOD</span>` : ""}
          </div>
          <div class="thumb-overlay-br">
            <span class="badge-pill badge-duration mono">${escapeHtml(dur)}</span>
          </div>
        </div>
        <div class="highlight-body">
          <div class="highlight-title">${escapeHtml(title)}</div>
          <div class="highlight-meta">
            <span class="mono">${escapeHtml(obj)}</span>
            <span>${escapeHtml(ts)}</span>
          </div>
        </div>
      `;

      attachEncounterThumbFallback(btn.querySelector("img"), enc.id);
      btn.addEventListener("click", () => openClipFromHighlight(enc.id));
      el.highlightsStrip.appendChild(btn);
    }
  }

  function openClipFromHighlight(encId) {
    // Safely relax only the filters needed so the chosen highlight is always visible and playable
    const enc = allEncounters.find((c) => c.id === encId);
    const currentVisible = getFilteredSortedClips();
    if (enc && !currentVisible.some((c) => c.id === encId)) {
      const q = Number(enc.quality_score || 0);
      const dur = Number(enc.duration_s || 0);
      const obj = normalizeObjective(enc.objective);

      if (clipsFilters.minQuality > q) {
        clipsFilters.minQuality = Math.floor(Math.max(0, q) / 5) * 5;
      }
      if (clipsFilters.minDuration > dur) {
        const giantFlybyPass =
          clipsFilters.keepRareShort &&
          isGiantFlybyEncounter(enc) &&
          q >= clipsFilters.minQuality;
        const rarePass =
          clipsFilters.keepRareShort &&
          isRareEncounter(enc) &&
          q >= Math.max(clipsFilters.minQuality, RARE_SHORT_MIN_QUALITY);
        if (!giantFlybyPass && !rarePass) {
          clipsFilters.minDuration = 0;
        }
      }
      if (clipsFilters.typeFilter !== "all" && !classifyOrganismTypes(enc).has(clipsFilters.typeFilter)) {
        clipsFilters.typeFilter = "all";
      }
      if (clipsFilters.objectiveFilter !== "all" && obj !== clipsFilters.objectiveFilter) {
        clipsFilters.objectiveFilter = "all";
      }
      saveClipsFilterState(clipsFilters);
      syncClipsFilterUi();
    }
    switchTab("clips");
    renderClipsList();
    selectClip(encId, true);
  }

  function getFilteredSortedClips() {
    return filterAndSortEncounters(allEncounters, clipsFilters);
  }

  function renderClipsList() {
    if (!el.clipsList) return;
    const list = getFilteredSortedClips();
    const cleanTotal = allEncounters.filter((e) => !isArtifactEncounter(e)).length;

    updateTypePillCounts();

    if (el.clipsSummary) {
      if (!encountersLoaded) {
        el.clipsSummary.textContent = "Loading\u2026";
      } else if (cleanTotal === 0) {
        el.clipsSummary.textContent = "0 clips";
      } else if (list.length === cleanTotal) {
        el.clipsSummary.textContent = `Showing all ${cleanTotal} clip${cleanTotal === 1 ? "" : "s"}`;
      } else {
        const hidden = cleanTotal - list.length;
        const onlyQualityOrLen =
          clipsFilters.typeFilter === "all" && clipsFilters.objectiveFilter === "all";
        const suffix = onlyQualityOrLen ? "short/lower-Q hidden" : "hidden";
        el.clipsSummary.textContent = `Showing ${list.length} of ${cleanTotal} \u00b7 ${hidden} ${suffix}`;
      }
    }

    if (!list.length) {
      el.clipsList.innerHTML = `
        <div class="inline-empty">
          <div>No specimen clips match these filters.</div>
          <div class="inline-empty-actions">
            <button type="button" class="filter-pill" data-empty-action="curated">Reset to Curated</button>
            <button type="button" class="filter-pill" data-empty-action="all">Show All Clips</button>
          </div>
        </div>
      `;
      const curatedBtn = el.clipsList.querySelector('[data-empty-action="curated"]');
      const allBtn = el.clipsList.querySelector('[data-empty-action="all"]');
      if (curatedBtn) {
        curatedBtn.addEventListener("click", () => {
          clipsFilters = sanitizeClipsFilterState(PRESET_FILTER_STATES.curated);
          applyClipsFilterChange();
        });
      }
      if (allBtn) {
        allBtn.addEventListener("click", () => {
          clipsFilters = sanitizeClipsFilterState(PRESET_FILTER_STATES.all);
          applyClipsFilterChange();
        });
      }
      updateClipNavButtons(list);
      return;
    }

    el.clipsList.innerHTML = "";
    for (const enc of list) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = `clip-card${enc.id === selectedClipId ? " active" : ""}`;
      card.dataset.encId = enc.id;
      card.setAttribute("role", "listitem");

      const title = formatSpecimenTitle(enc);
      const qual = Math.round(Number(enc.quality_score || 0));
      const uniq = enc.uniqueness_score != null ? Math.round(Number(enc.uniqueness_score)) : null;
      const dur = formatDuration(enc.duration_s);
      const obj = formatObjective(enc.objective);
      const ts = formatTimestamp(enc.started_at, true);
      const tripod = hasTripodTag(enc);
      const rare = isRareEncounter(enc);
      const macro = hasMacroRevealTag(enc);
      const flyby = isGiantFlybyEncounter(enc);
      const note = String(enc.agent_notes || "").trim();
      const thumbUrl = `/api/encounters/${encodeURIComponent(enc.id)}/thumbnail?kind=crop`;

      card.innerHTML = `
        <div class="clip-card-thumb-wrap">
          <img class="clip-card-thumb" src="${thumbUrl}" alt="${escapeHtml(title)}" loading="lazy" decoding="async" />
          <span class="clip-card-dur mono">${escapeHtml(dur)}</span>
        </div>
        <div class="clip-card-body">
          <div class="clip-card-top">
            <span class="clip-card-title">${escapeHtml(title)}</span>
            ${ts ? `<span class="clip-card-time mono">${escapeHtml(ts)}</span>` : ""}
          </div>
          <div class="clip-card-pills">
            <span class="badge-pill badge-quality mono" title="Self-calibrating Quality v2 (craft + rarity)">Q:${qual}</span>
            ${uniq != null ? `<span class="badge-pill badge-neutral mono" title="Corpus Uniqueness & Rarity (0-100)">U:${uniq}</span>` : ""}
            <span class="badge-pill badge-neutral mono">${escapeHtml(obj)}</span>
            ${enc.starred ? `<span class="badge-pill badge-star" title="Featured showcase clip">&#9733;</span>` : ""}
            ${flyby ? `<span class="badge-pill badge-flyby" title="Sharp giant swimmer flyby">FLYBY</span>` : ""}
            ${rare && !macro && !flyby ? `<span class="badge-pill badge-rare" title="Rare organism or notable behavior">RARE</span>` : ""}
            ${macro ? `<span class="badge-pill badge-macro" title="40x Macro Reveal sequence">MACRO</span>` : ""}
            ${tripod ? `<span class="badge-pill badge-tripod">TRIPOD</span>` : ""}
          </div>
          ${note ? `<div class="clip-card-note">${escapeHtml(note)}</div>` : ""}
        </div>
      `;

      attachEncounterThumbFallback(card.querySelector("img"), enc.id);
      card.addEventListener("click", () => {
        selectClip(enc.id, true);
        if (window.innerWidth <= 820 && el.clipPlayerCard) {
          el.clipPlayerCard.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
      el.clipsList.appendChild(card);
    }

    updateClipNavButtons(list);
  }

  function updateClipNavButtons(list) {
    const idx = list.findIndex((e) => e.id === selectedClipId);
    if (el.clipPrevBtn) el.clipPrevBtn.disabled = idx <= 0;
    if (el.clipNextBtn) el.clipNextBtn.disabled = idx < 0 || idx >= list.length - 1;
  }

  function readClipLoopPref() {
    try {
      const saved = window.localStorage.getItem(CLIP_LOOP_STORAGE_KEY);
      if (saved === "0" || saved === "false") return false;
    } catch (_) {}
    return true;
  }

  function saveClipLoopPref(enabled) {
    try {
      window.localStorage.setItem(CLIP_LOOP_STORAGE_KEY, enabled ? "1" : "0");
    } catch (_) {}
  }

  function clearClipLoopFallback() {
    if (clipLoopFallbackTimer) {
      clearTimeout(clipLoopFallbackTimer);
      clipLoopFallbackTimer = null;
    }
    clipLoopActiveEndTime = NaN;
  }

  function applyClipLoopState() {
    if (el.clipVideo) {
      el.clipVideo.loop = clipLoopEnabled;
    }
    if (el.clipLoopBtn) {
      el.clipLoopBtn.classList.toggle("active", clipLoopEnabled);
      el.clipLoopBtn.setAttribute("aria-pressed", String(clipLoopEnabled));
    }
  }

  function handleClipEnded() {
    if (!clipLoopEnabled || !selectedClipId || !el.clipVideo || activeTab !== "clips") return;
    const vid = el.clipVideo;
    const token = ++clipLoopToken;
    const expectedClipId = selectedClipId;
    const clipUrl = `/api/encounters/${encodeURIComponent(expectedClipId)}/video`;
    const endTime = Number(vid.duration);
    clearClipLoopFallback();
    clipLoopActiveEndTime = endTime;

    const reloadAndPlay = () => {
      clearClipLoopFallback();
      if (
        token !== clipLoopToken ||
        !clipLoopEnabled ||
        activeTab !== "clips" ||
        selectedClipId !== expectedClipId ||
        !el.clipVideo
      ) {
        return;
      }
      el.clipVideo.loop = clipLoopEnabled;
      el.clipVideo.src = clipUrl;
      el.clipVideo.load();
      applyPlaybackSpeed();
      el.clipVideo.play().catch(() => {});
    };

    try {
      vid.currentTime = 0;
    } catch (_) {}
    vid.loop = clipLoopEnabled;
    applyPlaybackSpeed();

    const playPromise = vid.play();
    if (playPromise && typeof playPromise.catch === "function") {
      playPromise.catch(() => {
        reloadAndPlay();
      });
    }

    // Fallback for OpenCV VP8 .webm clips lacking cue tables where currentTime = 0 fails to advance
    clipLoopFallbackTimer = setTimeout(() => {
      clipLoopFallbackTimer = null;
      if (
        token !== clipLoopToken ||
        !clipLoopEnabled ||
        activeTab !== "clips" ||
        selectedClipId !== expectedClipId
      ) {
        return;
      }
      const stillAtEnd =
        Number.isFinite(endTime) && endTime > 0.3 && vid.currentTime >= endTime - 0.12;
      const didAdvance = !vid.ended && !vid.paused && vid.currentTime > 0.04 && !stillAtEnd;
      if (!didAdvance) {
        reloadAndPlay();
      }
    }, 450);
  }

  function setClipBuffering(visible) {
    if (el.clipVideoBuffering) {
      el.clipVideoBuffering.classList.toggle("hidden", !visible);
    }
  }

  function applyPlaybackSpeed() {
    if (el.clipVideo) {
      el.clipVideo.playbackRate = playbackSpeed;
    }
    el.speedBtns.forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.speed) === playbackSpeed);
    });
  }

  function selectClip(encId, autoplay = false, forceReload = false) {
    const enc = allEncounters.find((e) => e.id === encId);
    if (!enc) return;

    const videoUrl = `/api/encounters/${encodeURIComponent(enc.id)}/video`;
    const isSameClip =
      !forceReload &&
      selectedClipId === enc.id &&
      el.clipVideo &&
      el.clipVideo.getAttribute("src") === videoUrl &&
      !el.clipVideo.error;

    if (isSameClip) {
      if (autoplay) {
        if (el.clipVideo.ended) {
          try { el.clipVideo.currentTime = 0; } catch (_) {}
        }
        applyPlaybackSpeed();
        el.clipVideo.play().catch(() => {});
      }
      return;
    }

    clipLoopToken++;
    clearClipLoopFallback();
    selectedClipId = enc.id;

    // Highlight active card without rebuilding full DOM
    if (el.clipsList) {
      el.clipsList.querySelectorAll(".clip-card").forEach((card) => {
        card.classList.toggle("active", card.dataset.encId === selectedClipId);
      });
    }
    updateClipNavButtons(getFilteredSortedClips());

    const title = formatSpecimenTitle(enc);
    const qual = Math.round(Number(enc.quality_score || 0));
    const smooth = enc.smoothness_score != null ? Math.round(Number(enc.smoothness_score)) : null;
    const dur = formatDuration(enc.duration_s);
    const obj = formatObjective(enc.objective);
    const ts = formatTimestamp(enc.started_at, false);
    const tripod = hasTripodTag(enc);
    const rare = isRareEncounter(enc);
    const macro = hasMacroRevealTag(enc);
    const flyby = isGiantFlybyEncounter(enc);
    const diam = Number(enc.equiv_diam_um);
    const speed = Number(enc.avg_speed_um_s);
    const maxSharp = Number(enc.max_sharp_microbes);
    const note = String(enc.agent_notes || "").trim();
    const tags = parseBehaviorTags(enc.behavior_tags).filter((t) => t !== "cinema_tripod_fixed");

    if (el.clipTitle) el.clipTitle.textContent = title;
    if (el.clipTimestamp) el.clipTimestamp.textContent = ts || enc.id;

    if (el.clipBadges) {
      el.clipBadges.innerHTML = [
        `<span class="badge-pill badge-quality mono">Q:${qual}</span>`,
        enc.starred ? `<span class="badge-pill badge-star">&#9733; Featured</span>` : "",
        flyby ? `<span class="badge-pill badge-flyby">FLYBY</span>` : "",
        rare && !macro && !flyby ? `<span class="badge-pill badge-rare">RARE</span>` : "",
        macro ? `<span class="badge-pill badge-macro">MACRO</span>` : "",
        tripod ? `<span class="badge-pill badge-tripod">TRIPOD</span>` : "",
        `<span class="badge-pill badge-neutral mono">${escapeHtml(obj)}</span>`,
      ]
        .filter(Boolean)
        .join("");
    }

    if (el.clipMetricsRow) {
      const chips = [
        { k: "Duration", v: dur },
        Number.isFinite(diam) && diam > 0 ? { k: "Size", v: `${Math.round(diam)} \u00b5m` } : null,
        Number.isFinite(speed) && speed > 0 ? { k: "Speed", v: `${speed.toFixed(1)} \u00b5m/s` } : null,
        smooth !== null ? { k: "Smoothness", v: `${smooth}` } : null,
        Number.isFinite(maxSharp) && maxSharp >= 2 ? { k: "In Focus", v: `${maxSharp} microbes` } : null,
      ].filter(Boolean);

      el.clipMetricsRow.innerHTML = chips
        .map(
          (m) => `
            <span class="metric-chip">
              <span class="metric-chip-k">${escapeHtml(m.k)}</span>
              <span class="metric-chip-v">${escapeHtml(m.v)}</span>
            </span>
          `
        )
        .join("");
    }

    if (el.clipNotes) {
      if (note) {
        el.clipNotes.textContent = note;
        el.clipNotes.classList.remove("hidden");
      } else {
        el.clipNotes.textContent = "";
        el.clipNotes.classList.add("hidden");
      }
    }

    if (el.clipTags) {
      if (tags.length) {
        el.clipTags.innerHTML = tags
          .map((t) => `<span class="behavior-tag">${escapeHtml(prettifyTag(t))}</span>`)
          .join("");
        el.clipTags.classList.remove("hidden");
      } else {
        el.clipTags.innerHTML = "";
        el.clipTags.classList.add("hidden");
      }
    }

    if (el.clipDownloadBtn) {
      el.clipDownloadBtn.href = `${videoUrl}?download=1`;
      el.clipDownloadBtn.setAttribute("download", "");
      el.clipDownloadBtn.classList.remove("disabled-link");
      el.clipDownloadBtn.setAttribute("aria-disabled", "false");
    }

    if (el.clipVideoEmpty) el.clipVideoEmpty.classList.add("hidden");
    if (el.clipVideoError) el.clipVideoError.classList.add("hidden");

    if (el.clipVideo) {
      setClipBuffering(true);
      el.clipVideo.poster = `/api/encounters/${encodeURIComponent(enc.id)}/thumbnail?kind=frame`;
      el.clipVideo.loop = clipLoopEnabled;
      el.clipVideo.preload = "auto";
      el.clipVideo.src = videoUrl;
      el.clipVideo.load();
      applyClipLoopState();
      applyPlaybackSpeed();
      if (autoplay) {
        el.clipVideo.play().catch(() => {});
      }
    }
  }

  function stepClip(delta) {
    const list = getFilteredSortedClips();
    const idx = list.findIndex((e) => e.id === selectedClipId);
    if (idx < 0) return;
    const next = list[idx + delta];
    if (next) selectClip(next.id, true);
  }

  // ========================================================================
  // Slide Maps (Interactive Pinch/Drag/Wheel Pan & Zoom + Non-Destructive Looks)
  // ========================================================================
  function extractScanGrid(sc) {
    if (Array.isArray(sc?.grid) && sc.grid.length >= 2) {
      return `${sc.grid[0]}\u00d7${sc.grid[1]}`;
    }
    if (sc?.cols && sc?.rows) {
      return `${sc.cols}\u00d7${sc.rows}`;
    }
    return "";
  }

  function extractScanDimensions(sc) {
    const w = Number(sc?.width_px || sc?.width || 0);
    const h = Number(sc?.height_px || sc?.height || 0);
    const mp = Number(sc?.megapixels || (w > 0 && h > 0 ? (w * h) / 1e6 : 0));
    return { w, h, mp };
  }

  function scanSupportsRawLooks(sc) {
    if (!sc) return false;
    if (sc.has_raw === false || sc.raw_captured === false) return false;
    return true;
  }

  function isUsableScan(sc) {
    if (!sc || !sc.id) return false;
    const st = String(sc.status || "").toLowerCase();
    if (st === "running" || st === "aborted" || st === "error" || st === "failed") return false;
    return true;
  }

  async function loadScans() {
    try {
      const res = await fetch("/api/scans/status", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      if (el.mapsRunningPill && el.mapsRunningText) {
        const running = Boolean(data?.running);
        el.mapsRunningPill.classList.toggle("hidden", !running);
        if (running) {
          const pct = Math.round(Number(data?.progress_pct || 0));
          const idx = Number(data?.tile_idx || 0);
          const tot = Number(data?.total_tiles || 0);
          el.mapsRunningText.textContent = tot > 0 ? `Scanning ${idx}/${tot} (${pct}%)` : "Scanning slide\u2026";
        }
      }

      const rawList = Array.isArray(data?.scans)
        ? data.scans
        : Array.isArray(data?.history)
          ? data.history
          : [];
      allScans = rawList.filter(isUsableScan);
      scansLoaded = true;

      setBadgeCount(el.desktopBadgeMaps, el.mobileBadgeMaps, allScans.length);
      if (el.mapsCountLabel) {
        el.mapsCountLabel.textContent = `${allScans.length}`;
      }

      renderMapsList();

      if (allScans.length === 0) {
        if (el.mapEmpty && el.mapEmptyText) {
          el.mapEmpty.classList.remove("hidden");
          el.mapEmptyText.textContent = "No slide mosaics captured yet.";
        }
        if (el.mapImg) el.mapImg.classList.add("hidden");
        setMapLoadingPill(false);
        setMapResStatus("");
        setMapControlsDisabled(true);
      } else if (!selectedScanId || !allScans.some((s) => s.id === selectedScanId)) {
        selectScan(allScans[0].id);
      }
    } catch (_) {
      if (!scansLoaded && el.mapEmptyText) {
        el.mapEmptyText.textContent = "Unable to load slide maps right now.";
      }
    }
  }

  function setMapControlsDisabled(disabled) {
    el.mapLookPills.forEach((btn) => {
      btn.disabled = disabled;
    });
    [el.mapZoomIn, el.mapZoomOut, el.mapZoomNative, el.mapZoomFit].forEach((btn) => {
      if (btn) btn.disabled = disabled;
    });
    [el.mapOpenFullBtn, el.mapDownloadBtn].forEach((a) => {
      if (!a) return;
      a.classList.toggle("disabled-link", disabled);
      a.setAttribute("aria-disabled", String(disabled));
      if (disabled) a.href = "#";
    });
  }

  function renderMapsList() {
    if (!el.mapsList) return;
    if (!allScans.length) {
      el.mapsList.innerHTML = `<div class="inline-empty" style="width:100%;">No stitched slide maps available yet.</div>`;
      return;
    }

    el.mapsList.innerHTML = "";
    for (const sc of allScans) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `map-card${sc.id === selectedScanId ? " active" : ""}`;
      btn.dataset.scanId = sc.id;
      btn.setAttribute("role", "listitem");

      const obj = formatObjective(sc.objective);
      const { mp } = extractScanDimensions(sc);
      const grid = extractScanGrid(sc);
      const ts = formatTimestamp(sc.completed_at || sc.created_at, true) || sc.id.replace(/^scan_/, "");
      const thumbLook = sc.look_mode && sc.look_mode !== "raw" ? sc.look_mode : "darkfield";
      const thumbUrl = `/api/scans/${encodeURIComponent(sc.id)}/image?preview=true&look=${encodeURIComponent(thumbLook)}`;

      const subParts = [obj];
      if (mp > 0) subParts.push(`${mp.toFixed(1)} MP`);
      if (grid) subParts.push(`${grid} tiles`);

      btn.innerHTML = `
        <img class="map-card-thumb" src="${thumbUrl}" alt="${escapeHtml(ts)}" loading="lazy" decoding="async" />
        <div class="map-card-body">
          <div class="map-card-title">${escapeHtml(ts)}</div>
          <div class="map-card-sub mono">${escapeHtml(subParts.join(" \u00b7 "))}</div>
        </div>
      `;

      btn.addEventListener("click", () => selectScan(sc.id));
      el.mapsList.appendChild(btn);
    }
  }

  function selectScan(scanId) {
    const sc = allScans.find((s) => s.id === scanId);
    if (!sc) return;

    selectedScanId = sc.id;
    mapHasUserInteracted = false;

    if (el.mapsList) {
      el.mapsList.querySelectorAll(".map-card").forEach((card) => {
        card.classList.toggle("active", card.dataset.scanId === selectedScanId);
      });
    }

    const canSwitchLooks = scanSupportsRawLooks(sc);
    if (el.mapLookPillsWrap) {
      el.mapLookPillsWrap.classList.toggle("hidden", !canSwitchLooks);
    }

    const scLook = sc.look_mode ? String(sc.look_mode).toLowerCase() : "";
    const scObj = sc.objective ? String(sc.objective).toLowerCase() : "";
    const defaultLook = scLook && scLook !== "raw" && LOOK_LABELS[scLook]
      ? scLook
      : (scObj === "40x" || scObj === "100x" ? "raw_wb" : "darkfield");

    const ts = formatTimestamp(sc.completed_at || sc.created_at, false) || sc.id;
    const obj = formatObjective(sc.objective);
    const { w, h, mp } = extractScanDimensions(sc);
    const grid = extractScanGrid(sc);
    const mm = Array.isArray(sc.physical_mm) && sc.physical_mm.length >= 2
      ? `${sc.physical_mm[0]}\u00d7${sc.physical_mm[1]} mm`
      : "";

    if (el.mapActiveTitle) {
      el.mapActiveTitle.textContent = `Slide Mosaic \u00b7 ${ts}`;
    }
    if (el.mapActiveSpecs) {
      const specs = [obj];
      if (mp > 0) specs.push(`${mp.toFixed(1)} MP`);
      if (w > 0 && h > 0) specs.push(`${w}\u00d7${h}`);
      if (grid) specs.push(`${grid} grid`);
      if (mm) specs.push(mm);
      el.mapActiveSpecs.textContent = specs.join(" \u00b7 ");
    }

    loadMapLook(sc, defaultLook, true);
    loadPublicMapSpecimens(sc.id);
  }

  async function loadPublicMapSpecimens(scanId) {
    publicMapSpecimens = [];
    activePublicSpecimen = null;
    updatePublicReticle();
    if (!el.mapSpecimensPanel || !el.mapSpecimensList) return;
    el.mapSpecimensPanel.classList.add("hidden");
    el.mapSpecimensList.innerHTML = "";
    try {
      const resp = await fetch(`/api/scans/${encodeURIComponent(scanId)}/specimens`, { cache: "no-store" });
      if (!resp.ok) return;
      const data = await resp.json();
      if (selectedScanId !== scanId) return;
      publicMapSpecimens = Array.isArray(data.specimens) ? data.specimens : [];
      if (!publicMapSpecimens.length) return;
      if (el.mapSpecimensCount) el.mapSpecimensCount.textContent = `${publicMapSpecimens.length}`;
      el.mapSpecimensPanel.classList.remove("hidden");
      renderPublicMapSpecimens(scanId);
    } catch (_err) {
      // Read-only best effort
    }
  }

  function renderPublicMapSpecimens(scanId) {
    if (!el.mapSpecimensList) return;
    el.mapSpecimensList.innerHTML = "";
    for (const sp of publicMapSpecimens) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `public-spec-card${activePublicSpecimen && activePublicSpecimen.id === sp.id ? " active" : ""}`;
      btn.setAttribute("role", "listitem");
      const cropUrl = `/api/scans/${encodeURIComponent(scanId)}/specimen-crop?norm_x=${Number(sp.norm_x).toFixed(5)}&norm_y=${Number(sp.norm_y).toFixed(5)}&span_um=190`;
      const badge = sp.source === "map" ? "MAP ID" : (sp.quality_score ? `Q:${Math.round(sp.quality_score)}` : "LIVE ID");
      const sz = sp.size_um ? `${Math.round(sp.size_um)} \u00b5m` : "";
      btn.innerHTML = `
        <img class="public-spec-thumb" src="${cropUrl}" alt="${escapeHtml(sp.label || "Specimen")}" loading="lazy" decoding="async" />
        <div class="public-spec-body">
          <div class="public-spec-title">${escapeHtml(sp.label || "Confirmed Specimen")}</div>
          <div class="public-spec-sub mono">${escapeHtml([badge, sp.group || "", sz].filter(Boolean).join(" \u00b7 "))}</div>
        </div>
      `;
      btn.addEventListener("click", () => focusPublicSpecimen(sp, scanId));
      el.mapSpecimensList.appendChild(btn);
    }
  }

  function focusPublicSpecimen(sp, scanId) {
    activePublicSpecimen = sp;
    renderPublicMapSpecimens(scanId);
    if (!el.mapViewport || !el.mapImg || !el.mapImg.naturalWidth) {
      updatePublicReticle();
      return;
    }
    const vw = el.mapViewport.clientWidth;
    const vh = el.mapViewport.clientHeight;
    const iw = el.mapImg.naturalWidth;
    const ih = el.mapImg.naturalHeight;
    const maxScale = Math.max(mapView.fitScale * 36, 3.0);
    const targetScale = mapIsFullRes
      ? Math.min(maxScale, Math.max(mapView.fitScale * 2.5, 0.85))
      : Math.min(maxScale, Math.max(mapView.fitScale * 5.2, 1.5));
    mapHasUserInteracted = true;
    mapView.scale = targetScale;
    mapView.tx = vw * 0.5 - Number(sp.norm_x) * iw * targetScale;
    mapView.ty = vh * 0.5 - Number(sp.norm_y) * ih * targetScale;
    applyMapTransform();
  }

  function updatePublicReticle() {
    if (!el.mapSpecReticle) return;
    if (!activePublicSpecimen || !el.mapImg || !el.mapImg.naturalWidth || el.mapImg.classList.contains("hidden")) {
      el.mapSpecReticle.classList.add("hidden");
      return;
    }
    const x = mapView.tx + Number(activePublicSpecimen.norm_x) * el.mapImg.naturalWidth * mapView.scale;
    const y = mapView.ty + Number(activePublicSpecimen.norm_y) * el.mapImg.naturalHeight * mapView.scale;
    el.mapSpecReticle.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
    if (el.mapSpecReticleTag) {
      el.mapSpecReticleTag.textContent = activePublicSpecimen.label || "Specimen";
    }
    el.mapSpecReticle.classList.remove("hidden");
  }

  function setMapResStatus(text, mode = "") {
    if (!el.mapResStatus) return;
    if (!text) {
      el.mapResStatus.textContent = "";
      el.mapResStatus.classList.add("hidden");
      el.mapResStatus.classList.remove("is-upgrading", "is-fullres");
      return;
    }
    el.mapResStatus.textContent = text;
    el.mapResStatus.classList.remove("hidden", "is-upgrading", "is-fullres");
    if (mode === "upgrading") el.mapResStatus.classList.add("is-upgrading");
    else if (mode === "fullres") el.mapResStatus.classList.add("is-fullres");
  }

  function setMapLoadingPill(visible, text = "", upgrading = false) {
    if (!el.mapLoadingPill) return;
    if (text && el.mapLoadingText) el.mapLoadingText.textContent = text;
    el.mapLoadingPill.classList.toggle("hidden", !visible);
    el.mapLoadingPill.classList.toggle("is-upgrading", Boolean(visible && upgrading));
  }

  function swapMapImageSrc(url, onReady) {
    if (!el.mapImg) return;
    const currentAttr = el.mapImg.getAttribute("src") || "";
    if (currentAttr === url && el.mapImg.complete && el.mapImg.naturalWidth > 0) {
      el.mapImg.onload = null;
      onReady();
      return;
    }
    el.mapImg.onload = () => {
      el.mapImg.onload = null;
      onReady();
    };
    el.mapImg.src = url;
  }

  function startMapFullResUpgrade(sc, validLook, reqToken, fullUrl) {
    if (reqToken !== mapReqToken || !el.mapImg) return;
    pendingMapFullUpgrade = null;
    setMapLoadingPill(true, "Upgrading to full resolution\u2026", true);
    setMapResStatus("Upgrading to full resolution\u2026", "upgrading");

    const hi = new Image();
    hi.decoding = "async";

    hi.onload = () => {
      if (reqToken !== mapReqToken || !el.mapImg) return;
      const oldW = el.mapImg.naturalWidth || 0;
      const newW = hi.naturalWidth || 0;
      const newH = hi.naturalHeight || 0;

      swapMapImageSrc(fullUrl, () => {
        if (reqToken !== mapReqToken || !el.mapImg) return;
        mapIsFullRes = true;
        setMapLoadingPill(false);

        if (!mapHasUserInteracted && el.mapViewport && el.mapViewport.clientWidth > 0) {
          fitMapToViewport();
        } else if (oldW > 0 && newW > 0 && oldW !== newW) {
          const ratio = oldW / newW;
          mapView.scale *= ratio;
          mapView.fitScale *= ratio;
          applyMapTransform();
        } else {
          applyMapTransform();
        }

        if (newW > 0 && newH > 0) {
          const mp = ((newW * newH) / 1e6).toFixed(1);
          setMapResStatus(`Full-Res ${newW}\u00d7${newH} (${mp} MP)`, "fullres");
        } else {
          setMapResStatus("Full-Res", "fullres");
        }
      });
    };

    hi.onerror = () => {
      if (reqToken !== mapReqToken) return;
      setMapLoadingPill(false);
      const pw = el.mapImg?.naturalWidth || 0;
      const ph = el.mapImg?.naturalHeight || 0;
      if (pw > 0 && ph > 0) {
        setMapResStatus(`Preview ${pw}\u00d7${ph}`, "");
      } else {
        setMapResStatus("");
      }
    };

    hi.src = fullUrl;
  }

  function maybeStartPendingMapFullUpgrade() {
    if (!pendingMapFullUpgrade || activeTab !== "maps") return;
    const job = pendingMapFullUpgrade;
    pendingMapFullUpgrade = null;
    if (job.reqToken !== mapReqToken) return;
    startMapFullResUpgrade(job.sc, job.validLook, job.reqToken, job.fullUrl);
  }

  function loadMapLook(sc, look, refit) {
    if (!sc || !el.mapImg) return;
    const reqToken = ++mapReqToken;
    const validLook = LOOK_LABELS[look] ? look : "darkfield";
    activeMapLook = validLook;
    mapIsFullRes = false;
    pendingMapFullUpgrade = null;

    setMapControlsDisabled(false);
    el.mapLookPills.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.look === validLook);
    });

    const qLook = encodeURIComponent(validLook);
    const previewUrl = `/api/scans/${encodeURIComponent(sc.id)}/image?preview=true&look=${qLook}`;
    const fullUrl = `/api/scans/${encodeURIComponent(sc.id)}/image?preview=false&look=${qLook}`;

    if (el.mapOpenFullBtn) {
      el.mapOpenFullBtn.href = fullUrl;
    }
    if (el.mapDownloadBtn) {
      el.mapDownloadBtn.href = `${fullUrl}&download=1`;
      el.mapDownloadBtn.setAttribute("download", `${safeFilename(sc.id)}_${validLook}_full.jpg`);
    }

    setMapLoadingPill(true, `Loading ${formatLookName(validLook)}\u2026`, false);
    setMapResStatus("Loading preview\u2026", "upgrading");

    const loader = new Image();
    loader.decoding = "async";

    loader.onload = () => {
      if (reqToken !== mapReqToken || !el.mapImg) return;
      const oldW = el.mapImg.naturalWidth || 0;
      const newW = loader.naturalWidth || 0;

      swapMapImageSrc(previewUrl, () => {
        if (reqToken !== mapReqToken || !el.mapImg) return;
        el.mapImg.classList.remove("hidden");
        if (el.mapEmpty) el.mapEmpty.classList.add("hidden");

        if (refit || !oldW) {
          if (el.mapViewport && el.mapViewport.clientWidth > 0) {
            fitMapToViewport();
          } else {
            requestAnimationFrame(() => {
              if (reqToken !== mapReqToken) return;
              if (!mapHasUserInteracted) fitMapToViewport();
            });
          }
        } else if (oldW > 0 && newW > 0 && oldW !== newW) {
          const ratio = oldW / newW;
          mapView.scale *= ratio;
          mapView.fitScale *= ratio;
          applyMapTransform();
        } else {
          applyMapTransform();
        }

        if (activeTab === "maps") {
          startMapFullResUpgrade(sc, validLook, reqToken, fullUrl);
        } else {
          setMapLoadingPill(false);
          setMapResStatus("");
          pendingMapFullUpgrade = { sc, validLook, reqToken, fullUrl };
        }
      });
    };

    loader.onerror = () => {
      if (reqToken !== mapReqToken) return;
      setMapLoadingPill(false);
      setMapResStatus("");
      if (el.mapEmpty && el.mapEmptyText && el.mapImg.classList.contains("hidden")) {
        el.mapEmpty.classList.remove("hidden");
        el.mapEmptyText.textContent = "Slide map image could not be loaded.";
      }
    };

    loader.src = previewUrl;
  }

  function applyMapTransform() {
    if (!el.mapImg || !el.mapViewport) return;
    const vw = el.mapViewport.clientWidth;
    const vh = el.mapViewport.clientHeight;
    const iw = el.mapImg.naturalWidth;
    const ih = el.mapImg.naturalHeight;

    if (vw > 0 && vh > 0 && iw > 0 && ih > 0) {
      const scaledW = iw * mapView.scale;
      const scaledH = ih * mapView.scale;
      const margin = 48;

      if (scaledW <= vw) {
        mapView.tx = (vw - scaledW) * 0.5;
      } else {
        mapView.tx = Math.min(margin, Math.max(vw - scaledW - margin, mapView.tx));
      }

      if (scaledH <= vh) {
        mapView.ty = (vh - scaledH) * 0.5;
      } else {
        mapView.ty = Math.min(margin, Math.max(vh - scaledH - margin, mapView.ty));
      }
    }

    el.mapImg.style.transform = `translate3d(${mapView.tx.toFixed(2)}px, ${mapView.ty.toFixed(2)}px, 0) scale(${mapView.scale.toFixed(5)})`;

    if (el.mapZoomReadout && mapView.fitScale > 0) {
      const fitPct = Math.round((mapView.scale / mapView.fitScale) * 100);
      if (mapIsFullRes) {
        const nativePct = Math.round(mapView.scale * 100);
        el.mapZoomReadout.textContent =
          Math.abs(nativePct - 100) <= 1 ? `${fitPct}% \u00b7 1:1` : `${fitPct}% \u00b7 ${nativePct}% px`;
      } else {
        el.mapZoomReadout.textContent = `${fitPct}%`;
      }
    }
    if (el.mapZoomNative) {
      const isNative = mapIsFullRes && Math.abs(mapView.scale - 1.0) <= 0.035;
      el.mapZoomNative.classList.toggle("active", isNative);
    }
    if (el.mapZoomFit && mapView.fitScale > 0) {
      const isFit = Math.abs(mapView.scale - mapView.fitScale) / mapView.fitScale <= 0.03;
      el.mapZoomFit.classList.toggle("active", isFit);
    }
    updatePublicReticle();
  }

  function fitMapToViewport() {
    if (!el.mapViewport || !el.mapImg) return;
    const vw = el.mapViewport.clientWidth;
    const vh = el.mapViewport.clientHeight;
    const iw = el.mapImg.naturalWidth;
    const ih = el.mapImg.naturalHeight;
    if (!vw || !vh || !iw || !ih) return;

    const pad = vw <= 820 ? 12 : 24;
    const fit = Math.min((vw - pad * 2) / iw, (vh - pad * 2) / ih);
    mapView.fitScale = Math.max(0.005, fit);
    mapView.scale = mapView.fitScale;
    mapView.tx = (vw - iw * mapView.scale) * 0.5;
    mapView.ty = (vh - ih * mapView.scale) * 0.5;
    applyMapTransform();
  }

  function zoomMapAt(factor, anchorX, anchorY) {
    if (!el.mapViewport || !el.mapImg || !el.mapImg.naturalWidth) return;
    mapHasUserInteracted = true;
    const minScale = Math.min(mapView.fitScale * 0.65, 0.5);
    const maxScale = Math.max(mapView.fitScale * 36, 3.0);
    const nextScale = Math.min(maxScale, Math.max(minScale, mapView.scale * factor));
    const ratio = nextScale / mapView.scale;
    mapView.tx = anchorX - (anchorX - mapView.tx) * ratio;
    mapView.ty = anchorY - (anchorY - mapView.ty) * ratio;
    mapView.scale = nextScale;
    applyMapTransform();
  }

  function zoomMapToNative() {
    if (!el.mapViewport || !el.mapImg || !el.mapImg.naturalWidth) return;
    const vp = el.mapViewport;
    const cx = vp.clientWidth * 0.5;
    const cy = vp.clientHeight * 0.5;
    let targetScale = 1.0;
    if (!mapIsFullRes) {
      const sc = allScans.find((s) => s.id === selectedScanId);
      const { w } = extractScanDimensions(sc);
      if (w > el.mapImg.naturalWidth) {
        targetScale = w / el.mapImg.naturalWidth;
      }
    }
    const factor = targetScale / Math.max(1e-6, mapView.scale);
    zoomMapAt(factor, cx, cy);
  }

  function setupMapInteractions() {
    const vp = el.mapViewport;
    if (!vp) return;

    // Mouse drag pan
    let mouseDragging = false;
    let lastMouseX = 0;
    let lastMouseY = 0;

    vp.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || !el.mapImg.naturalWidth) return;
      if (e.target.closest(".map-zoom-controls")) return;
      mouseDragging = true;
      mapHasUserInteracted = true;
      lastMouseX = e.clientX;
      lastMouseY = e.clientY;
      vp.classList.add("is-dragging");
    });

    window.addEventListener("mousemove", (e) => {
      if (!mouseDragging) return;
      mapView.tx += e.clientX - lastMouseX;
      mapView.ty += e.clientY - lastMouseY;
      lastMouseX = e.clientX;
      lastMouseY = e.clientY;
      applyMapTransform();
    });

    window.addEventListener("mouseup", () => {
      if (!mouseDragging) return;
      mouseDragging = false;
      vp.classList.remove("is-dragging");
    });

    // Mouse wheel zoom around cursor
    vp.addEventListener(
      "wheel",
      (e) => {
        if (!el.mapImg.naturalWidth) return;
        e.preventDefault();
        const rect = vp.getBoundingClientRect();
        const cx = e.clientX - rect.left;
        const cy = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        zoomMapAt(factor, cx, cy);
      },
      { passive: false }
    );

    // Double-click quick zoom / reset
    vp.addEventListener("dblclick", (e) => {
      if (!el.mapImg.naturalWidth) return;
      if (e.target.closest(".map-zoom-controls")) return;
      const rect = vp.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      const resetThreshold = mapIsFullRes ? Math.max(0.95, mapView.fitScale * 3.5) : mapView.fitScale * 2.4;
      if (mapView.scale >= resetThreshold) {
        mapHasUserInteracted = false;
        fitMapToViewport();
      } else {
        zoomMapAt(2.2, cx, cy);
      }
    });

    // Touch 1-finger pan + 2-finger pinch-to-zoom & pan
    let touchMode = "none"; // "pan" | "pinch" | "none"
    let lastTouchX = 0;
    let lastTouchY = 0;
    let lastPinchDist = 0;
    let lastPinchMidX = 0;
    let lastPinchMidY = 0;
    let lastTapTime = 0;

    function touchMetrics(touches) {
      const rect = vp.getBoundingClientRect();
      const x1 = touches[0].clientX - rect.left;
      const y1 = touches[0].clientY - rect.top;
      const x2 = touches[1].clientX - rect.left;
      const y2 = touches[1].clientY - rect.top;
      return {
        dist: Math.hypot(x2 - x1, y2 - y1),
        midX: (x1 + x2) * 0.5,
        midY: (y1 + y2) * 0.5,
      };
    }

    vp.addEventListener(
      "touchstart",
      (e) => {
        if (!el.mapImg.naturalWidth) return;
        if (e.target.closest(".map-zoom-controls")) return;
        e.preventDefault();

        if (e.touches.length === 1) {
          const now = Date.now();
          const rect = vp.getBoundingClientRect();
          const tx = e.touches[0].clientX - rect.left;
          const ty = e.touches[0].clientY - rect.top;

          if (now - lastTapTime < 280) {
            lastTapTime = 0;
            const resetThreshold = mapIsFullRes ? Math.max(0.95, mapView.fitScale * 3.5) : mapView.fitScale * 2.4;
            if (mapView.scale >= resetThreshold) {
              mapHasUserInteracted = false;
              fitMapToViewport();
            } else {
              zoomMapAt(2.2, tx, ty);
            }
            touchMode = "none";
            return;
          }
          lastTapTime = now;
          touchMode = "pan";
          mapHasUserInteracted = true;
          lastTouchX = e.touches[0].clientX;
          lastTouchY = e.touches[0].clientY;
        } else if (e.touches.length >= 2) {
          touchMode = "pinch";
          mapHasUserInteracted = true;
          const m = touchMetrics(e.touches);
          lastPinchDist = Math.max(1, m.dist);
          lastPinchMidX = m.midX;
          lastPinchMidY = m.midY;
        }
      },
      { passive: false }
    );

    vp.addEventListener(
      "touchmove",
      (e) => {
        if (!el.mapImg.naturalWidth || touchMode === "none") return;
        e.preventDefault();

        if (touchMode === "pan" && e.touches.length === 1) {
          const x = e.touches[0].clientX;
          const y = e.touches[0].clientY;
          mapView.tx += x - lastTouchX;
          mapView.ty += y - lastTouchY;
          lastTouchX = x;
          lastTouchY = y;
          applyMapTransform();
        } else if (e.touches.length >= 2) {
          const m = touchMetrics(e.touches);
          if (touchMode !== "pinch") {
            touchMode = "pinch";
            lastPinchDist = Math.max(1, m.dist);
            lastPinchMidX = m.midX;
            lastPinchMidY = m.midY;
            return;
          }
          const factor = m.dist / Math.max(1, lastPinchDist);
          mapView.tx += m.midX - lastPinchMidX;
          mapView.ty += m.midY - lastPinchMidY;
          zoomMapAt(factor, m.midX, m.midY);
          lastPinchDist = Math.max(1, m.dist);
          lastPinchMidX = m.midX;
          lastPinchMidY = m.midY;
        }
      },
      { passive: false }
    );

    vp.addEventListener("touchend", (e) => {
      if (e.touches.length === 1) {
        touchMode = "pan";
        lastTouchX = e.touches[0].clientX;
        lastTouchY = e.touches[0].clientY;
      } else if (e.touches.length === 0) {
        touchMode = "none";
      }
    });

    vp.addEventListener("touchcancel", () => {
      touchMode = "none";
    });

    // Floating + / - / 1:1 / Fit buttons
    if (el.mapZoomIn) {
      el.mapZoomIn.addEventListener("click", () => {
        zoomMapAt(1.38, vp.clientWidth * 0.5, vp.clientHeight * 0.5);
      });
    }
    if (el.mapZoomOut) {
      el.mapZoomOut.addEventListener("click", () => {
        zoomMapAt(1 / 1.38, vp.clientWidth * 0.5, vp.clientHeight * 0.5);
      });
    }
    if (el.mapZoomNative) {
      el.mapZoomNative.addEventListener("click", () => {
        zoomMapToNative();
      });
    }
    if (el.mapZoomFit) {
      el.mapZoomFit.addEventListener("click", () => {
        mapHasUserInteracted = false;
        fitMapToViewport();
      });
    }

    // Refit gracefully on resize / mobile orientation flip
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => {
        if (activeTab === "maps" && el.mapImg.naturalWidth > 0) {
          if (!mapHasUserInteracted) fitMapToViewport();
          else applyMapTransform();
        }
      });
      ro.observe(vp);
    }
  }

  // ========================================================================
  // Photos View (Z-Dive All-in-Focus Stills)
  // ========================================================================
  async function loadPhotos() {
    try {
      const res = await fetch("/api/photos?limit=60", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      allPhotos = Array.isArray(data?.photos) ? data.photos : [];
      photosLoaded = true;

      setBadgeCount(el.desktopBadgePhotos, el.mobileBadgePhotos, allPhotos.length);
      if (el.photosCountLabel) {
        el.photosCountLabel.textContent = allPhotos.length
          ? `${allPhotos.length} still${allPhotos.length === 1 ? "" : "s"}`
          : "";
      }

      if (allPhotos.length === 0) {
        if (el.photosEmptyState) el.photosEmptyState.classList.remove("hidden");
        if (el.photosContent) el.photosContent.classList.add("hidden");
        return;
      }

      if (el.photosEmptyState) el.photosEmptyState.classList.add("hidden");
      if (el.photosContent) el.photosContent.classList.remove("hidden");

      renderPhotosGrid();
      if (!selectedPhotoId || !allPhotos.some((p) => p.id === selectedPhotoId)) {
        selectPhoto(allPhotos[0].id);
      }
    } catch (_) {
      if (!photosLoaded) {
        if (el.photosEmptyState) el.photosEmptyState.classList.remove("hidden");
        if (el.photosContent) el.photosContent.classList.add("hidden");
      }
    }
  }

  function renderPhotosGrid() {
    if (!el.photosGrid) return;
    el.photosGrid.innerHTML = "";

    for (const p of allPhotos) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `photo-card${p.id === selectedPhotoId ? " active" : ""}`;
      btn.dataset.photoId = p.id;
      btn.setAttribute("role", "listitem");

      const look = p.look_mode || p.default_look || "darkfield";
      const thumbUrl = `/api/photos/${encodeURIComponent(p.id)}/image?variant=edf&look=${encodeURIComponent(look)}`;
      const title = String(p.note || "").trim() || formatTimestamp(p.captured_at || p.created_at, true) || p.id;
      const obj = formatObjective(p.objective);
      const ts = formatTimestamp(p.captured_at || p.created_at, true);

      btn.innerHTML = `
        <img class="photo-card-thumb" src="${thumbUrl}" alt="${escapeHtml(title)}" loading="lazy" decoding="async" />
        <div class="photo-card-body">
          <div class="photo-card-title">${escapeHtml(title)}</div>
          <div class="photo-card-sub mono">${escapeHtml(obj)}${ts ? ` \u00b7 ${escapeHtml(ts)}` : ""}</div>
        </div>
      `;

      btn.addEventListener("click", () => {
        selectPhoto(p.id);
        if (window.innerWidth <= 820 && el.photosContent) {
          el.photosContent.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
      el.photosGrid.appendChild(btn);
    }
  }

  function selectPhoto(photoId) {
    const p = allPhotos.find((item) => item.id === photoId);
    if (!p) return;

    selectedPhotoId = p.id;
    const initLook = String(p.look_mode || p.default_look || "darkfield").toLowerCase();
    activePhotoLook = ["darkfield", "raw", "dic", "rheinberg"].includes(initLook) ? initLook : "darkfield";

    if (el.photosGrid) {
      el.photosGrid.querySelectorAll(".photo-card").forEach((card) => {
        card.classList.toggle("active", card.dataset.photoId === selectedPhotoId);
      });
    }

    renderActivePhoto();
  }

  function renderActivePhoto() {
    const p = allPhotos.find((item) => item.id === selectedPhotoId);
    if (!p || !el.photoViewerImg) return;

    el.photoVariantPills.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.variant === activePhotoVariant);
    });
    el.photoLookPills.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.look === activePhotoLook);
    });

    const reqToken = ++photoReqToken;
    const url = `/api/photos/${encodeURIComponent(p.id)}/image?variant=${encodeURIComponent(activePhotoVariant)}&look=${encodeURIComponent(activePhotoLook)}`;

    if (el.photoLoadingPill) el.photoLoadingPill.classList.remove("hidden");

    const loader = new Image();
    loader.decoding = "async";
    loader.onload = () => {
      if (reqToken !== photoReqToken) return;
      el.photoViewerImg.src = url;
      if (el.photoLoadingPill) el.photoLoadingPill.classList.add("hidden");
    };
    loader.onerror = () => {
      if (reqToken !== photoReqToken) return;
      if (el.photoLoadingPill) el.photoLoadingPill.classList.add("hidden");
    };
    loader.src = url;

    const note = String(p.note || "").trim();
    const ts = formatTimestamp(p.captured_at || p.created_at, false);
    const obj = formatObjective(p.objective);
    const w = Number(p.width_px || p.width || 0);
    const h = Number(p.height_px || p.height || 0);

    if (el.photoActiveTitle) {
      el.photoActiveTitle.textContent = note || `Z-Dive Still${ts ? ` \u00b7 ${ts}` : ""}`;
    }
    if (el.photoActiveSpecs) {
      const specs = [obj, activePhotoVariant === "edf" ? "EDF Stack" : "Single Frame", formatLookName(activePhotoLook)];
      if (w > 0 && h > 0) specs.push(`${w}\u00d7${h}`);
      if (note && ts) specs.push(ts);
      el.photoActiveSpecs.textContent = specs.join(" \u00b7 ");
    }

    if (el.photoDownloadBtn) {
      el.photoDownloadBtn.href = `${url}&download=1`;
      el.photoDownloadBtn.setAttribute(
        "download",
        `${safeFilename(p.id)}_${activePhotoVariant}_${activePhotoLook}.jpg`
      );
      el.photoDownloadBtn.classList.remove("disabled-link");
      el.photoDownloadBtn.setAttribute("aria-disabled", "false");
    }
  }

  // ========================================================================
  // Event Binding & Lifecycle Initialization
  // ========================================================================
  function bindEvents() {
    // Navigation tabs (desktop + mobile)
    el.navButtons.forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    if (el.brandHomeLink) {
      el.brandHomeLink.addEventListener("click", (e) => {
        e.preventDefault();
        switchTab("live");
      });
    }

    if (el.highlightsSeeAllBtn) {
      el.highlightsSeeAllBtn.addEventListener("click", () => switchTab("clips"));
    }

    window.addEventListener("hashchange", () => {
      const next = parseInitialTab();
      if (next !== activeTab) switchTab(next, { skipHash: true });
    });

    // Live stream controls
    if (el.hudToggleBtn) {
      el.hudToggleBtn.addEventListener("click", () => {
        hudOverlayEnabled = !hudOverlayEnabled;
        updateHudToggleUi();
        if (activeTab === "live") connectLiveStream(true);
      });
    }

    if (el.snapshotBtn) {
      el.snapshotBtn.addEventListener("click", () => {
        const stamp = new Date().toISOString().replace(/[:.T-]/g, "").slice(0, 14);
        el.snapshotBtn.href = `/api/camera/snapshot?overlay=0&public_view=1&t=${Date.now()}`;
        el.snapshotBtn.setAttribute("download", `autoscope_${stamp}.jpg`);
      });
    }

    if (el.fullscreenBtn) {
      el.fullscreenBtn.addEventListener("click", toggleFullscreen);
    }

    if (el.pseudoFsCloseBtn) {
      el.pseudoFsCloseBtn.addEventListener("click", exitPseudoFullscreen);
    }

    document.addEventListener("fullscreenchange", updateFullscreenIcon);
    document.addEventListener("webkitfullscreenchange", updateFullscreenIcon);

    if (el.liveRetryBtn) {
      el.liveRetryBtn.addEventListener("click", () => {
        streamRetryDelayMs = 2000;
        telemetry.streaming = null;
        connectLiveStream(true);
        pollPublicStatusFallback(true);
      });
    }

    // Mobile tab foreground/background stream recovery
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        if (activeTab === "live") {
          disconnectLiveStream();
        }
      } else {
        if (!eventSource || eventSource.readyState === EventSource.CLOSED) {
          connectEventSource();
        }
        pollPublicStatusFallback(true);
        if (activeTab === "live") {
          streamRetryDelayMs = 2000;
          connectLiveStream(true);
        }
      }
    });

    // Clips filter & sort controls
    el.presetPills.forEach((pill) => {
      pill.addEventListener("click", () => {
        const key = pill.dataset.preset || "curated";
        const preset = PRESET_FILTER_STATES[key];
        if (!preset) return;
        clipsFilters = sanitizeClipsFilterState({
          ...preset,
          sort: clipsFilters.sort,
        });
        applyClipsFilterChange();
        if (el.clipsList) el.clipsList.scrollTop = 0;
      });
    });

    if (el.filtersToggleBtn && el.filtersDrawer) {
      el.filtersToggleBtn.addEventListener("click", () => {
        filtersDrawerOpen = !filtersDrawerOpen;
        el.filtersDrawer.classList.toggle("is-open", filtersDrawerOpen);
        el.filtersToggleBtn.classList.toggle("is-open", filtersDrawerOpen);
        el.filtersToggleBtn.setAttribute("aria-expanded", String(filtersDrawerOpen));
      });
    }

    el.typePills.forEach((pill) => {
      pill.addEventListener("click", () => {
        const nextType = pill.dataset.type || "all";
        clipsFilters.typeFilter = VALID_TYPE_FILTERS.has(nextType) ? nextType : "all";
        applyClipsFilterChange();
      });
    });

    if (el.qualitySlider) {
      el.qualitySlider.addEventListener("input", () => {
        const val = Number(el.qualitySlider.value);
        clipsFilters.minQuality = Number.isFinite(val) ? Math.max(0, Math.min(90, Math.round(val / 5) * 5)) : 65;
        applyClipsFilterChange({ skipSave: true });
      });
      el.qualitySlider.addEventListener("change", () => {
        saveClipsFilterState(clipsFilters);
      });
    }

    el.durationPills.forEach((pill) => {
      pill.addEventListener("click", () => {
        const val = Number(pill.dataset.minDur);
        if (VALID_MIN_DURATIONS.has(val)) {
          clipsFilters.minDuration = val;
          applyClipsFilterChange();
        }
      });
    });

    if (el.keepRareBtn) {
      el.keepRareBtn.addEventListener("click", () => {
        clipsFilters.keepRareShort = !clipsFilters.keepRareShort;
        applyClipsFilterChange();
      });
    }

    el.objectivePills.forEach((pill) => {
      pill.addEventListener("click", () => {
        const val = pill.dataset.objective || "all";
        if (VALID_OBJECTIVE_FILTERS.has(val)) {
          clipsFilters.objectiveFilter = val;
          applyClipsFilterChange();
        }
      });
    });

    if (el.clipsResetBtn) {
      el.clipsResetBtn.addEventListener("click", () => {
        clipsFilters = sanitizeClipsFilterState(DEFAULT_CLIPS_FILTER_STATE);
        applyClipsFilterChange();
      });
    }

    if (el.clipsShowAllBtn) {
      el.clipsShowAllBtn.addEventListener("click", () => {
        clipsFilters = sanitizeClipsFilterState({
          ...PRESET_FILTER_STATES.all,
          sort: clipsFilters.sort,
        });
        applyClipsFilterChange();
      });
    }

    if (el.clipsSortSelect) {
      el.clipsSortSelect.addEventListener("change", () => {
        const nextSort = el.clipsSortSelect.value || "curated";
        clipsFilters.sort = VALID_SORT_MODES.has(nextSort) ? nextSort : "curated";
        applyClipsFilterChange({ keepSelection: true });
        if (el.clipsList) el.clipsList.scrollTop = 0;
      });
    }

    el.speedBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = Number(btn.dataset.speed);
        if (Number.isFinite(val) && val > 0) {
          playbackSpeed = val;
          applyPlaybackSpeed();
        }
      });
    });

    if (el.clipLoopBtn) {
      el.clipLoopBtn.addEventListener("click", () => {
        clipLoopEnabled = !clipLoopEnabled;
        saveClipLoopPref(clipLoopEnabled);
        if (!clipLoopEnabled) {
          clipLoopToken++;
          clearClipLoopFallback();
        }
        applyClipLoopState();
      });
    }

    if (el.clipPrevBtn) el.clipPrevBtn.addEventListener("click", () => stepClip(-1));
    if (el.clipNextBtn) el.clipNextBtn.addEventListener("click", () => stepClip(1));

    if (el.clipVideo) {
      el.clipVideo.addEventListener("loadstart", () => {
        if (selectedClipId) setClipBuffering(true);
      });
      el.clipVideo.addEventListener("waiting", () => {
        if (selectedClipId && !el.clipVideo.paused) setClipBuffering(true);
      });
      el.clipVideo.addEventListener("stalled", () => {
        if (selectedClipId && el.clipVideo.readyState < 3) setClipBuffering(true);
      });
      el.clipVideo.addEventListener("loadedmetadata", () => {
        applyPlaybackSpeed();
        applyClipLoopState();
      });
      el.clipVideo.addEventListener("loadeddata", () => setClipBuffering(false));
      el.clipVideo.addEventListener("canplay", () => setClipBuffering(false));
      el.clipVideo.addEventListener("playing", () => setClipBuffering(false));
      el.clipVideo.addEventListener("pause", () => setClipBuffering(false));
      el.clipVideo.addEventListener("play", applyPlaybackSpeed);
      el.clipVideo.addEventListener("timeupdate", () => {
        if (!clipLoopFallbackTimer || !el.clipVideo) return;
        const vid = el.clipVideo;
        const stillAtEnd =
          Number.isFinite(clipLoopActiveEndTime) &&
          clipLoopActiveEndTime > 0.3 &&
          vid.currentTime >= clipLoopActiveEndTime - 0.12;
        if (!vid.ended && !vid.paused && vid.currentTime > 0.04 && !stillAtEnd) {
          clearClipLoopFallback();
        }
      });
      el.clipVideo.addEventListener("ended", handleClipEnded);
      el.clipVideo.addEventListener("error", () => {
        setClipBuffering(false);
        if (selectedClipId && el.clipVideoError) {
          el.clipVideoError.classList.remove("hidden");
        }
      });
    }

    if (el.clipRetryBtn) {
      el.clipRetryBtn.addEventListener("click", () => {
        if (selectedClipId) selectClip(selectedClipId, true, true);
      });
    }

    // Map look pills
    el.mapLookPills.forEach((btn) => {
      btn.addEventListener("click", () => {
        const sc = allScans.find((s) => s.id === selectedScanId);
        if (sc) loadMapLook(sc, btn.dataset.look, false);
      });
    });

    // Photo variant & look pills
    el.photoVariantPills.forEach((btn) => {
      btn.addEventListener("click", () => {
        activePhotoVariant = btn.dataset.variant === "best" ? "best" : "edf";
        renderActivePhoto();
      });
    });

    el.photoLookPills.forEach((btn) => {
      btn.addEventListener("click", () => {
        const look = btn.dataset.look || "darkfield";
        activePhotoLook = ["darkfield", "raw", "dic", "rheinberg"].includes(look) ? look : "darkfield";
        renderActivePhoto();
      });
    });

    // Clean desktop keyboard shortcuts
    document.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA")) {
        return;
      }
      if (e.key === "Escape" && el.liveTheaterShell?.classList.contains("pseudo-fullscreen")) {
        exitPseudoFullscreen();
      } else if (activeTab === "clips") {
        if (e.key === "ArrowLeft") stepClip(-1);
        else if (e.key === "ArrowRight") stepClip(1);
      } else if (activeTab === "maps" && el.mapViewport) {
        if (e.key === "+" || e.key === "=") {
          zoomMapAt(1.3, el.mapViewport.clientWidth * 0.5, el.mapViewport.clientHeight * 0.5);
        } else if (e.key === "-") {
          zoomMapAt(1 / 1.3, el.mapViewport.clientWidth * 0.5, el.mapViewport.clientHeight * 0.5);
        } else if (e.key === "1") {
          zoomMapToNative();
        } else if (e.key === "0") {
          mapHasUserInteracted = false;
          fitMapToViewport();
        }
      }
    });

    setupMapInteractions();
  }

  function init() {
    updateHudToggleUi();
    applyClipLoopState();
    syncClipsFilterUi();
    bindEvents();

    const startTab = parseInitialTab();
    switchTab(startTab, { skipHash: true, preserveScroll: true });

    // Parallel initial hydration for crisp 1-second showcase landing
    fetchCameraStatusOnce();
    connectEventSource();
    pollPublicStatusFallback(true);
    loadEncounters();
    loadScans();
    loadPhotos();

    // Resilient 5s telemetry fallback poll (covers mobile/Cloudflare SSE pauses)
    setInterval(pollPublicStatusFallback, 5000);

    // Gentle background catalog refresh (60s) when tab is visible
    setInterval(() => {
      if (document.hidden) return;
      loadEncounters();
      if (activeTab === "maps" || telemetry.scanRunning) loadScans();
      if (activeTab === "photos") loadPhotos();
    }, 60000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
