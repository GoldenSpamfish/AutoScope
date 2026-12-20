import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "static"
PUBLIC_HTML = STATIC_DIR / "public.html"
PUBLIC_CSS = STATIC_DIR / "public.css"
PUBLIC_JS = STATIC_DIR / "public.js"


def _run_node_eval(js_snippet: str, payload: dict | list | None = None) -> dict:
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node binary not available on PATH")
    wrapper = (
        f'const api = require({json.dumps(str(PUBLIC_JS))});\n'
        'let _raw = "";\n'
        'process.stdin.on("data", (c) => (_raw += c));\n'
        'process.stdin.on("end", () => {\n'
        '  const input = _raw ? JSON.parse(_raw) : null;\n'
        f'{js_snippet}\n'
        '});\n'
    )
    proc = subprocess.run(
        [node, "-e", wrapper],
        input=json.dumps(payload) if payload is not None else "",
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node execution failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout.strip())


def _fixture_encounters() -> list[dict]:
    return [
        # 1. Rare long predatory rotifer + ciliate hero (10x)
        {
            "id": "enc_rotifer_hero",
            "taxon_label": "Predatory Giant Rotifer / Ciliate - Feeding Strike!",
            "quality_score": 96.4,
            "uniqueness_score": 76.0,
            "duration_s": 8.7,
            "objective": "10x",
            "starred": True,
            "started_at": "2026-12-17T13:16:27",
            "behavior_tags": ["predation", "feeding_strike", "cinema_tripod_fixed"],
            "agent_notes": "Predatory rotifer lunging at a passing green microbe.",
        },
        # 2. Rare SHORT Gonium colonial alga (10x, 4.6s, Q=93.8)
        {
            "id": "enc_gonium_short",
            "taxon_label": "Gonium pectorale (16-Cell Colonial Green Alga)",
            "quality_score": 93.8,
            "uniqueness_score": 75.5,
            "duration_s": 4.6,
            "objective": "10x",
            "starred": True,
            "started_at": "2026-12-17T07:01:57",
            "behavior_tags": ["colonial", "colonial_algae", "cinema_tripod_fixed"],
            "agent_notes": "All 16 emerald cells tumbling in 3D past a tiny protist.",
        },
        # 3. Rare SHORT telescoping rotifer (10x, 2.4s, Q=90.1, not starred)
        {
            "id": "enc_rotifer_short",
            "taxon_label": "Telescoping Rotifer at Bottom Edge with Swooping Emerald Ciliates",
            "quality_score": 90.1,
            "uniqueness_score": 76.3,
            "duration_s": 2.4,
            "objective": "10x",
            "starred": False,
            "started_at": "2026-12-18T01:15:24",
            "behavior_tags": ["rotifer", "cinema_tripod_fixed"],
            "agent_notes": "Large rotifer extending from bottom edge.",
        },
        # 4. Rare SHORT clip below Q=70 rare-short quality floor (Q=67, 3.2s)
        {
            "id": "enc_rare_short_lowq",
            "taxon_label": "Euglenoid Swimmer",
            "quality_score": 67.0,
            "uniqueness_score": 66.0,
            "duration_s": 3.2,
            "objective": "10x",
            "starred": False,
            "started_at": "2026-12-18T02:00:00",
            "behavior_tags": [],
            "agent_notes": "Brief euglenoid pass.",
        },
        # 5. 40x Macro Reveal Desmid & Filament Cathedral (40x, 10.5s, Q=84.7)
        {
            "id": "enc_macro_desmid",
            "taxon_label": "40x Macro Reveal Pan — Giant Bilobed Cosmarium Desmid & Filament",
            "quality_score": 84.7,
            "uniqueness_score": 68.0,
            "duration_s": 10.5,
            "objective": "40x",
            "starred": False,
            "started_at": "2026-12-18T13:13:39",
            "behavior_tags": ["macro_reveal", "slow_pan", "1080p"],
            "agent_notes": "Macro Reveal (40x, raw_wb) across bilobed desmid.",
        },
        # 6. Routine SHORT high-craft flagellate (40x, 3.8s, Q=84.0) -> hidden by default, penalized in Curated sort
        {
            "id": "enc_flag_short_routine",
            "taxon_label": "Agile Flagellate",
            "quality_score": 84.0,
            "uniqueness_score": 42.0,
            "duration_s": 3.8,
            "objective": "40x",
            "starred": False,
            "started_at": "2026-12-18T13:03:14",
            "behavior_tags": ["1080p", "cinema_tripod_fixed"],
            "agent_notes": "Fast darting micro-flagellate.",
        },
        # 7. Routine LONG sustained flagellate (40x, 10.8s, Q=76.5) -> KEPT by default, beats short routine in Curated sort
        {
            "id": "enc_flag_long_routine",
            "taxon_label": "Agile Flagellate",
            "quality_score": 76.5,
            "uniqueness_score": 38.0,
            "duration_s": 10.8,
            "objective": "40x",
            "starred": False,
            "started_at": "2026-12-18T13:01:17",
            "behavior_tags": ["1080p", "cinema_tripod_fixed"],
            "agent_notes": "Sustained 40x tracking arc.",
        },
        # 8. Routine VERY LONG ciliate (10x, 22.0s, Q=78.0)
        {
            "id": "enc_ciliate_long",
            "taxon_label": "Translucent Globular Ciliate (Biofilm Grazer)",
            "quality_score": 78.0,
            "uniqueness_score": 46.0,
            "duration_s": 22.0,
            "objective": "10x",
            "starred": False,
            "started_at": "2026-12-17T16:47:39",
            "behavior_tags": ["cinema_tripod_fixed", "biofilm_grazing"],
            "agent_notes": "Calm grazing loop.",
        },
        # 9. Low-quality long clip (10x, 18.0s, Q=52.0) -> hidden under Q>=65 default
        {
            "id": "enc_ciliate_lowq",
            "taxon_label": "Small Brightfield Ciliate",
            "quality_score": 52.0,
            "uniqueness_score": 35.0,
            "duration_s": 18.0,
            "objective": "10x",
            "starred": False,
            "started_at": "2026-12-15T03:33:07",
            "behavior_tags": [],
            "agent_notes": "Low contrast brightfield pass.",
        },
        # 10. Artifacts (must be hidden everywhere in public showcase)
        {
            "id": "enc_artifact_blur",
            "taxon_label": "Severe Blur / Out-of-Focus Bokeh Artifact",
            "quality_score": 15.0,
            "uniqueness_score": 10.0,
            "duration_s": 12.0,
            "objective": "10x",
            "starred": False,
            "started_at": "2026-12-17T22:00:19",
            "behavior_tags": ["audit_flagged_severe_blur"],
            "agent_notes": "Blurred out-of-focus background.",
        },
        {
            "id": "enc_artifact_falselock",
            "taxon_label": "Static Biofilm Detritus Clump (False Lock)",
            "quality_score": 88.0,
            "uniqueness_score": 70.0,
            "duration_s": 14.0,
            "objective": "10x",
            "starred": True,
            "started_at": "2026-12-17T20:10:41",
            "behavior_tags": ["audit_flagged_static_debris"],
            "agent_notes": "False lock on static Paramecium-shaped debris.",
        },
        {
            "id": "enc_artifact_stagepan",
            "taxon_label": "Stage-Pan Artifact (Caught by Audit #11)",
            "quality_score": 15.0,
            "uniqueness_score": 10.0,
            "duration_s": 9.0,
            "objective": "10x",
            "starred": False,
            "started_at": "2026-12-17T19:54:34",
            "behavior_tags": ["audit_flagged_stage_pan"],
            "agent_notes": "Motion blur during stage pan.",
        },
        {
            "id": "enc_artifact_empty",
            "taxon_label": "Empty Brightfield Frame Artifact",
            "quality_score": 15.0,
            "uniqueness_score": 10.0,
            "duration_s": 14.1,
            "objective": "10x",
            "starred": False,
            "started_at": "2026-12-15T11:50:04",
            "behavior_tags": ["audit_flagged_empty"],
            "agent_notes": "",
        },
    ]


class TestPublicShowcaseMarkupAndSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self.html = PUBLIC_HTML.read_text(encoding="utf-8")
        self.css = PUBLIC_CSS.read_text(encoding="utf-8")
        self.js = PUBLIC_JS.read_text(encoding="utf-8")

    def test_cache_buster_versions_bumped(self):
        css_match = re.search(r'href="/static/public\.css\?v=(\d+)"', self.html)
        js_match = re.search(r'src="/static/public\.js\?v=(\d+)"', self.html)
        self.assertIsNotNone(css_match, "public.css cache-buster missing")
        self.assertIsNotNone(js_match, "public.js cache-buster missing")
        self.assertGreaterEqual(int(css_match.group(1)), 8)
        self.assertGreaterEqual(int(js_match.group(1)), 7)

    def test_required_controls_and_ids_present(self):
        required_ids = [
            "clips-toolbar",
            "clips-preset-pills",
            "clips-filters-toggle-btn",
            "clips-active-filter-count",
            "clips-filters-drawer",
            "clips-type-pills",
            "clips-quality-slider",
            "clips-quality-value",
            "clips-duration-pills",
            "clips-keep-rare-btn",
            "clips-keep-rare-label",
            "clips-objective-pills",
            "clips-reset-btn",
            "clips-show-all-btn",
            "clips-summary",
            "clips-sort-select",
            "clip-video-buffering",
        ]
        for elem_id in required_ids:
            self.assertIn(f'id="{elem_id}"', self.html, f"Missing element id={elem_id} in public.html")
            self.assertIn(elem_id, self.js, f"Element id={elem_id} not referenced in public.js")

        for preset in ("curated", "featured", "all"):
            self.assertIn(f'data-preset="{preset}"', self.html)
        for cat in ("all", "rotifer", "ciliate", "flagellate", "algae", "macro", "rare"):
            self.assertIn(f'data-type="{cat}"', self.html)
        for dur in ("0", "5", "7.5", "10", "15"):
            self.assertIn(f'data-min-dur="{dur}"', self.html)
        for obj in ("all", "40x", "10x"):
            self.assertIn(f'data-objective="{obj}"', self.html)
        for sort_val in ("curated", "quality", "unique", "longest", "newest"):
            self.assertIn(f'value="{sort_val}"', self.html)
        self.assertRegex(self.html, r'<option\s+value="curated"\s+selected>')

    def test_css_and_js_feature_tokens(self):
        self.assertIn('/api/encounters?limit=500', self.js)
        self.assertIn('preload="auto"', self.html)
        self.assertIn('raw_wb: "Natural Raw"', self.js)
        self.assertIn('autoscope_public_filters_v1', self.js)
        self.assertIn("escapeHtml(", self.js)
        self.assertIn("compareNewestDesc", self.js)
        for cls in (
            ".badge-rare",
            ".badge-macro",
            ".catalog-filters-drawer",
            ".filters-toggle-btn",
            ".type-filter-pills",
            ".quality-slider",
            ".segmented-pills",
            ".rare-toggle-chip",
            ".clip-video-buffering",
        ):
            self.assertIn(cls, self.css, f"Missing CSS rule for {cls}")

    def test_strictly_read_only_no_forbidden_control_endpoints(self):
        combined = f"{self.html}\n{self.js}"
        forbidden_patterns = [
            r"/api/stage\b",
            r"/api/pump\b",
            r"/api/tracker\b",
            r"/api/objective\b",
            r"/api/mission\b",
            r"/api/camera/start\b",
            r"/api/camera/stop\b",
            r"/api/camera/settings\b",
            r"/api/scans/start\b",
            r"/api/scans/abort\b",
            r"/api/photos/capture\b",
            r"/api/encounters/[^\"']+/annotate\b",
            r"/api/encounters/[^\"']+/delete\b",
            r"\bmethod\s*:\s*[\"'](?:POST|PUT|DELETE|PATCH)[\"']",
        ]
        for pat in forbidden_patterns:
            self.assertIsNone(
                re.search(pat, combined, flags=re.IGNORECASE),
                f"Forbidden control/mutation pattern found in public UI: {pat}",
            )

    def test_node_js_syntax_check(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node binary not available")
        for js_path in (PUBLIC_JS, STATIC_DIR / "app.js"):
            proc = subprocess.run([node, "--check", str(js_path)], text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, f"{js_path.name} syntax error:\n{proc.stderr}")


class TestPublicShowcaseFilterEngine(unittest.TestCase):
    def test_look_labels_and_default_state(self):
        res = _run_node_eval(
            """
            console.log(JSON.stringify({
              rawWb: api.LOOK_LABELS.raw_wb,
              formattedRawWb: api.formatLookName("raw_wb"),
              defaults: api.DEFAULT_CLIPS_FILTER_STATE,
              storageKey: api.CLIPS_FILTER_STORAGE_KEY,
            }));
            """
        )
        self.assertEqual(res["rawWb"], "Natural Raw")
        self.assertEqual(res["formattedRawWb"], "Natural Raw")
        self.assertEqual(res["storageKey"], "autoscope_public_filters_v1")
        self.assertEqual(
            res["defaults"],
            {
                "minQuality": 65,
                "minDuration": 7.5,
                "keepRareShort": True,
                "typeFilter": "all",
                "objectiveFilter": "all",
                "sort": "curated",
            },
        )

    def test_artifacts_hidden_everywhere(self):
        fixtures = _fixture_encounters()
        res = _run_node_eval(
            """
            const artifacts = input.filter((e) => api.isArtifactEncounter(e)).map((e) => e.id);
            const artifactRare = input.filter((e) => api.isArtifactEncounter(e) && api.isRareEncounter(e)).map((e) => e.id);
            const curatedIds = api.filterAndSortEncounters(input, api.DEFAULT_CLIPS_FILTER_STATE).map((e) => e.id);
            const allIds = api.filterAndSortEncounters(input, api.PRESET_FILTER_STATES.all).map((e) => e.id);
            const highlightIds = api.selectTopHighlights(input, 6).map((e) => e.id);
            console.log(JSON.stringify({ artifacts, artifactRare, curatedIds, allIds, highlightIds }));
            """,
            fixtures,
        )
        expected_artifacts = {
            "enc_artifact_blur",
            "enc_artifact_falselock",
            "enc_artifact_stagepan",
            "enc_artifact_empty",
        }
        self.assertEqual(set(res["artifacts"]), expected_artifacts)
        self.assertEqual(res["artifactRare"], [])
        for aid in expected_artifacts:
            self.assertNotIn(aid, res["curatedIds"])
            self.assertNotIn(aid, res["allIds"])
            self.assertNotIn(aid, res["highlightIds"])

    def test_default_curated_filters_short_common_and_keeps_rare_short(self):
        fixtures = _fixture_encounters()
        res = _run_node_eval(
            """
            const curatedIds = api.filterAndSortEncounters(input, api.DEFAULT_CLIPS_FILTER_STATE).map((e) => e.id);
            const strictNoRareShortIds = api.filterAndSortEncounters(input, {
              ...api.DEFAULT_CLIPS_FILTER_STATE,
              keepRareShort: false,
            }).map((e) => e.id);
            console.log(JSON.stringify({ curatedIds, strictNoRareShortIds }));
            """,
            fixtures,
        )
        curated = set(res["curatedIds"])
        # Kept: >=7.5s Q>=65 + rare <7.5s with Q>=70
        self.assertIn("enc_rotifer_hero", curated)
        self.assertIn("enc_gonium_short", curated)
        self.assertIn("enc_rotifer_short", curated)
        self.assertIn("enc_macro_desmid", curated)
        self.assertIn("enc_flag_long_routine", curated)
        self.assertIn("enc_ciliate_long", curated)
        # Hidden: routine <7.5s, rare <7.5s with Q<70, and Q<65 long clip
        self.assertNotIn("enc_flag_short_routine", curated)
        self.assertNotIn("enc_rare_short_lowq", curated)
        self.assertNotIn("enc_ciliate_lowq", curated)

        # When keepRareShort is OFF, short rare clips are hidden too
        strict = set(res["strictNoRareShortIds"])
        self.assertNotIn("enc_gonium_short", strict)
        self.assertNotIn("enc_rotifer_short", strict)
        self.assertIn("enc_rotifer_hero", strict)
        self.assertIn("enc_macro_desmid", strict)
        self.assertIn("enc_flag_long_routine", strict)
        self.assertIn("enc_ciliate_long", strict)

    def test_quality_length_type_and_objective_filters(self):
        fixtures = _fixture_encounters()
        res = _run_node_eval(
            """
            const q85 = api.filterAndSortEncounters(input, { ...api.DEFAULT_CLIPS_FILTER_STATE, minQuality: 85 }).map((e) => e.id);
            const dur15Strict = api.filterAndSortEncounters(input, {
              ...api.DEFAULT_CLIPS_FILTER_STATE,
              minDuration: 15,
              keepRareShort: false,
            }).map((e) => e.id);
            const only40x = api.filterAndSortEncounters(input, {
              ...api.DEFAULT_CLIPS_FILTER_STATE,
              objectiveFilter: "40x",
            }).map((e) => e.id);
            const only10x = api.filterAndSortEncounters(input, {
              ...api.DEFAULT_CLIPS_FILTER_STATE,
              objectiveFilter: "10x",
            }).map((e) => e.id);
            const onlyRotifers = api.filterAndSortEncounters(input, {
              ...api.DEFAULT_CLIPS_FILTER_STATE,
              typeFilter: "rotifer",
            }).map((e) => e.id);
            const onlyMacro = api.filterAndSortEncounters(input, {
              ...api.DEFAULT_CLIPS_FILTER_STATE,
              typeFilter: "macro",
            }).map((e) => e.id);
            const onlyAlgae = api.filterAndSortEncounters(input, {
              ...api.DEFAULT_CLIPS_FILTER_STATE,
              typeFilter: "algae",
            }).map((e) => e.id);
            const goniumTypes = Array.from(api.classifyOrganismTypes(input.find((e) => e.id === "enc_gonium_short"))).sort();
            const macroTypes = Array.from(api.classifyOrganismTypes(input.find((e) => e.id === "enc_macro_desmid"))).sort();
            const curatedCounts = api.computeTypeCounts(input, api.DEFAULT_CLIPS_FILTER_STATE);
            console.log(JSON.stringify({
              q85,
              dur15Strict,
              only40x,
              only10x,
              onlyRotifers,
              onlyMacro,
              onlyAlgae,
              goniumTypes,
              macroTypes,
              curatedCounts,
            }));
            """,
            fixtures,
        )
        self.assertEqual(set(res["q85"]), {"enc_rotifer_hero", "enc_gonium_short", "enc_rotifer_short"})
        self.assertEqual(res["dur15Strict"], ["enc_ciliate_long"])
        self.assertEqual(set(res["only40x"]), {"enc_macro_desmid", "enc_flag_long_routine"})
        self.assertNotIn("enc_macro_desmid", res["only10x"])
        self.assertNotIn("enc_flag_long_routine", res["only10x"])
        self.assertEqual(set(res["onlyRotifers"]), {"enc_rotifer_hero", "enc_rotifer_short"})
        self.assertEqual(res["onlyMacro"], ["enc_macro_desmid"])
        self.assertEqual(set(res["onlyAlgae"]), {"enc_gonium_short", "enc_macro_desmid"})
        # Gonium should cleanly classify as algae + rare (not polluted by passing protist in notes)
        self.assertEqual(res["goniumTypes"], ["algae", "rare"])
        self.assertEqual(res["macroTypes"], ["algae", "macro", "rare"])
        self.assertEqual(res["curatedCounts"]["all"], 6)
        self.assertEqual(res["curatedCounts"]["rotifer"], 2)
        self.assertEqual(res["curatedCounts"]["macro"], 1)
        self.assertEqual(res["curatedCounts"]["algae"], 2)
        self.assertEqual(res["curatedCounts"]["rare"], 4)

    def test_curated_sort_penalizes_short_routine_and_highlights_prefer_long_or_rare(self):
        fixtures = _fixture_encounters()
        res = _run_node_eval(
            """
            const allCuratedOrder = api.filterAndSortEncounters(input, {
              ...api.PRESET_FILTER_STATES.all,
              sort: "curated",
            }).map((e) => e.id);
            const highlights = api.selectTopHighlights(input, 6).map((e) => e.id);
            const shortScore = api.computeCuratedScore(input.find((e) => e.id === "enc_flag_short_routine"));
            const longScore = api.computeCuratedScore(input.find((e) => e.id === "enc_flag_long_routine"));
            const rareShortScore = api.computeCuratedScore(input.find((e) => e.id === "enc_gonium_short"));
            console.log(JSON.stringify({ allCuratedOrder, highlights, shortScore, longScore, rareShortScore }));
            """,
            fixtures,
        )
        # Routine 3.8s Q:84 flagellate must take -18 penalty and rank BELOW sustained 10.8s Q:76.5 flagellate
        self.assertLess(res["shortScore"], res["longScore"])
        self.assertGreater(res["rareShortScore"], res["longScore"])
        order = res["allCuratedOrder"]
        self.assertLess(order.index("enc_gonium_short"), order.index("enc_flag_long_routine"))
        self.assertLess(order.index("enc_flag_long_routine"), order.index("enc_flag_short_routine"))
        # Top 6 Highlights must exclude the short routine clip (since 6+ rare/long clips exist)
        self.assertNotIn("enc_flag_short_routine", res["highlights"])
        self.assertEqual(res["highlights"][0], "enc_rotifer_hero")

    def test_newest_sort_strict_chronological_across_mixed_timestamps_and_id_fallback(self):
        mixed = [
            {
                "id": "enc_20261218_090000_t1",
                "taxon_label": "Morning Ciliate",
                "quality_score": 80.0,
                "duration_s": 10.0,
                "started_at": "2026-12-18 09:00:00",  # space separator
            },
            {
                "id": "enc_20261218_231447_t9",
                "taxon_label": "Late Night Hypotrich",
                "quality_score": 78.0,
                "duration_s": 12.0,
                "started_at": "2026-12-18T23:14:47",
            },
            {
                "id": "enc_20261219_112814_t2",
                "taxon_label": "Today Flagellate",
                "quality_score": 72.0,
                "duration_s": 9.0,
                "started_at": "",  # missing started_at -> must parse from enc ID!
            },
            {
                "id": "enc_20261218_133513_t0",
                "taxon_label": "Midday Desmid",
                "quality_score": 97.0,
                "duration_s": 10.1,
                "started_at": "2026-12-18T13:35:13",
            },
            {
                "id": "enc_20261217_211040_t5",
                "taxon_label": "Previous Evening Grazer",
                "quality_score": 85.0,
                "duration_s": 13.0,
                "started_at": "2026-12-17T21:10:40",
            },
        ]
        res = _run_node_eval(
            """
            const ids = api.filterAndSortEncounters(input, {
              ...api.PRESET_FILTER_STATES.all,
              sort: "newest",
            }).map((e) => e.id);
            const tsToday = api.parseEncounterTimestampMs(input.find((e) => e.id === "enc_20261219_112814_t2"));
            const tsSpace = api.parseEncounterTimestampMs(input.find((e) => e.id === "enc_20261218_090000_t1"));
            console.log(JSON.stringify({ ids, tsToday, tsSpace }));
            """,
            mixed,
        )
        self.assertGreater(res["tsToday"], res["tsSpace"])
        self.assertEqual(
            res["ids"],
            [
                "enc_20261219_112814_t2",
                "enc_20261218_231447_t9",
                "enc_20261218_133513_t0",
                "enc_20261218_090000_t1",
                "enc_20261217_211040_t5",
            ],
        )

    def test_video_web_mp4_cache_and_inline_headers(self):
        import tempfile
        import time as _time
        from app.vision.recorder import EncounterCatalog

        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            enc_dir = cat.encounters_dir / "enc_20261219_120000_t1"
            enc_dir.mkdir(parents=True, exist_ok=True)
            webm = enc_dir / "clip.webm"
            webm.write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 2048)
            cat.create_encounter(
                enc_id="enc_20261219_120000_t1",
                started_at="2026-12-19T12:00:00",
                objective="40x",
                track_id=1,
                video_path=str(webm),
                best_frame_path=str(enc_dir / "best_frame.jpg"),
                best_crop_path=str(enc_dir / "best_crop.jpg"),
                telemetry_path=str(enc_dir / "telemetry.jsonl"),
            )
            # When fresh clip_web.mp4 exists, ensure_browser_video must serve it immediately as video/mp4
            web_mp4 = enc_dir / "clip_web.mp4"
            _time.sleep(0.02)
            web_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 2048)
            res = cat.ensure_browser_video("enc_20261219_120000_t1", prefer_web_mp4=True)
            self.assertIsNotNone(res)
            self.assertEqual(res[0].name, "clip_web.mp4")
            self.assertEqual(res[1], "video/mp4")
            self.assertTrue(cat.has_fresh_web_video("enc_20261219_120000_t1"))

        server_src = (REPO_ROOT / "app" / "server.py").read_text(encoding="utf-8")
        self.assertIn('content_disposition_type="inline"', server_src)
        self.assertIn('Cache-Control": "no-cache, must-revalidate"', server_src)

    def test_giant_flyby_short_clip_passes_curated_default_while_routine_short_stays_hidden(self):
        fixtures = _fixture_encounters() + [
            {
                "id": "enc_giant_flyby_short",
                "taxon_label": "Swift Giant Holotrich Ciliate",
                "quality_score": 74.0,
                "uniqueness_score": 60.0,
                "duration_s": 0.7,
                "objective": "40x",
                "starred": False,
                "started_at": "2026-12-19T14:00:00",
                "behavior_tags": ["giant_flyby", "rare_specimen", "1080p"],
                "agent_notes": "Crisp fast giant swimmer crossing 40x FOV.",
            }
        ]
        res = _run_node_eval(
            """
            const curatedIds = api.filterAndSortEncounters(input, api.DEFAULT_CLIPS_FILTER_STATE).map((e) => e.id);
            const strictIds = api.filterAndSortEncounters(input, {
              ...api.DEFAULT_CLIPS_FILTER_STATE,
              keepRareShort: false,
            }).map((e) => e.id);
            const flybyFlag = api.isGiantFlybyEncounter(input.find((e) => e.id === "enc_giant_flyby_short"));
            const routineFlybyFlag = api.isGiantFlybyEncounter(input.find((e) => e.id === "enc_flag_short_routine"));
            console.log(JSON.stringify({ curatedIds, strictIds, flybyFlag, routineFlybyFlag }));
            """,
            fixtures,
        )
        self.assertTrue(res["flybyFlag"])
        self.assertFalse(res["routineFlybyFlag"])
        self.assertIn("enc_giant_flyby_short", res["curatedIds"])
        self.assertNotIn("enc_flag_short_routine", res["curatedIds"])
        self.assertNotIn("enc_giant_flyby_short", res["strictIds"])

    def test_selective_rare_badges_do_not_spam_common_40x_or_static_cyst_pans(self):
        probes = [
            {
                "id": "enc_common_40x_with_rare_tag",
                "taxon_label": "40x Ovoid Ciliate Orbiting Biofilm Colony",
                "quality_score": 82.0,
                "uniqueness_score": 55.0,
                "duration_s": 14.0,
                "objective": "40x",
                "starred": False,
                "behavior_tags": ["rare_specimen", "1080p", "cinema_tripod_fixed", "biofilm_grazing"],
                "agent_notes": "Gliding near diatom and amoeba detritus with swarm of tiny specs.",
            },
            {
                "id": "enc_static_cyst_pan",
                "taxon_label": "40x Slow Dolly Pan — Amber Algal Cyst Reef, Coelastrum Morula",
                "quality_score": 76.0,
                "uniqueness_score": 58.0,
                "duration_s": 10.6,
                "objective": "40x",
                "starred": False,
                "behavior_tags": ["macro_reveal", "slow_pan", "colonial_algae", "1080p"],
                "agent_notes": "Static amber cyst pan.",
            },
            {
                "id": "enc_real_rotifer_rare",
                "taxon_label": "Telescoping Rotifer at Bottom Edge",
                "quality_score": 85.0,
                "uniqueness_score": 68.0,
                "duration_s": 2.4,
                "objective": "10x",
                "starred": False,
                "behavior_tags": ["rotifer_present", "cinema_tripod_fixed"],
                "agent_notes": "",
            },
        ]
        res = _run_node_eval(
            """
            const out = {};
            for (const item of input) {
              out[item.id] = api.isRareEncounter(item);
            }
            console.log(JSON.stringify(out));
            """,
            probes,
        )
        self.assertFalse(res["enc_common_40x_with_rare_tag"])
        self.assertFalse(res["enc_static_cyst_pan"])
        self.assertTrue(res["enc_real_rotifer_rare"])


if __name__ == "__main__":
    unittest.main()
