"""UI Director contract & end-to-end wiring audit tests for qwen_learning/ui.html."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_PATH = REPO_ROOT / "qwen_learning" / "ui.html"
SERVICE_PATH = REPO_ROOT / "qwen_learning" / "service.py"
COMMANDS_PATH = REPO_ROOT / "qwen_learning" / "commands.py"


def test_sidebar_is_strictly_chat_history_only_and_menu_owns_everything_else() -> None:
    raw = UI_PATH.read_bytes()
    assert b"\r\n" not in raw, "ui.html must stay strict LF"
    txt = raw.decode("utf-8")
    html_part, js_part = txt.split("<script>", 1)

    # Hard CSP & security invariants
    assert "innerHTML" not in txt
    assert "<script src" not in txt and "<link " not in txt
    assert txt.rstrip().endswith("</html>")

    # Left sidebar must contain ONLY chat-history controls (no identity footer, no export, no workspace nav)
    m_side = re.search(r'<aside id="sidebar"[^>]*>(.*?)</aside>', html_part, re.S)
    assert m_side is not None
    sidebar_html = m_side.group(1)
    sidebar_ids = set(re.findall(r'\bid="([^"]+)"', sidebar_html))
    assert sidebar_ids == {"sideTop", "newChatBtn", "chatSearch", "chatCount", "chatList"}
    assert "sideFoot" not in txt
    assert "sideIdentity" not in txt
    assert 'id="workNav"' not in txt
    assert 'id="sideAction"' not in txt

    # Menu button holds Export chat + all workspace/system/labs/Team studio panels
    m_menu = re.search(r'<nav class="menu" id="menu"[^>]*>(.*?)</nav>', html_part, re.S)
    assert m_menu is not None
    menu_html = m_menu.group(1)
    assert 'id="menuItems"' in menu_html
    assert 'id="exportChatBtn"' in menu_html
    assert 'id="mobilePaletteBtn"' in menu_html

    # Ultra-clean #menu & panels: ONLY Team studio, Settings, Status, Chats (+ Account), zero clutter tabs or #menuAdvanced
    panel_block = js_part.split("const panels = {", 1)[1].split("};", 1)[0]
    panel_names = re.findall(r"^\s*'([^']+)':\s*\{", panel_block, re.M)
    assert set(panel_names) == {"Team studio", "Settings", "Status", "Chats", "Account"}
    assert "url:'/team'" in panel_block
    menu_block = js_part.split("const MENU_GROUPS = [", 1)[1].split("];", 1)[0]
    menu_names = set(re.findall(r"'([^']+)'", menu_block))
    assert "ADVANCED_PANELS" not in js_part and "menuAdvanced" not in txt
    for purged in (
        "Image/Video lab", "Geometry lab", "Research", "Learning",
        "Hierarchy", "Extensions", "Tools", "Memory", "API access",
    ):
        assert purged not in panel_names, f"Purged clutter panel still in panels: {purged}"
        assert purged not in menu_names, f"Purged clutter panel still in MENU_GROUPS: {purged}"
    unreachable = [name for name in panel_names if name != "Account" and name not in menu_names]
    assert unreachable == [], f"Panels missing from MENU_GROUPS: {unreachable}"
    # API info lives cleanly inside Settings -> API
    assert 'data-tab="api"' in html_part and 'id="apiSettingsPane"' in html_part
    assert "loadAccess({doc:p.doc,main:box" in js_part


def test_inline_svg_lil_icons_are_complete_and_rendered() -> None:
    txt = UI_PATH.read_text(encoding="utf-8")
    html_part, js_part = txt.split("<script>", 1)

    symbols = set(re.findall(r'<symbol id="i-([^"]+)"', html_part))
    assert len(symbols) >= 34

    used_icons = set(re.findall(r'href="#i-([^"]+)"', html_part))
    used_icons |= set(re.findall(r"icon\(['\"]([a-z0-9_-]+)['\"]", js_part))
    used_icons |= set(re.findall(r"icon:['\"]([a-z0-9_-]+)['\"]", js_part))
    used_icons |= set(re.findall(r"action\([^,]+,[^,]+,'([a-z0-9_-]+)'", js_part))
    used_icons |= set(re.findall(r"add\([^)]+,'([a-z0-9_-]+)'\)", js_part))
    used_icons |= set(re.findall(r"ic \|\| '([a-z0-9_-]+)'", js_part))
    cmd_block = js_part.split("const COMMANDS = [", 1)[1].split("];", 1)[0]
    used_icons |= set(re.findall(r"\['/[a-z0-9_-]+','[^']*',[^,]+,[^,]+,'([a-z0-9_-]+)'", cmd_block))
    used_icons |= set(re.findall(r"#i-([a-z0-9_-]+)", js_part))
    if "copyButton(" in js_part:
        used_icons.add("copy")

    missing = sorted(used_icons - symbols)
    unused = sorted(symbols - used_icons)
    assert missing == [], f"Referenced SVG symbols not defined in #sprite: {missing}"
    assert unused == [], f"Unused SVG symbols in #sprite: {unused}"

    # Key navigation chrome carries crisp inline SVG icons; top-bar HELIX brand and Thinking block have NO DNA helix SVG
    assert 'id="navToggle"' in html_part and '#i-sidebar' in html_part
    assert 'id="menuBtn"' in html_part and '#i-menu' in html_part
    assert 'id="micon"' in html_part and 'id="mpopout"' in html_part
    m_brand = re.search(r'<button[^>]*id="brand"[^>]*>(.*?)</button>', html_part, re.S)
    assert m_brand is not None and "<svg" not in m_brand.group(1)
    assert 'id="dnaMark"' not in html_part and "dnaMark" not in js_part
    assert ".think-dot{" in html_part and "'think-dot'" in js_part
    assert "if (spec.icon) item.append(icon(spec.icon));" in js_part
    assert "if (item.ic) button.append(icon(item.ic));" in js_part


def test_wave2_uncapped_max_tokens_minimal_home_and_web_search_toggle() -> None:
    txt = UI_PATH.read_text(encoding="utf-8")
    html_part, js_part = txt.split("<script>", 1)

    # 1. Regression A fixed: text_max_tokens is unset/auto by default (never silently 2048)
    assert "text_max_tokens:''" in js_part
    assert 'id="omniTextMaxTokens"' in html_part and 'placeholder="Auto (uncapped)"' in html_part
    assert "['omniTextMaxTokens','text_max_tokens','optint']" in js_part
    assert "omni_planner:{" in js_part

    # Execute buildOmniPayload() under Node to prove default omits text_max_tokens and explicit positive sets it
    node = shutil.which("node")
    if node:
        harness = """
const assert = require('node:assert/strict');
const prefs = {temperature:'', thinking:'', omniControls:''};
const wantsThinking = () => prefs.thinking !== 'false';
""" + re.search(r"const OMNI_DEFAULTS = \{.*?\nfunction buildOmniPayload\(\) \{.*?\n\}", js_part, re.S).group(0) + """
const d = buildOmniPayload();
assert.equal('text_max_tokens' in d, false, 'default buildOmniPayload must omit text_max_tokens');
prefs.omniControls = JSON.stringify({text_max_tokens: 0});
assert.equal('text_max_tokens' in buildOmniPayload(), false, '0 must omit text_max_tokens');
prefs.omniControls = JSON.stringify({text_max_tokens: 4096});
assert.equal(buildOmniPayload().text_max_tokens, 4096, 'explicit cap must pass through');
"""
        res = subprocess.run([node, "-e", harness], capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, res.stderr

    # 2. Home-page flavor text and composer shortcut hint removed
    for forbidden in (
        'id="heroKicker"', 'id="heroSub"', 'id="suggest"', 'id="keyHint"',
        "Self-hosted intelligence", "Sign in to start.", "Enter to send", "What can you do?",
    ):
        assert forbidden not in txt, f"Unexpected home flavor text still present: {forbidden}"

    # 3. Composer Web Search toggle wired cleanly and synced with Settings
    assert 'id="webBtn"' in html_part and '#i-globe' in html_part
    assert 'id="prefWeb"' in html_part
    assert "if (features.web_search) payload.web_search = wantsWeb();" in js_part
    assert "syncPair('webBtn','webMenuBtn',features.web_search,webOn);" in js_part


def test_music_video_ingest_and_kv_cache_telemetry_contract() -> None:
    txt = UI_PATH.read_text(encoding="utf-8")
    html_part, js_part = txt.split("<script>", 1)

    # 1. File picker accepts audio, video & 3D (.glb/.obj/.stl/.ply) formats alongside images and docs
    m_files = re.search(r'<input[^>]*id="files"[^>]*>', html_part)
    assert m_files is not None
    files_tag = m_files.group(0)
    for token in ("audio/*", ".wav", ".mp3", "video/*", ".mp4", ".gif", ".glb", ".obj", ".stl", ".ply"):
        assert token in files_tag, f"File input missing accept token: {token}"

    # 2. Music/video/3D ingestion wired cleanly to /api/omni/ingest and gated on features.media_ingest
    assert "/api/omni/ingest" in js_part
    assert "features.media_ingest" in js_part
    assert "payload.media = job.media" in js_part
    assert "pruneMediaUrls()" in js_part and "URL.revokeObjectURL" in js_part
    for dom_id in ("omniIngest", "omniIngestFile", "omniIngestRun", "omniIngestChat", "omniIngestOut"):
        assert f'id="{dom_id}"' in html_part, f"Missing Listen & Watch inspector element #{dom_id}"

    # 3. Saved chat markers & title cleanup recognize Audio, Video and 3D attachments
    assert "(Image|Attachment|Audio|Video|3D)" in js_part
    assert "(?:Image|Attachment|Audio|Video|3D)" in js_part
    for tok_3d in ("function isModel3D(", "function parseGlbForPreview(", "function parseObjForPreview(", "function mountInteractive3DViewer(", "model/gltf-binary"):
        assert tok_3d in js_part, f"Missing interactive 3D UI token: {tok_3d}"

    # 4. Minimal bottom #telemetry strip renders live context counter/limit, tok/s & optional KV cache %
    for dom_id in ("telemetry", "ctxCell", "ctxFill", "ctxText", "speedCell", "speedText", "kvCell", "kvText"):
        assert f'id="{dom_id}"' in html_part, f"Missing telemetry element #{dom_id}"
    assert "function setCacheHit(" in js_part and "timings.cache_n" in js_part
    assert "'KV ' + state.telemetry.cachePct + '%'" in js_part


def test_user_ui_polish_permanent_top_bar_model_pill_composer_toggles_and_slash_catalog() -> None:
    txt = UI_PATH.read_text(encoding="utf-8")
    html_part, js_part = txt.split("<script>", 1)

    # 1. Composer Commands button stays removed; sleek #telemetry strip lives under the composer
    assert 'id="telemetry"' in html_part
    assert 'id="commandBtn"' not in html_part
    assert "commandBtn" not in js_part

    # 2. Think, Tools, and Web are permanent 1-click toggles directly in .actions with visible text labels
    m_act = re.search(r'<div class="actions">(.*?)</div>', html_part, re.S)
    assert m_act is not None
    actions_html = m_act.group(1)
    assert '#thinkBtn .lbl,#toolsBtn .lbl,#webBtn .lbl,#send .lbl,#stop .lbl{display:inline}' in html_part
    for btn_id, label in (("thinkBtn", "Think"), ("toolsBtn", "Tools"), ("webBtn", "Web")):
        m = re.search(rf'<button[^>]*id="{btn_id}"[^>]*>.*?</button>', actions_html, re.S)
        assert m is not None and f'<span class="lbl">{label}</span>' in m.group(0), f"#{btn_id} must live directly in .actions"

    # 3. Expanded slash-command catalog (>= 40 wired commands) with first-class generation commands & zero purged clutter commands
    ui_cmds = set(re.findall(r"\['(/[a-z0-9_-]+)'", js_part))
    assert len(ui_cmds) >= 40, f"Expected expanded slash catalog (>=40), got {len(ui_cmds)}"
    for expected in (
        "/help", "/new", "/export", "/attach", "/imagine", "/video", "/music",
        "/3d", "/speak", "/omni", "/think", "/web", "/usetools", "/theme", "/find",
        "/history", "/window", "/project", "/relay", "/chats", "/studio",
        "/team", "/voice", "/api", "/settings", "/health", "/status",
        "/account", "/signout",
    ):
        assert expected in ui_cmds, f"Missing slash command: {expected}"
    for removed in ("/media", "/geometry", "/research", "/learning", "/memories", "/hierarchy", "/extensions", "/access"):
        assert removed not in ui_cmds, f"Purged clutter slash command still present: {removed}"
    assert "function runClientCommand(" in js_part and "function wireCommandsPopup(" in js_part
    assert "function runGenerationCommand(" in js_part

    # 4. Top-bar live model pill replaces 'Ready' with green (online) / red (offline) model name
    assert ">Ready<" not in html_part
    assert "setStatus('idle','Ready')" not in js_part
    assert "--green:" in html_part and "--green-ink:" in html_part
    assert "#status[data-state=online]{color:var(--green-ink)" in html_part
    assert "#status[data-state=offline],#status[data-state=error]{color:var(--red-ink)" in html_part
    assert "function refreshLiveModel(" in js_part and "function syncModelPill(" in js_part

    # 5. Permanent top bar (no auto-hide!) with merged accent colors strictly contained inside #bar (zero downward wash)
    assert 'id="topHotzone"' not in html_part
    assert "wireAutoHideBar" not in js_part
    assert "#workspace::before" not in html_part
    m_bar_css = re.search(r"#bar\{[^}]+\}", html_part)
    assert m_bar_css is not None and "linear-gradient(90deg" in m_bar_css.group(0)


def test_desktop_window_manager_color_wheel_typography_sidebar_tab_and_plus_menu() -> None:
    txt = UI_PATH.read_text(encoding="utf-8")
    html_part, js_part = txt.split("<script>", 1)

    # 1. Left-edge sidebar collapse/uncollapse handle sits outside #sidebar
    assert 'id="sideTab"' in html_part
    assert "if ($('sideTab'))" in js_part

    # 2. ChatGPT-style '+' composer menu houses Attach, Mic, synced mode toggles, Research, Windows & Joint project
    m_cm = re.search(r'<nav class="menu" id="composeMenu"[^>]*>(.*?)</nav>', html_part, re.S)
    assert m_cm is not None
    cm_html = m_cm.group(1)
    assert 'id="plusBtn"' in html_part and 'id="modePills"' in html_part
    for item_id in ("attach", "mic", "thinkMenuBtn", "toolsMenuBtn", "webMenuBtn", "researchQuickBtn", "newWinQuickBtn", "projectQuickBtn"):
        assert f'id="{item_id}"' in cm_html, f"Missing #{item_id} inside #composeMenu"
    assert "wirePopup('composeMenu','plusBtn')" in js_part

    # 3. Curated Aesthetic Themes (matching HELIX colors) + Primary/Secondary Accent Wheel + Background Dots toggle + Typography
    for dom_id in ("colorStudio", "colorWheel", "colorCursor", "ctPrimary", "ctSecondary", "colorVal", "colorHex", "colorNative", "colorResetBtn", "fonts", "prefDots"):
        assert f'id="{dom_id}"' in html_part, f"Missing Appearance element #{dom_id}"
    assert 'id="ctBg"' not in html_part
    for theme_id in ("midnight", "graphite", "snow", "desert", "forest", "light"):
        assert f':root[data-theme={theme_id}]' in html_part, f"Missing curated theme CSS: {theme_id}"
    assert ":root[data-dots=off] #workspace{background:var(--bg)}" in html_part
    assert "colors:'helix.colors'" in js_part and "font:'helix.font'" in js_part and "dots:'helix.dots'" in js_part
    assert "function deriveCustomThemeVars(" in js_part and "function applyThemeToDoc(" in js_part
    assert '"Oswald"' not in html_part and '"Arial Narrow"' not in html_part

    # 4. Desktop Window Manager ("Mini Windows OS") + Aero Snap + Multi-Window Joint-Project Bus
    for dom_id in ("wmLayer", "wmSnapGhost", "wmDock", "newChatWinBtn", "projectBar", "projectName", "projectPeers", "projectAutoSync", "projectShareBtn", "projectLeaveBtn"):
        assert f'id="{dom_id}"' in html_part, f"Missing Desktop WM / Joint Project element #{dom_id}"
    for token in (
        "function useDesktopWM(", "function openDesktopWindow(", "function openChatWindow(",
        "function computeSnapZone(", "function wireWindowDragAndResize(", "function renderWmDock(",
        "BroadcastChannel('helix.wm.bus')", "function joinProject(", "function shareToProject(",
        "op:'join_session'", "op:'create_channel'", "op:'send'", "embed:'1'",
    ):
        assert token in js_part, f"Missing Desktop WM / Bus token: {token}"
    for cmd in ("/window", "/project", "/relay"):
        assert f"['{cmd}'" in js_part, f"Missing WM slash command: {cmd}"

    # 5. Mic HTTP LAN fallback, inline chat tool media rendering, tactile WM drag grip & sidebar Projects/Team folders
    assert 'id="micFile"' in html_part and 'capture="microphone"' in html_part and "async function transcribeAudioBlob(" in js_part
    assert "function renderInlineMediaArtifacts(" in js_part and "function safeMediaDataUri(" in js_part
    assert "Array.isArray(info.media)" in js_part and "^\\/api\\/" in js_part
    assert ".wm-grip{" in html_part and "'wm-grip'" in js_part and "Drag to move" in js_part
    for sidebar_tok in (
        "projects:'helix.projects'", "function readProjectsStore(", "function promptNewProjectFolder(",
        "function assignChatToProject(", "function parseTeamChatTitle(", "async function refreshTeamSidebar(",
        "text/helix-chat", "side-folder", "side-team", "team-sub-btn",
    ):
        assert sidebar_tok in js_part, f"Missing sidebar Projects/Team token: {sidebar_tok}"


def test_end_to_end_ui_wiring_dom_ids_apis_commands_tools_and_syntax() -> None:
    txt = UI_PATH.read_text(encoding="utf-8")
    svc = SERVICE_PATH.read_text(encoding="utf-8")
    cmds = COMMANDS_PATH.read_text(encoding="utf-8")
    html_part, js_part = txt.split("<script>", 1)

    # 1. Zero dangling $('...') / p.get('...') DOM IDs
    html_ids = set(re.findall(r'\bid="([^"]+)"', html_part))
    dyn_ids = set(re.findall(r"\.id\s*=\s*['\"]([^'\"]+)['\"]", js_part))
    known_ids = html_ids | dyn_ids | {"panelError", "panelContent"}
    called_ids = set(re.findall(r"(?:\$|p\.get)\(['\"]([^'\"]+)['\"]\)", js_part))
    assert sorted(called_ids - known_ids) == []

    # 2. Every /api/* path referenced by ui.html exists in service.py
    ui_apis = sorted(set(re.findall(r"['\"](/api/[a-z0-9_/-]+)['\"]", js_part)))
    missing_apis = [path for path in ui_apis if path not in svc]
    assert missing_apis == [], f"UI calls unknown API paths: {missing_apis}"

    # 3. Every slash command in commands.py is surfaced in ui.html COMMANDS
    py_cmds = set(re.findall(r'"(/[a-z]+)"', cmds.split("def ", 1)[0]))
    ui_cmds = set(re.findall(r"\['(/[a-z]+)'", js_part))
    assert sorted(py_cmds - ui_cmds) == []

    # 4. All 9 multi-agent team_* tools and 5 native media generation tools have plain-language TOOL_WORDS and group coverage
    for tool in (
        "team_status", "team_read", "team_configure", "team_session",
        "team_send", "team_task", "team_resource", "team_vote", "team_run",
        "generate_image", "generate_video", "generate_music", "generate_3d", "speak", "omni_generate",
    ):
        assert f"{tool}:[" in js_part, f"Missing TOOL_WORDS entry for {tool}"
    assert "/^(instance_|company_|team_)/" in js_part

    # 5. Wiring fixes verified: live omni_chat sync, reload draft restore, visible-only popup focus, mobile full-page app launch
    assert "setting.name === 'omni_chat'" in js_part and "chatConfig.omni_chat = Boolean(setting.value)" in js_part
    assert "const savedDraft = stored('helix.draft');" in js_part
    assert "!button.disabled && button.offsetParent !== null" in js_part
    assert "function preferFullPageApp()" in js_part and "location.assign(spec.url)" in js_part
    assert 'id="mpopout"' in html_part and 'target="_blank"' not in html_part.split('id="mpopout"', 1)[1].split(">", 1)[0]
    assert "Settings, Chat" not in js_part

    # 6. JavaScript syntax passes node --check
    node = shutil.which("node")
    if node:
        js = js_part.rsplit("</script>", 1)[0].replace("__TOKEN__", '"tok"').replace("__CHAT_LIMITS__", "{}")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as fh:
            fh.write(js)
            tmp = Path(fh.name)
        try:
            res = subprocess.run([node, "--check", str(tmp)], capture_output=True, text=True, timeout=15)
            assert res.returncode == 0, res.stderr
        finally:
            tmp.unlink(missing_ok=True)
