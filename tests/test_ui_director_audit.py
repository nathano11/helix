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
    assert 'id="omniTextMaxTokens"' in html_part and 'id="omniTextMaxTokens" type="number" min="64" max="32768" step="64" placeholder="Auto"' in html_part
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

    # 3. Composer Web Search toggle wired cleanly inside '+' menu and synced with Settings
    assert 'id="webMenuBtn"' in html_part and '#i-globe' in html_part
    assert 'id="prefWeb"' in html_part
    assert "if (features.web_search) payload.web_search = wantsWeb();" in js_part
    assert "syncMenu('webMenuBtn',features.web_search,webOn);" in js_part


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

    # 2. Clean minimalist split composer (#330): Config -> Mic -> Attach in .actions (ZERO count badges!);
    #    #configMenu has ONLY Think, Tools, Web; ONE unified #composeMenu holds Attachments + Context Library
    m_act = re.search(r'<div class="actions">(.*?)</div>', html_part, re.S)
    assert m_act is not None
    actions_html = m_act.group(1)
    assert '#send .lbl,#stop .lbl{display:inline}' in html_part
    assert 'id="plusModesBadge"' not in html_part
    assert re.search(
        r'<button[^>]*id="configMenuBtn"[^>]*>.*?#i-gear.*?</button>\s*'
        r'<button[^>]*id="mic"[^>]*>.*?#i-mic.*?</button>\s*'
        r'<button[^>]*id="plusBtn"[^>]*>.*?#i-clip.*?</button>',
        actions_html,
        re.S,
    ), ".actions must order #configMenuBtn -> #mic -> #plusBtn with crisp icons and zero count badges"
    m_cfg = re.search(r'<div class="config-popover" id="configMenu"[^>]*>(.*?)</div>\s*<div class="attach-panel"', html_part, re.S)
    assert m_cfg is not None
    cfg_html = m_cfg.group(1)
    cfg_btn_ids = re.findall(r'<button[^>]*id="([^"]+)"', cfg_html)
    assert cfg_btn_ids == ["thinkMenuBtn", "toolsMenuBtn", "webMenuBtn"], f"#configMenu must contain ONLY Think/Tools/Web, got {cfg_btn_ids}"
    for btn_id, label in (("thinkMenuBtn", "Think"), ("toolsMenuBtn", "Tools"), ("webMenuBtn", "Web")):
        m = re.search(rf'<button[^>]*id="{btn_id}"[^>]*>.*?</button>', cfg_html, re.S)
        assert m is not None and f'<span class="lbl">{label}</span>' in m.group(0), f"#{btn_id} must live inside #configMenu"
    m_cm = re.search(r'<div class="attach-panel" id="composeMenu"[^>]*>(.*?)</div>\s*<nav class="menu" id="commands"', html_part, re.S)
    assert m_cm is not None
    cm_html = m_cm.group(1)
    for forbidden_toggle in ("thinkMenuBtn", "toolsMenuBtn", "webMenuBtn", "researchQuickBtn", "mic", "libDdManageBtn"):
        assert f'id="{forbidden_toggle}"' not in cm_html, f"#{forbidden_toggle} must NOT live inside unified #composeMenu"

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

    # 2. Split composer menus (#330): #configMenuBtn -> #configMenu (strictly Think/Tools/Web ONLY),
    #    #mic in the middle, #plusBtn -> ONE unified #composeMenu (Attach files & media + Context Library sections & books)
    m_cfg = re.search(r'<div class="config-popover" id="configMenu"[^>]*>(.*?)</div>\s*<div class="attach-panel"', html_part, re.S)
    assert m_cfg is not None
    cfg_html = m_cfg.group(1)
    assert re.findall(r'<button[^>]*id="([^"]+)"', cfg_html) == ["thinkMenuBtn", "toolsMenuBtn", "webMenuBtn"]
    for forbidden_in_cfg in ("researchQuickBtn", "libDropdownList", "libDdNewSecBtn", "libDdManageBtn", "libDdUploadBtn", "newWinQuickBtn", "projectQuickBtn"):
        assert f'id="{forbidden_in_cfg}"' not in cfg_html, f"#{forbidden_in_cfg} must NOT clutter #configMenu"
    m_cm = re.search(r'<div class="attach-panel" id="composeMenu"[^>]*>(.*?)</div>\s*<nav class="menu" id="commands"', html_part, re.S)
    assert m_cm is not None
    cm_html = m_cm.group(1)
    assert 'id="configMenuBtn"' in html_part and 'id="plusBtn"' in html_part and 'id="plusModesBadge"' not in html_part
    assert 'id="mic"' not in cm_html and 'id="mic"' not in cfg_html, "#mic must live in .actions between #configMenuBtn and #plusBtn"
    for item_id in ("attach", "attachCloseBtn", "libDdNewSecBtn", "libDdUploadBtn", "libFolderBtn", "libClearBtn", "libDdSummary", "libDropdownList"):
        assert f'id="{item_id}"' in cm_html, f"Missing #{item_id} inside unified #composeMenu"
    for non_attach in ("thinkMenuBtn", "toolsMenuBtn", "webMenuBtn", "researchQuickBtn", "libDdManageBtn", "libMenuBtn"):
        assert f'id="{non_attach}"' not in cm_html, f"#{non_attach} must not appear in unified #composeMenu"
    assert "function toggleAttachPanel(" in js_part
    assert "function toggleConfigMenu(" in js_part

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

    # 4. Desktop Window Manager ("Mini Windows OS") + Aero Snap + Multi-Window Joint-Project Bus (bottom #wmDock removed!)
    assert 'id="wmDock"' not in html_part, "Bottom settings/chat #wmDock must be removed"
    assert "renderWmDock" not in js_part, "renderWmDock must be removed"
    for dom_id in (
        "wmLayer", "wmSnapGhost", "topWinStrip", "canvasHost", "blankCanvas",
        "restoreMainChatBtn", "canvasNewWinBtn", "mainWinBar", "mainWinTitle",
        "mainWinMinBtn", "mainWinMaxBtn", "mainWinCloseBtn", "newChatWinBtn",
        "projectPickerBar", "projectSelect", "projectNewBtn",
        "projectBar", "projectName", "projectPeers", "projectAutoSync", "projectShareBtn", "projectLeaveBtn",
    ):
        assert f'id="{dom_id}"' in html_part, f"Missing Desktop WM / Joint Project element #{dom_id}"
    for token in (
        "function useDesktopWM(", "function openDesktopWindow(", "function openChatWindow(",
        "function computeSnapZone(", "function wireWindowDragAndResize(", "function renderTopWinStrip(",
        "function wireMainWindowControls(", "function minimizeMainWindow(", "function toggleMainWindowMax(",
        "function closeMainWindow(", "function openMainWindow(",
        "BroadcastChannel('helix.wm.bus')", "function joinProject(", "function shareToProject(",
        "op:'join_session'", "op:'create_channel'", "op:'send'", "embed:'1'",
    ):
        assert token in js_part, f"Missing Desktop WM / Bus token: {token}"
    for cmd in ("/window", "/project", "/relay", "/library"):
        assert f"['{cmd}'" in js_part, f"Missing WM/library slash command: {cmd}"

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


def test_exact_ctx_meter_context_library_zero_admin_locks_main_window_and_unified_projects() -> None:
    raw = UI_PATH.read_bytes()
    assert b"\r\n" not in raw, "ui.html must stay strict LF"
    txt = raw.decode("utf-8")
    assert "innerHTML" not in txt
    html_part, js_part = txt.split("<script>", 1)

    # 1. Exact comma-formatted integer context counter (NO percents, NO 10B abbreviation!)
    assert "function exactInt(" in js_part
    assert "function setContext(" in js_part
    node = shutil.which("node")
    if node:
        exact_fn = re.search(r"function exactInt\(value\) \{.*?\n\}", js_part, re.S)
        ctx_fn = re.search(r"function setContext\(used, max, estimate\) \{.*?\n\}", js_part, re.S)
        assert exact_fn is not None and ctx_fn is not None
        harness = f"""
const assert = require('node:assert/strict');
const els = {{
  ctxText: {{ textContent: '' }},
  ctxFill: {{ style: {{ width: '' }} }},
  ctxCell: {{ dataset: {{}}, title: '' }},
}};
const $ = id => els[id];
const state = {{ context: {{ used: 0, max: 0, estimate: false }} }};
{exact_fn.group(0)}
{ctx_fn.group(0)}
setContext(0, 10000000000, false);
assert.equal(els.ctxText.textContent, '0 / 10,000,000,000');
assert.equal(els.ctxCell.title, 'Context: 0 / 10,000,000,000 tokens');
assert.equal(els.ctxText.textContent.includes('%'), false);
assert.equal(els.ctxCell.title.includes('%'), false);
assert.equal(els.ctxFill.style.width, '0.0%');

setContext(1420, 10000000000, false);
assert.equal(els.ctxText.textContent, '1,420 / 10,000,000,000');
assert.equal(els.ctxCell.title, 'Context: 1,420 / 10,000,000,000 tokens');
assert.equal(els.ctxText.textContent.includes('%'), false);
assert.equal(els.ctxCell.title.includes('%'), false);
assert.equal(els.ctxFill.style.width, '2.0%');

setContext(1420, 10000000000, true);
assert.equal(els.ctxText.textContent, '~1,420 / 10,000,000,000');
"""
        res = subprocess.run([node, "-e", harness], capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, res.stderr



    # 2. Unified Attachments + Context Library panel (ZERO duplicate drawer) + reasoning drawer
    for dom_id in (
        "composeMenu", "attach", "attachCloseBtn", "libFolderBtn", "libClearBtn",
        "libFilesInput", "libFolderInput", "libProgress",
        "libDdNewSecBtn", "libDdUploadBtn", "libDdSummary", "libDropdownList",
        "configMenuBtn", "configMenu",
    ):
        assert f'id="{dom_id}"' in html_part, f"Missing unified Attach/Library element #{dom_id}"
    for retired_drawer_id in ("contextLibraryPanel", "libDdManageBtn", "libBooksPopup", "libMenuBtn"):
        assert f'id="{retired_drawer_id}"' not in html_part, f"Retired duplicate drawer element #{retired_drawer_id} must stay removed"
    assert "webkitdirectory" in html_part and 'id="libFilesInput" hidden multiple' in html_part
    for tok in (
        "function uploadContextLibraryFiles(", "function deleteContextLibraryFile(",
        "function clearContextLibrary(", "function collectDroppedLibraryFiles(",
        "function syncLibraryContext(", "/api/context-library", "/api/context-library/upload",
        "/api/context-library/clear", "apiDelete(", "info.reasoning_content", "meta.reasoning_content",
    ):
        assert tok in js_part, f"Missing Context Library / reasoning token: {tok}"

    # 3. Bottom settings/chat dock removed cleanly
    assert 'id="wmDock"' not in html_part
    assert "renderWmDock" not in js_part

    # 4. Zero admin locks (local user IS their own admin!)
    assert "function hasFullAccess() {return true;}" in js_part
    assert "} else if (me.logged_in) {" in js_part
    assert "me.logged_in && !me.legacy" not in js_part
    assert "Only an operator can change these. You can look, but the controls are locked." not in js_part
    assert "part.remove()" not in js_part

    # 5. Main chat window starts fullscreen with full drag/resize/min/max/close -> blank canvas + clean bar layout
    assert 'id="panel-chat" class="empty main-win max"' in html_part
    assert 'id="mainWinBar"' in html_part and 'id="blankCanvas"' in html_part and 'id="canvasEmpty"' in html_part
    assert "#panel-chat.empty{justify-content:center}" not in html_part, (
        "justify-content:center on #panel-chat.empty pushes #mainWinBar into the middle of the screen"
    )
    assert "#panel-chat{position:relative;display:flex;flex:1;min-width:0;min-height:0;flex-direction:column;justify-content:flex-start}" in html_part
    assert "#mainWinBar{height:38px;" in html_part
    assert "#panel-chat.empty #hero{display:flex;margin-top:auto}" in html_part
    assert "#panel-chat.empty .compose-wrap{margin-bottom:auto}" in html_part
    assert "#wmLayer{position:fixed;inset:0;z-index:200;pointer-events:none}" in html_part
    assert "#sidebar{position:relative;z-index:300;" in html_part
    assert "#panel-chat.main-win.floating{position:fixed;z-index:100;" in html_part
    assert "overflow:visible" in html_part.split("#panel-chat.main-win.floating{", 1)[1].split("}", 1)[0]
    assert "#wmSnapGhost{position:fixed;z-index:450;" in html_part
    assert "-moz-appearance:none" in html_part and "select::-ms-expand{display:none}" in html_part
    assert "font:500 11.5px/24px var(--f-body)" in html_part
    assert "font:500 11px/24px var(--f-mono)" in html_part
    assert "visibility:hidden;pointer-events:none" in html_part
    assert "function desktopTopY(" in js_part and "function nextWinZ(" in js_part

    # 6. Inline editable chat labels on Main Chat + every floating chat window (persisted + synced across windows)
    assert 'id="mainWinRenameBtn"' in html_part and 'id="mainNewWinBtn"' in html_part
    for tok in (
        "chatLabels:'helix.chatLabels'", "function readChatLabels(", "function writeChatLabels(",
        "function setChatLabel(", "function getMainWindowLabel(", "function startInlineTitleEdit(",
        "function editMainWinTitle(", "labels-sync", "wm-chat-id", "wm-edit-btn", "wm-title-input",
    ):
        assert tok in js_part, f"Missing inline editable chat label token: {tok}"

    # 7. Unified Project Selector inside window titlebars (no extra stacked composer bar) + no reload popout bug
    assert 'id="projectSelect"' in html_part and 'id="projectNewBtn"' in html_part
    m_main_bar = re.search(r'<header id="mainWinBar"[^>]*>(.*?)</header>', html_part, re.S)
    assert m_main_bar is not None and 'id="projectPickerBar"' in m_main_bar.group(1) and 'id="projectSelect"' in m_main_bar.group(1)
    assert "function populateProjectSelectElement(" in js_part
    assert "function renderProjectSelectors(" in js_part
    assert "function selectProjectById(" in js_part
    assert "wm-proj-select" in js_part and "projects-sync" in js_part and "wm-select-project" in js_part
    m_open_chat = re.search(r"function openChatWindow\(chatId, title\) \{.*?\n\}", js_part, re.S)
    assert m_open_chat is not None and "popoutUrl" not in m_open_chat.group(0), (
        "Floating chat windows must not carry popoutUrl:'/' which reloads the page and destroys open windows"
    )
    assert "Open an additional floating chat window" in js_part


def test_sections_books_included_popup_unlimited_all_format_uploads_and_zero_stale_4m_copy() -> None:
    raw = UI_PATH.read_bytes()
    assert b"\r\n" not in raw, "ui.html must stay strict LF"
    txt = raw.decode("utf-8")
    assert "innerHTML" not in txt
    html_part, js_part = txt.split("<script>", 1)

    # 1. Unified Library Sections + inline ⋮ books drawer inside #composeMenu (no separate drawer or floating popup)
    for dom_id in (
        "plusBtn", "composeMenu", "attach", "attachCloseBtn",
        "libDropdownList", "libDdSummary", "libDdNewSecBtn", "libDdUploadBtn",
        "libFolderBtn", "libClearBtn", "libProgress",
    ):
        assert f'id="{dom_id}"' in html_part, f"Missing unified Library element #{dom_id}"
    assert '<symbol id="i-more"' in html_part and "icon('more')" in js_part
    assert ".lib-sec-more" in html_part and ".lib-sec-drawer" in html_part
    for tok in (
        "/api/context-library/manage", "function toggleAttachPanel(", "function toggleSectionBooks(",
        "function closeLibraryBooksPopup(", "function renderLibraryDropdown(", "function renderSectionBooksDrawer(",
        "function selectLibrarySelection(", "function createLibrarySection(", "function renameLibrarySection(",
        "function deleteLibrarySection(", "function toggleLibraryBook(", "function setLibrarySectionBooks(",
    ):
        assert tok in js_part, f"Missing unified Library JS token: {tok}"

    # 2. Unlimited multi-format file uploads: EXACT SAME broad set of 69+ file types in BOTH #files and #libFilesInput
    m_chat_files = re.search(r'<input[^>]*id="files"[^>]*>', html_part)
    m_lib_files = re.search(r'<input[^>]*id="libFilesInput"[^>]*>', html_part)
    assert m_chat_files is not None and m_lib_files is not None
    chat_accept = re.search(r'accept="([^"]+)"', m_chat_files.group(0))
    lib_accept = re.search(r'accept="([^"]+)"', m_lib_files.group(0))
    assert chat_accept is not None and lib_accept is not None
    assert chat_accept.group(1) == lib_accept.group(1), "Chat and Library file inputs must accept the exact same broad format set"
    accepted_tokens = set(chat_accept.group(1).split(","))
    required_exts = (
        ".txt", ".md", ".markdown", ".rst", ".rtf", ".log", ".csv", ".tsv", ".json", ".jsonl",
        ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml", ".html", ".htm", ".css", ".scss",
        ".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".c", ".h", ".cpp", ".hpp", ".cu", ".cuh",
        ".rs", ".go", ".java", ".kt", ".swift", ".cs", ".rb", ".php", ".lua", ".sql", ".sh",
        ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".tex", ".hlx", ".pdf", ".docx",
        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg",
        ".wav", ".mp3", ".ogg", ".flac", ".mp4", ".webm", ".glb", ".obj", ".stl", ".ply",
    )
    missing_exts = [ext for ext in required_exts if ext not in accepted_tokens]
    assert missing_exts == [], f"Missing required upload extensions: {missing_exts}"

    # Zero artificial chat attachment count or 500 KiB / 4 MiB caps
    for old_cap in ("Attach up to 4", "Attach up to 8", "totaling 500 KiB", "totaling 4 MiB"):
        assert old_cap not in js_part, f"Stale artificial attachment limit still present: {old_cap}"
    assert "/api/upload" in js_part and "function decodeTextBuffer(" in js_part

    # Execute decodeTextBuffer() under Node on UTF-8, UTF-8 BOM, UTF-16 LE/BE BOM, Windows-1252, and NUL binary
    node = shutil.which("node")
    if node:
        fn_match = re.search(r"function decodeTextBuffer\(buf\) \{.*?\n\}", js_part, re.S)
        assert fn_match is not None
        harness = f"""
const assert = require('node:assert/strict');
{fn_match.group(0)}
assert.equal(decodeTextBuffer(Buffer.from('Hello UTF-8\\n', 'utf8')), 'Hello UTF-8\\n');
assert.equal(decodeTextBuffer(Buffer.concat([Buffer.from([0xEF,0xBB,0xBF]), Buffer.from('BOM text', 'utf8')])), 'BOM text');
assert.equal(decodeTextBuffer(Buffer.concat([Buffer.from([0xFF,0xFE]), Buffer.from('UTF16 LE', 'utf16le')])), 'UTF16 LE');
assert.equal(decodeTextBuffer(Buffer.from([0x43,0x61,0x66,0xE9])), 'Caf\\u00e9');
assert.equal(decodeTextBuffer(Buffer.from([0x00,0x01,0x02,0x03])), null);
"""
        res = subprocess.run([node, "-e", harness], capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, res.stderr



    # 3. Zero stale "4M" context user-facing copy + live Settings context banner + clean 2-col color targets
    for stale in ("4M Context", "4,000,000", "cortical/4M", "Text/4M"):
        assert stale not in txt, f"Stale 4M context string still present in ui.html: {stale}"
    for dom_id in ("settingsLiveBanner", "settingsLiveModel", "settingsLiveCtx", "settingsLiveLib", "omniTextCtxSummary"):
        assert f'id="{dom_id}"' in html_part, f"Missing live Settings banner element #{dom_id}"
    assert ".color-targets{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))" in html_part

    # 4. Unified Library panel "New Section" button looks clearly enabled (solid border, crisp ink — NO dashed/muted styling)
    m_new_sec_css = re.search(r"#libDdNewSecBtn\{[^}]+\}", html_part)
    assert m_new_sec_css is not None
    assert "dashed" not in m_new_sec_css.group(0) and "dotted" not in m_new_sec_css.group(0)
    assert "color:var(--ink)" in m_new_sec_css.group(0) and "border:1px solid" in m_new_sec_css.group(0)

    # 5. Clicking ANY tab/window always focuses & brings it to front (zero stuck tabs!)
    assert "#panel-chat.main-win.max{background:var(--bg)" in html_part
    assert "#topWinStrip button.active{" in html_part
    assert "function focusMainWindow(focusInput)" in js_part
    assert "function focusDesktopWindow(winId, focusContent)" in js_part
    assert "panel.style.zIndex = '210';" in js_part
    assert "win.el.style.zIndex = win.el.classList.contains('pinned') ? '445' : String(nextWinZ());" in js_part
    assert "panel.inert = false;" in js_part
    assert "document.body.classList.remove('wm-dragging');" in js_part
    assert "wm-focus-input" in js_part
    assert "panel.addEventListener('pointerdown',() => focusMainWindow(false),true);" in js_part
    assert "focusDesktopWindow(win.id,true)" in js_part


def test_mobile_native_login_modal_and_mobile_ui_overhaul() -> None:
    raw = UI_PATH.read_bytes()
    assert b"\r\n" not in raw, "ui.html must stay strict LF"
    txt = raw.decode("utf-8")
    assert "innerHTML" not in txt
    html_part, js_part = txt.split("<script>", 1)

    # 1. Native top-level DOM modal for Account (ALWAYS) + all non-URL template panels in #modal
    m_modal = re.search(r'<dialog id="modal"[^>]*>(.*?)</dialog>', html_part, re.S)
    assert m_modal is not None
    assert '<div id="modalNativeBody" class="panel-body" hidden></div>' in m_modal.group(1)
    assert '<iframe id="frame"' in m_modal.group(1)
    # Keep tests/test_users.py:913 contract: interactive tags in <dialog id="modal"> stay strictly {"mclose", "frame"}
    modal_controls = set(re.findall(r'<(?:button|input|textarea|select|iframe)\b[^>]*\bid="([^"]+)"', m_modal.group(1)))
    assert modal_controls == {"mclose", "frame"}
    assert '<template id="accountView">' in html_part

    for tok in (
        "async function mountNativeModal(host, p, spec)",
        "if (useDesktopWM() && name !== 'Account')",
        "mountNativeModal(nb,p,spec);",
        "p.main.contains(active)",
        "const scope = p.main || p.doc;",
        "window.visualViewport",
        "--vvh",
        "--vvt",
        "scrollIntoView(",
    ):
        assert tok in js_part, f"Missing native DOM modal / mobile keyboard token: {tok}"

    # 2. Mobile UI bugs fixed: visible #projectNewBtn '+' icon, single caret on #projectSelect, no #sideTab bleed
    assert "#projectPickerBar .ic{display:none}" not in html_part, (
        "Descendant selector #projectPickerBar .ic{display:none} hides #projectNewBtn's '+' icon!"
    )
    assert "#projectPickerBar>.ic{display:none}" in html_part
    assert "select::picker-icon{display:none}" in html_part
    assert "#projectNewBtn .ic{display:block;width:13px;height:13px;color:currentColor}" in html_part

    # 3. Mobile layout <= 900px & <= 760px & <= 640px: hidden #sideTab, symmetric padding, bottom-anchored composer, 16px inputs
    assert "#sideTab{display:none!important}" in html_part
    assert ".thread,.compose-wrap,#hero{padding-left:24px}" not in html_part
    assert ".thread,.compose-wrap,#hero{padding-left:22px;padding-right:12px}" not in html_part
    assert ".thread,.compose-wrap,#hero{padding-left:12px;padding-right:12px}" in html_part
    assert "#panel-chat.empty #hero{margin-top:auto;margin-bottom:auto;padding-bottom:12px}" in html_part
    assert "#panel-chat.empty .compose-wrap{margin-top:0;margin-bottom:0;padding-top:4px;padding-bottom:max(10px,env(safe-area-inset-bottom))}" in html_part
    assert "#workspace{height:var(--vvh,100dvh)}" in html_part
    assert "#modalNativeBody{padding:16px max(16px,env(safe-area-inset-right)) max(28px,env(safe-area-inset-bottom)) max(16px,env(safe-area-inset-left))}" in html_part
    assert "input,select,textarea,#input,#chatSearch{font-size:16px}" in html_part
    assert "#projectSelect{height:32px;min-height:32px;line-height:30px;font-size:16px;max-width:126px}" in html_part
    assert "#send,#stop{position:sticky;" not in html_part, "#send/#stop must not use position:sticky and occlude .actions buttons on 390px"
    assert "#paletteBtn,#status,#topWinStrip{display:none!important}" in html_part
    for obsolete_id in (
        "thinkBtn", "toolsBtn", "webBtn", "modePills", "recStopBtn", "mobileModesBtn",
        "mobileModesBadge", "mobileModesMenu", "thinkMobBtn", "toolsMobBtn", "webMobBtn",
        "plusModesBadge", "libBtn", "libBtnLabel", "libCountBadge", "libDropdown",
        "researchQuickBtn", "useResearch", "contextLibraryPanel", "libDdManageBtn", "libBooksPopup",
        "newWinQuickBtn", "projectQuickBtn", "projectMenuTag", "libMenuBtn", "libMenuTag",
    ):
        assert f'id="{obsolete_id}"' not in html_part, f"Obsolete/duplicate UI clutter #{obsolete_id} must be removed"
    assert "#configMenuBtn,#mic,#plusBtn{width:36px;min-width:36px;height:36px;min-height:36px;padding:0;flex:none}" in html_part
    for menu_toggle in ('id="thinkMenuBtn" class="toggle" aria-pressed="true"',
                        'id="toolsMenuBtn" class="toggle" aria-pressed="true"',
                        'id="webMenuBtn" class="toggle" aria-pressed="true"'):
        assert menu_toggle in html_part

    # 4. #scrim sits cleanly beside #sidebar (never occluded!) & drawer/inert sync on openPanel/resize
    assert "#scrim{position:absolute;top:0;right:0;bottom:0;left:min(86vw,320px);z-index:444;" in html_part
    assert "if (narrow.matches && navOpen()) setNav(false);" in js_part
    assert "if (narrow.matches || mainWin.mode === 'max') panel.style.zIndex = '';" in js_part
    assert "if (mainWin.mode === 'floating') {" in js_part


def test_helix_os_floating_windows_3d_script_terminal_apps_and_five_tools() -> None:
    raw = UI_PATH.read_bytes()
    assert b"\r\n" not in raw, "ui.html must stay strict LF"
    txt = raw.decode("utf-8")
    assert "innerHTML" not in txt
    assert "new Function" not in txt and "eval(" not in txt
    html_part, js_part = txt.split("<script>", 1)

    # 1. All 7 OS window launchers in #menu + #i-terminal SVG symbol
    assert '<symbol id="i-terminal"' in html_part
    for btn_id in (
        "open3DStudioBtn", "openTerminalBtn", "openAudioDeckBtn",
        "openMediaInspectorBtn", "openGpuHudBtn", "openFileExplorerBtn", "openDataPlotterBtn",
    ):
        assert f'id="{btn_id}"' in html_part, f"Missing OS window menu button #{btn_id}"

    # 2. All 9 HELIX OS floating window functions + strict sandbox (NO allow-same-origin!) + envelope router
    for tok in (
        "function openOSWindow(",
        "function open3DStudioWindow(",
        "function openScriptWindow(",
        "function openTerminalWindow(",
        "function appendTerminalEntry(",
        "function openCustomAppWindow(",
        "function openAudioDeckWindow(",
        "function openMediaInspectorWindow(",
        "function openGpuHudWindow(",
        "function openFileExplorerWindow(",
        "function openDataPlotterWindow(",
        "function evalMathExpr(",
        "function describe3DMesh(",
        "function handleWindowArtifactEvent(",
        "function maybeOpenWindowFromToolPayload(",
        "const sandbox = 'allow-scripts allow-forms allow-downloads';",
        "recordToolStartInTerminal(info);",
        "recordToolResultInTerminal(info);",
        "window.helixOS = {",
        "openScriptWindow({filename:inferScriptFilename(block.lang)",
        "termAutoPop:'helix.termAutoPop'",
    ):
        assert tok in js_part, f"Missing HELIX OS window token: {tok}"

    # Custom app sandbox must NEVER include allow-same-origin
    m_custom = re.search(r"function openCustomAppWindow\(opts\) \{.*?\n\}", js_part, re.S)
    assert m_custom is not None
    assert "allow-same-origin" not in m_custom.group(0)
    assert "allow-scripts allow-forms allow-downloads" in m_custom.group(0)

    # 3. Node execution proof of 3D primitives, OBJ/STL round-trip, describe3DMesh metrics, and safe evalMathExpr
    node = shutil.which("node")
    if node:
        def grab(sig: str) -> str:
            m = re.search(rf"function {sig}\([^)]*\) \{{.*?\n\}}", js_part, re.S)
            assert m is not None, f"Could not extract {sig}"
            return m.group(0)

        harness = "\n".join([
            "const assert = require('node:assert/strict');",
            "function normalizeHex(v){const s=String(v||'').trim().replace(/^#/,'');return /^[0-9a-fA-F]{6}$/.test(s)?'#'+s.toLowerCase():'';}",
            "function hexToRgb(h){const s=normalizeHex(h)||'#5c98f8';return [parseInt(s.slice(1,3),16),parseInt(s.slice(3,5),16),parseInt(s.slice(5,7),16)];}",
            grab("hexToUnitRgb"),
            grab("buildPrimitiveMesh"),
            grab("parseObjMesh"),
            grab("parseStlMesh"),
            grab("transformMesh"),
            grab("composePartsMesh"),
            grab("describe3DMesh"),
            grab("serializeMeshToObj"),
            grab("evalMathExpr"),
            """
const box = buildPrimitiveMesh('box', '#4f86f7');
const dBox = describe3DMesh(box, {name:'unit-box'});
assert.equal(dBox.vertices, 8);
assert.equal(dBox.faces, 12);
assert.equal(dBox.watertight, true);
assert.equal(dBox.manifold, true);
assert.equal(dBox.symmetry.x, true);
assert.equal(dBox.symmetry.y, true);
assert.equal(dBox.symmetry.z, true);
const obj = serializeMeshToObj(box, 'unit-box');
const reObj = parseObjMesh(obj);
assert.equal(reObj.vertCount, 8);
assert.equal(reObj.faceCount, 12);

const stlAscii = 'solid tri\\nfacet normal 0 0 1\\nouter loop\\nvertex 0 0 0\\nvertex 1 0 0\\nvertex 0 1 0\\nendloop\\nendfacet\\nendsolid tri\\n';
const stl = parseStlMesh(stlAscii);
assert.equal(stl.vertCount, 3);
assert.equal(stl.faceCount, 1);

const comp = composePartsMesh([{name:'base', primitive:'box', scale:1}, {name:'top', primitive:'cone', translate:[0,1,0]}]);
assert.deepEqual(comp.parts, ['base', 'top']);
assert.ok(comp.faceCount > 20);

assert.ok(Math.abs(evalMathExpr('sin(pi / 2) + 2^3', 0) - 9) < 1e-9);
assert.ok(Math.abs(evalMathExpr('2 * x^2 - 3 * x + 1', 4) - 21) < 1e-9);
assert.ok(Number.isNaN(evalMathExpr('window.alert(1)', 0)));
"""
        ])
        res = subprocess.run([node, "-e", harness], capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, res.stderr



    # 4. All forensic audit #75 P0/P1/P2 fixes verified in source
    for tok in (
        "function authHeaders()",
        "url:objText ? undefined : item.uri",
        "source:'library',readOnly:true",
        "if (item.readOnly)",
        "state.modalPanel = p;",
        "p.close = () => (p.winId ? closeDesktopWindow(p.winId) : closePanel());",
        "p.close();",
        "openPanel(state.identity ? 'Settings' : 'Account',tab || '');",
        "show(tabs.some(tab => tab.dataset.tab === initialTab) ? initialTab : 'chat');",
        "metrics.requests_api_chat_stream",
        "let libReqSeq = 0;",
        "if (features.media_ingest && mediaFiles.length)",
        "MAX_BATCH_FILES = 4",
        "deriveCustomThemeVars(readCustomColors(),theme)",
        "if (existed && !opts.preserveOnReuse && typeof win.onClose === 'function')",
    ):
        assert tok in js_part, f"Missing forensic audit #75 JS fix: {tok}"
    assert "#sideTab{position:absolute;left:286px;top:50%;z-index:20;" in html_part
    assert ".attach-panel{position:absolute;left:8px;bottom:calc(100% + 6px);z-index:38;" in html_part
    assert "env(safe-area-inset-top)" in html_part
    assert ".os-3d-bar select,.os-audio-bar select,.os-plot-bar select{font-size:16px}" in html_part
    assert ".os-files-body>*{min-width:0;max-width:100%}" in html_part
    assert ".os-files-area{min-width:0;max-width:100%;white-space:pre-wrap;overflow-wrap:anywhere}" in html_part
    assert "if (!state.identity || state.stale) {\n      renderTree();" in js_part
    assert "if (narrow.matches || mainWin.mode === 'max') panel.style.zIndex = '';\n  else panel.style.zIndex = '210';" in js_part


def test_swiss_grid_mobile_touch_and_user_editable_context_window() -> None:
    raw = UI_PATH.read_bytes()
    assert b"\r\n" not in raw, "ui.html must stay strict LF"
    txt = raw.decode("utf-8")
    assert "innerHTML" not in txt
    assert "new Function" not in txt and "eval(" not in txt
    assert "<script src" not in txt and "<link " not in txt
    html_part, js_part = txt.split("<script>", 1)

    # 1. Unified Swiss-grid heights & zero-wrap single-row toolbars on Desktop + Mobile (360px/390px/430px/1440px)
    assert "#bar{display:flex;align-items:center;flex-wrap:nowrap;gap:8px;flex:none;height:52px;" in html_part
    assert "#status{display:flex;align-items:center;gap:7px;min-width:0;max-width:340px;height:34px;" in html_part
    assert "#topWinStrip button{min-height:34px;height:34px;" in html_part
    assert ".actions{display:flex;flex-wrap:nowrap;align-items:center;gap:6px;padding:6px 8px;min-width:0}" in html_part
    assert "#configMenuBtn,#mic,#plusBtn{width:32px;min-width:32px;height:32px;min-height:32px;padding:0;border:1px solid var(--line-2);" in html_part
    assert ".turn-foot .acts{display:flex;flex-wrap:nowrap;align-items:center;gap:4px;margin-left:auto;max-width:100%;overflow-x:auto;scrollbar-width:none;opacity:1}" in html_part
    assert ".code-head{display:flex;align-items:center;flex-wrap:nowrap;gap:6px;min-height:36px;" in html_part
    assert "#telemetry{display:flex;flex-wrap:nowrap;align-items:center;gap:16px;min-height:22px;margin-top:6px;padding:0 2px;white-space:nowrap;overflow:hidden;" in html_part
    assert ".att-head{display:flex;align-items:center;gap:7px;" in html_part
    assert ".att-lib-tools{display:flex;flex-wrap:wrap;align-items:center;gap:6px;" in html_part
    assert "Model &amp; Context" in html_part and "helix-research" not in txt

    # 2. @media(pointer:coarse) uses invisible ::after touch hit-area expansion instead of exploding compact toolbar boxes
    coarse_css = html_part.split("@media(pointer:coarse){", 1)[1].split("</style>", 1)[0]
    assert "min-width:44px!important" not in coarse_css, "pointer:coarse must not inflate compact icons to 44px boxes"
    assert ".panel-body:not(.os-sheet) input" in coarse_css
    assert ".wm-edit-btn::after" in coarse_css and "#attachments .chip button::after" in coarse_css
    assert 'content:"";position:absolute;inset:-6px' in coarse_css

    # 3. Mobile <= 760px single-row attachments, composer, OS toolbars, and desktop/mobile polish (#110)
    assert "#attachments{flex-wrap:nowrap;align-items:center;gap:6px;padding:8px 8px 2px;max-height:none;overflow-x:auto;overflow-y:hidden;scrollbar-width:none}" in html_part
    assert "#configMenuBtn,#mic,#plusBtn{width:36px;min-width:36px;height:36px;min-height:36px;padding:0;flex:none}" in html_part
    assert "#paletteFoot{display:none}" in html_part
    assert ".os-files-item{display:flex;align-items:center;justify-content:flex-start;" in html_part
    assert ".os-files-body.empty-tree{grid-template-rows:auto minmax(0,1fr)}" in html_part
    assert "body.classList.toggle('empty-tree',!files.size);" in js_part
    assert "anchor:'br'" in js_part and "opts.anchor === 'br'" in js_part
    assert "Idle · waiting for live tok/s" in js_part
    assert "window.innerWidth <= 480 ? '/command or prompt…'" in js_part
    assert "let wasNarrow = narrow.matches;" in js_part

    # 4. User-Editable Power-of-2 / 64-Aligned Context Window in Settings -> Model & Omni + Clickable #ctxCell + Real Compact Mobile Telemetry
    for dom_id in (
        "omniTextCtxGroup", "ctxWindowCard", "ctxWindowModeBadge", "ctxWindowPresets",
        "ctxWindowInput", "ctxWindowApplyBtn", "ctxWindowMeta",
    ):
        assert f'id="{dom_id}"' in html_part, f"Missing Context Window control #{dom_id}"
    for preset in (
        "0", "32768", "65536", "131072", "262144", "524288", "1048576",
        "16777216", "67108864", "268435456", "1073741824", "4294967296",
        "10737418240", "17179869184",
    ):
        assert f'data-ctx-preset="{preset}"' in html_part, f"Missing Context Window preset {preset}"
    assert 'id="ctxCell" role="button" tabindex="0"' in html_part
    assert "name:'model_max_context_tokens'" in js_part
    assert "function alignContextTokens(" in js_part
    assert "function compactCtx(" in js_part
    assert "function applyContextWindowInfo(" in js_part
    assert "compactCtxMq.addEventListener('change'" in js_part
    assert "Operator only" not in html_part and "Operator only" not in js_part
    assert "Only an operator can" not in txt
    assert "This account is not an operator." not in txt

    # 5. Node runtime proof: desktop exact vs mobile real-number compact formatting, 64-token snap, & model-change-only override rule
    node = shutil.which("node")
    if node:
        exact_fn = re.search(r"function exactInt\(value\) \{.*?\n\}", js_part, re.S)
        align_fn = re.search(r"function alignContextTokens\(value\) \{.*?\n\}", js_part, re.S)
        compact_fn = re.search(r"function compactCtx\(value\) \{.*?\n\}", js_part, re.S)
        ctx_fn = re.search(r"function setContext\(used, max, estimate\) \{.*?\n\}", js_part, re.S)
        apply_fn = re.search(r"function applyContextWindowInfo\(info, force\) \{.*?\n\}", js_part, re.S)
        assert all((exact_fn, align_fn, compact_fn, ctx_fn, apply_fn))
        harness = "\n".join([
            "const assert = require('node:assert/strict');",
            "let isMobile = false;",
            "global.window = { matchMedia: () => ({ matches: isMobile }), _syncContextWindowUI: null };",
            "const els = { ctxText: { textContent: '' }, ctxFill: { style: { width: '' } }, ctxCell: { dataset: {}, title: '', attrs: {}, classList: { s: new Set(), toggle(k, on) { if (on) this.s.add(k); else this.s.delete(k); } }, setAttribute(k, v) { this.attrs[k] = v; } } };",
            "const $ = id => els[id];",
            "const CTX_BUSY_TIP = 'Finish or stop generation before changing context window';",
            "const CTX_PAGE_SIZE = 64, CTX_MAX_CAP = 68719476736;",
            "const state = { busy: false, context: { used: 0, max: 10737418240, nativeMax: 10737418240, modelId: 'model-a', overrideActive: false, estimate: false } };",
            exact_fn.group(0),
            align_fn.group(0),
            compact_fn.group(0),
            ctx_fn.group(0),
            apply_fn.group(0),
            """
// 64-token KV-page snap alignment
assert.equal(alignContextTokens(0), 0);
assert.equal(alignContextTokens(1), 64);
assert.equal(alignContextTokens(96), 128);
assert.equal(alignContextTokens(100000), 100032);
assert.equal(alignContextTokens(1048576), 1048576);
assert.equal(alignContextTokens(10737418240), 10737418240);
assert.equal(alignContextTokens(17179869184), 17179869184);
assert.equal(alignContextTokens(999999999999), 68719476736);

// Desktop exact full binary integers
isMobile = false;
setContext(12450, 10737418240, false);
assert.equal(els.ctxText.textContent, '12,450 / 10,737,418,240');
assert.equal(els.ctxCell.title, 'Context: 12,450 / 10,737,418,240 tokens');

// Mobile compact derived strictly from REAL selected binary & decimal numbers (never hardcoded 1M!)
isMobile = true;
setContext(0, 10737418240, false);
assert.equal(els.ctxText.textContent, '0 / 10.7B');
assert.equal(els.ctxCell.title, 'Context: 0 / 10,737,418,240 tokens');

setContext(12450, 1073741824, false);
assert.equal(els.ctxText.textContent, '12.5K / 1B');
assert.equal(els.ctxCell.title, 'Context: 12,450 / 1,073,741,824 tokens');

setContext(4200, 1048576, true);
assert.equal(els.ctxText.textContent, '~4.2K / 1M');
assert.equal(els.ctxCell.title, 'Context: 4,200 / 1,048,576 tokens');

setContext(512, 131072, false);
assert.equal(els.ctxText.textContent, '512 / 128K');
assert.equal(els.ctxCell.title, 'Context: 512 / 131,072 tokens');

setContext(512, 17179869184, false);
assert.equal(els.ctxText.textContent, '512 / 16B');

// User sets manual override (256M = 2^28): partial payload without override flag must NOT clobber it for same model!
applyContextWindowInfo({ max_context_tokens: 268435456, native_max_context_tokens: 10737418240, model_id: 'model-a', context_override_active: true }, true);
assert.equal(state.context.max, 268435456);
assert.equal(state.context.overrideActive, true);
assert.equal(els.ctxText.textContent, '512 / 256M');

applyContextWindowInfo({ max_context_tokens: 10737418240, model_id: 'model-a' }, false);
assert.equal(state.context.max, 268435456, 'Partial same-model update must not clobber user override');

// Model changes with different native context (authoritative backend reset): updates cleanly!
applyContextWindowInfo({ max_context_tokens: 262144, native_max_context_tokens: 262144, model_id: 'model-b', context_override_active: false }, false);
assert.equal(state.context.max, 262144);
assert.equal(state.context.overrideActive, false);
assert.equal(els.ctxText.textContent, '512 / 256K');
""",
        ])
        res = subprocess.run([node, "-e", harness], capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, res.stderr


def test_context_window_busy_lock_token_persistence_library_preservation_and_composer_cleanup() -> None:
    raw = UI_PATH.read_bytes()
    assert b"\r\n" not in raw, "ui.html must stay strict LF"
    txt = raw.decode("utf-8")
    assert "innerHTML" not in txt
    assert "new Function" not in txt and "eval(" not in txt
    html_part, js_part = txt.split("<script>", 1)

    # 1. Mid-generation context window lock hooks & exact tooltip
    busy_tip = "Finish or stop generation before changing context window"
    assert busy_tip in js_part
    assert "function syncContextWindowLock(" in js_part
    assert "syncContextWindowLock();" in js_part
    assert "if (state.busy) {feedback(CTX_BUSY_TIP); return;}" in js_part
    assert "#ctxCell.locked{opacity:.58;cursor:not-allowed}" in html_part
    assert ".ctx-card.locked{opacity:.72;border-style:dashed}" in html_part
    assert "window._syncSystemCtxRow" in js_part

    # 2. Monotonic sequencing & cross-window sync so saves persist and never clobber or drop token counts
    assert "let ctxReqSeq = 0;" in js_part
    assert "statusCtxSeq === ctxReqSeq" in js_part
    assert "statusLibSeq === libReqSeq" in js_part
    assert "initStatusSeq !== ctxReqSeq" in js_part
    assert "type:'context-window-sync'" in js_part
    assert "let persistedTotal = 0;" in js_part

    # 3. Split composer cleanup (#306): Config -> Mic -> Attach in .actions; ZERO count badges;
    #    all toggles + Library inside #configMenu; pure Attachments inside #composeMenu
    m_act = re.search(r'<div class="actions">(.*?)</div>', html_part, re.S)
    assert m_act is not None
    actions_html = m_act.group(1)
    assert 'id="plusModesBadge"' not in html_part and "plusModesBadge" not in js_part
    assert re.search(
        r'<button[^>]*id="configMenuBtn"[^>]*>.*?</button>\s*'
        r'<button[^>]*id="mic"[^>]*>.*?</button>\s*'
        r'<button[^>]*id="plusBtn"[^>]*>.*?</button>\s*'
        r'<button[^>]*id="send"',
        actions_html,
        re.S,
    ), ".actions must order #configMenuBtn -> #mic -> #plusBtn -> #send cleanly"
    assert "() => $('thinkMenuBtn').click()" in js_part
    assert "() => $('toolsMenuBtn').click()" in js_part
    assert "() => $('webMenuBtn').click()" in js_part

    # 3b. Zero redundant token-count parenthetical in Settings header & zero Settings/modal filler subtitles
    assert "'Text & Context ('" not in js_part, "Settings Text & Context header must not append redundant token parenthetical"
    for fluff in (
        "Fine-tune every lobe of the unified Omni model",
        "Each theme applies a curated surface palette",
        "Customize the primary and secondary HELIX colors",
        "Appearance changes apply straight away",
        "One Linked Omni Brain",
        "0 (Auto model native)",
    ):
        assert fluff not in txt, f"Redundant Settings fluff copy still present: {fluff}"

    # 4. Node runtime proof: busy lock, token preservation across context save, library persistence, & + badge counts
    node = shutil.which("node")
    if node:
        def grab(sig: str) -> str:
            m = re.search(rf"function {sig}\([^)]*\) \{{.*?\n\}}", js_part, re.S)
            assert m is not None, f"Could not extract {sig}"
            return m.group(0)

        harness = "\n".join([
            "const assert = require('node:assert/strict');",
            "let isMobile = false;",
            "let syncUICount = 0, syncSysCount = 0;",
            "global.window = { matchMedia: () => ({ matches: isMobile }), _syncContextWindowUI: () => { syncUICount++; }, _syncSystemCtxRow: () => { syncSysCount++; } };",
            "function makeEl() {",
            "  const attrs = {}, cls = new Set(), tag = { textContent: '' };",
            "  return {",
            "    hidden: false, textContent: '', title: '', dataset: {}, style: {},",
            "    classList: { toggle(k, on) { if (on) cls.add(k); else cls.delete(k); }, has(k) { return cls.has(k); } },",
            "    setAttribute(k, v) { attrs[k] = String(v); }, getAttribute(k) { return attrs[k]; },",
            "    querySelector(sel) { return sel === '.state-tag' ? tag : null; }, _tag: tag,",
            "  };",
            "}",
            "const els = {",
            "  ctxText: makeEl(), ctxFill: makeEl(), ctxCell: makeEl(), speedText: makeEl(),",
            "  configMenuBtn: makeEl(), plusBtn: makeEl(), libClearBtn: makeEl(),",
            "  thinkMenuBtn: makeEl(), toolsMenuBtn: makeEl(), webMenuBtn: makeEl(),",
            "};",
            "const $ = id => els[id] || null;",
            "const CTX_BUSY_TIP = 'Finish or stop generation before changing context window';",
            "const features = { thinking: true, tools: true, web_search: true };",
            "const prefs = { thinking: '', tools: '', webSearch: '' };",
            "const wantsThinking = () => prefs.thinking !== 'false';",
            "const wantsTools = () => prefs.tools !== 'false';",
            "const wantsWeb = () => prefs.webSearch !== 'false';",
            "const state = {",
            "  busy: false, chatTokens: 4500, files: [], project: { room: '' },",
            "  telemetry: { tps: null, tokens: 0, ttftMs: 0, cachePct: null, cacheCached: 0, cacheEval: 0 },",
            "  context: { used: 18500, max: 1048576, nativeMax: 10737418240, modelId: 'qwen4', overrideActive: false, estimate: false, measured: true, measuredUsed: 18500 },",
            "  library: { sections: [{ id: 'sec_a', name: 'Specs', book_count: 2, included_count: 2, estimated_tokens: 14000, active_tokens: 14000, books: [] }], active_selection: 'sec_a', files: [], file_count: 2, active_file_count: 2, total_bytes: 56000, estimated_tokens: 14000, uploading: false },",
            "};",
            "function renderLibraryDropdown() {}",
            grab("exactInt"),
            grab("compactCtx"),
            grab("setRate"),
            grab("setContext"),
            grab("syncContextWindowLock"),
            grab("applyContextWindowInfo"),
            grab("librarySectionsList"),
            grab("activeLibraryLabel"),
            grab("syncConfigMenuButton"),
            grab("syncAttachButton"),
            grab("renderContextLibrary"),
            grab("syncToggles"),
            grab("createRateTracker"),
            r"""
// 1. Saving a new context window preserves measured token count AND active Library selection (reflected on #plusBtn!)
renderContextLibrary();
assert.equal(activeLibraryLabel(), 'Specs');
assert.equal(els.plusBtn.dataset.active, 'true');
assert.match(els.plusBtn.title, /Library: Specs/);

applyContextWindowInfo({ max_context_tokens: 67108864, native_max_context_tokens: 10737418240, model_id: 'qwen4', context_override_active: true }, true);
assert.equal(state.context.used, 18500, 'Token count must persist across context window save');
assert.equal(state.context.max, 67108864);
assert.equal(els.ctxText.textContent, '18,500 / 67,108,864');
assert.equal(state.library.active_selection, 'sec_a', 'Library selection must not turn off on context save');
renderContextLibrary();
assert.equal(activeLibraryLabel(), 'Specs');
assert.match(els.plusBtn.title, /Library: Specs/);

// Even with 0 active files (e.g. empty section or All before books upload), active selection stays ON (not 'None')
state.library.active_selection = 'all';
state.library.active_file_count = 0;
renderContextLibrary();
assert.equal(activeLibraryLabel(), 'All Sections');
assert.equal(els.plusBtn.dataset.active, 'true');
assert.match(els.plusBtn.title, /Library: All Sections/);

// 2. Mid-generation busy lock disables #ctxCell with exact tooltip and notifies Settings UI
state.busy = true;
syncContextWindowLock();
assert.equal(els.ctxCell.classList.has('locked'), true);
assert.equal(els.ctxCell.getAttribute('aria-disabled'), 'true');
assert.equal(els.ctxCell.title, CTX_BUSY_TIP);
assert.ok(syncUICount >= 1 && syncSysCount >= 1);

state.busy = false;
syncContextWindowLock();
assert.equal(els.ctxCell.classList.has('locked'), false);
assert.equal(els.ctxCell.getAttribute('aria-disabled'), 'false');
assert.match(els.ctxCell.title, /18,500 \/ 67,108,864/);

// 3. Config button strictly tracks Think/Tools/Web ONLY (no Research, no Library, no count badge!)
syncToggles();
assert.equal(els.configMenuBtn.dataset.active, 'true');
assert.equal(els.configMenuBtn.title, 'Chat behavior (Think, Tools, Web)');
prefs.thinking = 'false'; prefs.tools = 'false'; prefs.webSearch = 'false';
syncToggles();
assert.equal(els.configMenuBtn.dataset.active, 'false');
assert.equal(els.configMenuBtn.title, 'Chat behavior: Think, Tools, Web');

// 4. Live rolling tok/s meter fluctuates genuinely with burst vs slow decode (#331)
const tracker = createRateTracker(700, 0.4);
for (let i = 0; i < 40; i++) tracker.push(1000 + i * 10, 1); // 100 tok/s fast burst over 400ms
const fastRate = tracker.sample(1400);
assert.ok(fastRate > 75 && fastRate < 125, 'Expected fast burst ~100 tok/s, got ' + fastRate);
for (let i = 1; i <= 10; i++) tracker.push(1400 + i * 100, 1); // slows down to 10 tok/s over next 1000ms
const slowRate = tracker.sample(2400);
assert.ok(slowRate < 25, 'Expected rolling rate to drop cleanly on slowdown, got ' + slowRate);
assert.ok(fastRate > slowRate * 3, 'Live rolling rate must genuinely fluctuate instead of freezing on cumulative average');
// Final turn average cleanly overwrites live rolling rate via setRate
setRate(47.3);
assert.equal(els.speedText.textContent, '47.3');
""",
        ])
        res = subprocess.run([node, "-e", harness], capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, res.stderr



