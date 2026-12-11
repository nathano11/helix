"""Agent Hierarchy / Swarm window, per-agent chat and live-checker UI contract for qwen_learning/ui.html."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_PATH = REPO_ROOT / "qwen_learning" / "ui.html"
SERVICE_PATH = REPO_ROOT / "qwen_learning" / "service.py"


def _ui() -> tuple[str, str, str]:
    raw = UI_PATH.read_bytes()
    assert b"\r\n" not in raw, "ui.html must stay strict LF"
    txt = raw.decode("utf-8")
    html_part, js_part = txt.split("<script>", 1)
    return txt, html_part, js_part


def _grab(js_part: str, signature: str) -> str:
    m = re.search(rf"function {signature}\([^)]*\) \{{.*?\n\}}", js_part, re.S)
    assert m is not None, f"Could not extract function {signature}"
    return m.group(0)


def _agent_block(js_part: str) -> str:
    start = js_part.index("const AGENT_STATUS_WORDS")
    end = js_part.index("\n/* ---------- Unified window artifact envelope router", start)
    return js_part[start:end]


def _run_node(source: str) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as fh:
        fh.write(source)
        tmp = Path(fh.name)
    try:
        res = subprocess.run([node, str(tmp)], capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, res.stderr or res.stdout
    finally:
        tmp.unlink(missing_ok=True)


def test_agents_window_functions_exist_and_are_wired_everywhere() -> None:
    txt, html_part, js_part = _ui()
    assert "innerHTML" not in txt

    for tok in (
        "function openAgentHierarchyWindow(env)",
        "function openAgentChatWindow(agent)",
        "function normalizeAgentOverview(",
        "function buildAgentForest(",
        "function appendMentionText(",
        "function checkerBadgeText(",
        "function showCheckerBadge(",
    ):
        assert tok in js_part, f"Missing agents/checker UI token: {tok}"

    # Envelope router + tool payload kind list + SSE window event names + window.helixOS
    router = _grab(js_part, "handleWindowArtifactEvent")
    assert "kind === 'agent_hierarchy'" in router and "return openAgentHierarchyWindow(env);" in router
    assert router.index("kind === 'agent_hierarchy'") < router.index("kind === 'window_app'")
    payload = _grab(js_part, "maybeOpenWindowFromToolPayload")
    kinds = re.search(r"\[('studio_3d'.*?)\]\.includes\(k\)", payload)
    assert kinds is not None and "'agent_hierarchy'" in kinds.group(1)
    assert "name === 'agent_hierarchy'" in js_part
    helix_os = js_part.split("window.helixOS = {", 1)[1].split("};", 1)[0]
    assert "openAgentHierarchyWindow," in helix_os and "openAgentChatWindow," in helix_os

    # "Agents" launcher lives in the same #menu Actions list as File Explorer / GPU HUD, plus the palette
    m_menu = re.search(r'<nav class="menu" id="menu"[^>]*>(.*?)</nav>', html_part, re.S)
    assert m_menu is not None
    menu_html = m_menu.group(1)
    assert 'id="openAgentsBtn"' in menu_html and "<span>Agents</span>" in menu_html
    assert menu_html.index('id="openFileExplorerBtn"') < menu_html.index('id="openAgentsBtn"')
    assert "if ($('openAgentsBtn')) $('openAgentsBtn').onclick = () => {setPopup('menu','menuBtn',false); openAgentHierarchyWindow({});};" in js_part
    assert "add('Agents','Action',() => openAgentHierarchyWindow({})" in js_part

    # Backend contract: GET + POST ops used by the window exist in service.py
    svc = SERVICE_PATH.read_text(encoding="utf-8")
    assert '"/api/agents"' in svc
    block = _agent_block(js_part)
    assert "api('/api/agents')" in block
    for op in ("op:'chat'", "op:'transcript'", "op:'control'", "op:'board_post'"):
        assert op in block, f"Agents window never sends {op}"
        assert op.split(":")[1].strip("'") in svc
    # Polling every ~3 s and stopping when closed (or detached on mobile)
    hier = _grab(js_part, "openAgentHierarchyWindow")
    assert "Number(o.poll_ms) || 3000" in hier
    assert "timer = setInterval(poll,pollMs);" in hier and "clearInterval(timer);" in hier
    assert "handle.setOnClose(stop);" in hier and "root.isConnected" in hier
    chat = _grab(js_part, "openAgentChatWindow")
    for label in ("'Pause'", "'Resume'", "'Stop'", "'Send'"):
        assert label in chat, f"Agent chat window missing control {label}"


def test_checker_sse_event_loop_note_and_unbounded_length_path() -> None:
    _, html_part, js_part = _ui()
    assert "else if (name === 'checker') view.checker(info);" in js_part
    assert "view.checker = info => {" in js_part and "showCheckerBadge(shell,info)" in js_part
    assert ".checker-badge{" in html_part and ".checker-badge.warn{" in html_part
    assert "stats.finish_reason === 'loop') note = 'Stopped: repetition loop detected.';" in js_part
    # Generation is unbounded: no length-limit note and Continue is offered only after a user Stop.
    assert "Reply reached the length limit." not in js_part
    assert "finish_reason === 'length'" not in js_part
    assert "else if (stopped) offerAgain(view.shell,'continue',job,pair);" in js_part


def test_all_inline_scripts_pass_node_check() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    txt, _, _ = _ui()
    blocks = re.findall(r"<script>(.*?)</script>", txt, re.S)
    assert blocks, "no inline <script> blocks found"
    js = "\n;\n".join(blocks).replace("__TOKEN__", '"tok"').replace("__CHAT_LIMITS__", "{}")
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as fh:
        fh.write(js)
        tmp = Path(fh.name)
    try:
        res = subprocess.run([node, "--check", str(tmp)], capture_output=True, text=True, timeout=20)
        assert res.returncode == 0, res.stderr
    finally:
        tmp.unlink(missing_ok=True)


FAKE_DOM = r"""
const assert = require('node:assert/strict');
const SVG_NS = 'http://www.w3.org/2000/svg';
class TextNode {
  constructor(t) {this.data = String(t); this.parent = null; this.children = []; this.className = '';}
  get textContent() {return this.data;}
  remove() {if (this.parent) {this.parent.children = this.parent.children.filter(c => c !== this); this.parent = null;}}
}
class El {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase(); this.children = []; this.parent = null; this.attrs = {};
    this.dataset = {}; this.className = ''; this._text = ''; this.hidden = false; this.disabled = false;
    this.scrollTop = 0; this.scrollHeight = 100; this.clientHeight = 50; this.style = {}; this.value = '';
  }
  get textContent() {return this._text + this.children.map(c => c.textContent).join('');}
  set textContent(v) {this._text = String(v); for (const c of this.children) c.parent = null; this.children = [];}
  append(...xs) {for (const x of xs) {if (x.parent) x.remove(); x.parent = this; this.children.push(x);}}
  prepend(...xs) {for (const x of xs.reverse()) {if (x.parent) x.remove(); x.parent = this; this.children.unshift(x);}}
  replaceChildren(...xs) {for (const c of this.children) c.parent = null; this.children = []; this._text = ''; this.append(...xs);}
  remove() {if (this.parent) {this.parent.children = this.parent.children.filter(c => c !== this); this.parent = null;}}
  setAttribute(k, v) {this.attrs[k] = String(v);}
  getAttribute(k) {return k in this.attrs ? this.attrs[k] : null;}
  get isConnected() {let n = this; while (n.parent) n = n.parent; return n === document.body;}
  focus() {document.activeElement = this;}
  findAll(cls) {
    const out = [], stack = [...this.children];
    while (stack.length) {
      const c = stack.shift();
      if ((' ' + c.className + ' ').includes(' ' + cls + ' ')) out.push(c);
      stack.push(...c.children);
    }
    return out;
  }
  querySelector(sel) {return this.findAll(sel.replace(/^\./,''))[0] || null;}
}
globalThis.document = {
  body:new El('body'), hidden:false, activeElement:null,
  createElement:t => new El(t), createElementNS:(ns, t) => new El(t), createTextNode:t => new TextNode(t),
};
const intervals = [];
globalThis.setInterval = (fn, ms) => {intervals.push({fn, ms, cleared:false}); return intervals.length;};
globalThis.clearInterval = id => {if (intervals[id - 1]) intervals[id - 1].cleared = true;};
const flush = () => new Promise(r => setTimeout(r, 0));
const feedbacks = [];
function feedback(msg) {feedbacks.push(msg);}
const windows = [];
function openOSWindow(opts) {
  const existing = windows.find(w => w.opts.singletonKey === opts.singletonKey && w.host.isConnected);
  if (existing) return Object.assign({}, existing.handle, {reused:true});
  const host = new El('div');
  document.body.append(host);
  const w = {opts, host, onClose:null};
  w.handle = {mode:'desktop', host, reused:false,
    setOnClose(fn) {w.onClose = fn;},
    close() {host.remove(); if (w.onClose) w.onClose();}};
  windows.push(w);
  return w.handle;
}
"""


def test_agents_window_runtime_with_fake_dom() -> None:
    _, _, js_part = _ui()
    harness = "\n".join([
        FAKE_DOM,
        _grab(js_part, "node"),
        _grab(js_part, "icon"),
        _grab(js_part, "humanKey"),
        _grab(js_part, "checkerBadgeText"),
        _grab(js_part, "showCheckerBadge"),
        _agent_block(js_part),
        r"""
const calls = [];
let overview = {
  ok:true, plan:{goal:'Ship v0.3'},
  tree:{roots:[]},
  roster:[
    {id:'a1', name:'Planner', role:'lead', parent_id:null, status:'running', run_count:1, messages:[]},
    {id:'a2', name:'Worker', role:'coder', parent_id:'a1', status:'idle', run_count:0, messages:[]},
  ],
  board:{head:3, messages:[
    {seq:2, agent_id:'a1', agent_name:'Planner', text:'starting', mentions:[]},
    {seq:3, agent_id:'user', agent_name:'user', text:'ping @Worker and mail a@b.c', mentions:['Worker']},
  ]},
};
async function api(path, body) {
  calls.push([path, body]);
  assert.equal(path, '/api/agents');
  if (body === undefined) return overview;
  if (body.op === 'transcript') return {ok:true, agent_id:body.agent_id, messages:[
    {from_agent_id:'user', from_agent_name:'user', to_agent_id:body.agent_id, kind:'user_chat', content:'hi'},
    {from_agent_id:body.agent_id, from_agent_name:'Planner', to_agent_id:'user', kind:'chat_reply', content:'hello there'},
  ]};
  if (body.op === 'chat') return {ok:true, reply:'on it', agent:{id:body.agent_id, status:'idle', run_count:2}, messages:[
    {from_agent_id:'user', kind:'user_chat', content:body.message},
    {from_agent_id:body.agent_id, to_agent_id:'user', kind:'chat_reply', content:'on it'},
  ]};
  if (body.op === 'control') {
    const status = body.action === 'pause' ? 'paused' : (body.action === 'stop' ? 'stopped' : 'idle');
    overview = Object.assign({}, overview, {roster:overview.roster.map(a => a.id === body.agent_id ? Object.assign({}, a, {status}) : a)});
    return {ok:true, agent:{id:body.agent_id, status}};
  }
  if (body.op === 'board_post') return {ok:true};
  throw new Error('unexpected op ' + body.op);
}

(async () => {
  // --- pure helpers ---
  const n1 = normalizeAgentOverview(overview);
  assert.equal(n1.agents.length, 2);
  assert.equal(n1.head, 3);
  assert.equal(n1.board.length, 2);
  assert.equal(n1.plan.goal, 'Ship v0.3');
  const n2 = normalizeAgentOverview({schema:'helix.window_event.v1', kind:'agent_hierarchy',
    agents:[{id:'z', name:'Z', status:'PAUSED'}], board:[{seq:9, text:'x'}], board_head:9});
  assert.equal(n2.agents[0].status, 'paused');
  assert.equal(n2.agents[0].role, 'worker');
  assert.equal(n2.head, 9);
  const n3 = normalizeAgentOverview({ok:true, window_event:{agents:[{id:'w'}], board:[], board_head:0}});
  assert.equal(n3.agents[0].id, 'w');

  const forest = buildAgentForest([
    {id:'r', parent_id:null}, {id:'c', parent_id:'r'}, {id:'o', parent_id:'gone'},
    {id:'x', parent_id:'y'}, {id:'y', parent_id:'x'},
  ]);
  const ids = forest.map(f => f.agent.id);
  assert.ok(ids.includes('r') && ids.includes('o'));
  assert.equal(forest.find(f => f.agent.id === 'r').children[0].agent.id, 'c');
  assert.ok(ids.includes('x') || ids.includes('y'), 'cycle members must still be reachable');

  const p = new El('p');
  appendMentionText(document, p, 'ping @worker-1, mail a@b.c and @all');
  const mentions = p.findAll('os-agents-mention').map(m => m.textContent);
  assert.deepEqual(mentions, ['@worker-1', '@all']);
  assert.equal(p.textContent, 'ping @worker-1, mail a@b.c and @all');

  // --- checker badges ---
  const loop = checkerBadgeText({kind:'loop_stop', severity:'high', excerpt:'again and again', correction:'Stop repeating.'});
  assert.equal(loop.label, 'Loop stopped');
  assert.equal(loop.warn, true);
  const mistake = checkerBadgeText({kind:'mistake_flag', severity:'medium', excerpt:'2+2=5', correction:'2+2=4'});
  assert.equal(mistake.label, 'Possible mistake');
  assert.equal(mistake.detail, '2+2=5');
  assert.equal(mistake.correction, '2+2=4');
  assert.equal(checkerBadgeText({kind:'correction', correction:'Use the newer API.'}).detail, 'Use the newer API.');
  const shell = {body:new El('div')};
  const badge = showCheckerBadge(shell, {kind:'mistake_flag', excerpt:'2+2=5', correction:'2+2=4'});
  assert.ok(badge && badge.className.startsWith('checker-badge'));
  assert.ok(badge.textContent.includes('Possible mistake') && badge.textContent.includes('2+2=4'));
  assert.equal(showCheckerBadge(shell, null), null);

  // --- hierarchy window: tree, summary, polling ---
  openAgentHierarchyWindow({});
  await flush();
  const hierWin = windows[0];
  assert.equal(hierWin.opts.kind, 'agent_hierarchy');
  assert.equal(intervals.length, 1);
  assert.equal(intervals[0].ms, 3000);
  const host = hierWin.host;
  assert.ok(host.textContent.includes('Ship v0.3'));
  const rows = host.findAll('os-agents-row');
  assert.deepEqual(rows.map(r => r.findAll('os-agents-dot')[0].dataset.status), ['running', 'idle']);
  assert.ok(rows[0].textContent.includes('Planner') && rows[1].textContent.includes('Worker'));
  assert.ok(host.findAll('os-agents-sum')[0].textContent.includes('2 agents'));
  assert.ok(host.findAll('os-agents-sum')[0].textContent.includes('1 running'));
  // collapse Planner hides Worker's subtree
  const twisty = host.findAll('os-agents-twisty')[0];
  assert.equal(twisty.getAttribute('aria-expanded'), 'true');
  twisty.onclick();
  assert.equal(host.findAll('os-agents-kids')[0].hidden, true);
  host.findAll('os-agents-twisty')[0].onclick();
  assert.equal(host.findAll('os-agents-kids')[0].hidden, false);

  // board tab: "#seq agent: text" with @mentions highlighted, and posting
  const boardLines = host.findAll('os-agents-msg');
  assert.equal(boardLines.length, 2);
  assert.ok(boardLines[1].textContent.startsWith('#3 user: ping @Worker'));
  assert.deepEqual(boardLines[1].findAll('os-agents-mention').map(m => m.textContent), ['@Worker']);
  const boardForm = host.findAll('os-agents-post')[0];
  boardForm.children[0].value = '@all status?';
  await boardForm.onsubmit({preventDefault() {}});
  assert.deepEqual(calls.find(c => c[1] && c[1].op === 'board_post')[1], {op:'board_post', text:'@all status?'});
  assert.equal(boardForm.children[0].value, '');

  // poll picks up a newly spawned agent
  overview = Object.assign({}, overview, {roster:overview.roster.concat([{id:'a3', name:'Critic', role:'review', parent_id:'a1', status:'paused'}])});
  await intervals[0].fn();
  assert.ok(host.findAll('os-agents-row').some(r => r.textContent.includes('Critic')));

  // a tool window_event re-uses the open window and applies the seed directly
  openAgentHierarchyWindow({schema:'helix.window_event.v1', kind:'agent_hierarchy',
    agents:[{id:'a1', name:'Planner', status:'idle'}, {id:'a9', name:'Scout', parent_id:'a1', status:'running'}],
    board:[{seq:4, agent_name:'Scout', text:'found it'}], board_head:4});
  assert.equal(windows.length, 1);
  assert.ok(host.findAll('os-agents-row').some(r => r.textContent.includes('Scout')));
  assert.ok(host.findAll('os-agents-msg').some(l => l.textContent.startsWith('#4 Scout: found it')));

  // --- per-agent chat window ---
  host.findAll('os-agents-row')[0].onclick();
  await flush();
  const chatWin = windows[1];
  assert.equal(chatWin.opts.kind, 'agent_chat');
  assert.equal(chatWin.opts.singletonKey, 'os:agent-chat:a1');
  assert.deepEqual(calls.filter(c => c[1] && c[1].op === 'transcript').pop()[1], {op:'transcript', agent_id:'a1'});
  const chatHost = chatWin.host;
  const msgs = chatHost.findAll('os-achat-msg');
  assert.equal(msgs.length, 2);
  assert.ok(msgs[0].className.includes('me') && msgs[0].textContent.includes('hi'));
  assert.ok(msgs[1].textContent.includes('hello there'));
  const chatForm = chatHost.findAll('os-agents-post')[0];
  chatForm.children[0].value = 'go';
  await chatForm.onsubmit({preventDefault() {}});
  assert.deepEqual(calls.filter(c => c[1] && c[1].op === 'chat').pop()[1], {op:'chat', agent_id:'a1', message:'go'});
  assert.ok(chatHost.findAll('os-achat-msg').pop().textContent.includes('on it'));
  // pause / resume / stop
  const barButtons = chatHost.findAll('os-agents-bar')[0].children.filter(c => c.tagName === 'BUTTON');
  const [pauseBtn, stopBtn] = barButtons;
  await pauseBtn.onclick();
  await flush();
  assert.deepEqual(calls.filter(c => c[1] && c[1].op === 'control').pop()[1], {op:'control', agent_id:'a1', action:'pause'});
  assert.equal(pauseBtn.textContent, 'Resume');
  assert.equal(chatForm.children[0].disabled, true);
  await pauseBtn.onclick();
  await flush();
  assert.equal(calls.filter(c => c[1] && c[1].op === 'control').pop()[1].action, 'resume');
  assert.equal(pauseBtn.textContent, 'Pause');
  await stopBtn.onclick();
  await flush();
  assert.equal(calls.filter(c => c[1] && c[1].op === 'control').pop()[1].action, 'stop');
  assert.equal(stopBtn.disabled, true);
  assert.equal(agentUI.chats.has('a1'), true);
  chatWin.handle.close();
  assert.equal(agentUI.chats.has('a1'), false);

  // --- closing stops polling ---
  hierWin.handle.close();
  assert.equal(intervals[0].cleared, true);
  assert.equal(agentUI.hier, null);

  // --- a detached (mobile modal replaced) window stops itself on the next tick ---
  openAgentHierarchyWindow({});
  await flush();
  const again = windows[windows.length - 1];
  again.host.remove();
  const before = calls.length;
  await intervals[intervals.length - 1].fn();
  assert.equal(intervals[intervals.length - 1].cleared, true);
  assert.equal(calls.length, before, 'a detached window must not keep polling');
  console.log('ok');
})().catch(err => {console.error(err); process.exit(1);});
""",
    ])
    _run_node(harness)
