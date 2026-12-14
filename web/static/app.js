// Browser client. Text from the model and the data goes through textContent only: nothing it says runs as HTML.
(function () {
  const $ = (id) => document.getElementById(id);
  const EXAMPLES = [
    ["Like for like", "How does confirmed malaria in 2024 compare with 2023, up to the same week?"],
    ["Map a year", "Which regions had the highest meningitis incidence in 2022? Show a map."],
    ["Seuils OMS", "Quels districts ont dépassé le seuil épidémique de méningite en 2024 ?"],
    ["Is the rise real?", "Has diphtheria really increased since 2017? Give the model estimates with their confidence intervals."],
  ];
  // chats: the account's chat list from the server; current: the open chat {id, title, turns}.
  let chats = [], current = null, running = false, limits = {};
  function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }

  // Small safe renderer: headings, lists, tables, bold and inline code, built as DOM nodes.
  function inline(parent, text) {
    text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).forEach((p) => {
      if (p.startsWith("**") && p.endsWith("**") && p.length > 4) parent.append(el("strong", "", p.slice(2, -2)));
      else if (p.startsWith("`") && p.endsWith("`") && p.length > 2) parent.append(el("code", "", p.slice(1, -1)));
      else if (p) parent.append(document.createTextNode(p));
    });
  }
  function markdown(container, text) {
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length;) {
      const l = lines[i];
      if (!l.trim()) { i++; continue; }
      if (/^\|.*\|\s*$/.test(l) && /^\|[\s:|-]+\|\s*$/.test(lines[i + 1] || "")) {
        const cells = (s) => s.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
        const t = el("table", "md"), head = t.createTHead().insertRow();
        cells(l).forEach((c) => { const th = el("th"); inline(th, c); head.append(th); });
        const body = t.createTBody();
        for (i += 2; i < lines.length && /^\|.*\|\s*$/.test(lines[i]); i++) { const r = body.insertRow(); cells(lines[i]).forEach((c) => inline(r.insertCell(), c)); }
        container.append(t); continue;
      }
      const h = l.match(/^(#{1,4})\s+(.*)/);
      if (h) { const e = el("h4"); inline(e, h[2]); container.append(e); i++; continue; }
      if (/^\s*([-*]|\d+\.)\s+/.test(l)) {
        const list = el(/^\s*\d/.test(l) ? "ol" : "ul");
        for (; i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i]); i++) { const li = el("li"); inline(li, lines[i].replace(/^\s*([-*]|\d+\.)\s+/, "")); list.append(li); }
        container.append(list); continue;
      }
      const p = el("p");
      inline(p, l);
      container.append(p); i++;
    }
  }

  const PLAIN = new Set(["year", "week", "through_week", "first_year", "last_year", "peak_year", "rank", "h", "origin", "target"]);
  function fmt(v, col) {
    if (v === null || v === undefined) return "–";
    if (typeof v === "number" && PLAIN.has(col)) return String(v);
    if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString("en-US") : v.toLocaleString("en-US", { maximumFractionDigits: 2 });
    if (typeof v === "boolean") return v ? "yes" : "no";
    return String(v);
  }
  function csvCell(v) {
    let s = v === null || v === undefined ? "" : String(v);
    if (/^[=+\-@\t\r]/.test(s) && typeof v !== "number") s = "'" + s; // a text cell cannot run as a spreadsheet formula
    return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }
  function download(name, text, type) {
    const a = el("a");
    a.href = URL.createObjectURL(new Blob(["﻿" + text], { type }));
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function table(pub) {
    const box = el("div", "result-table");
    const bar = el("div", "table-bar");
    const filter = el("input");
    filter.type = "search"; filter.placeholder = "Filter rows"; filter.setAttribute("aria-label", "Filter rows");
    const count = el("span", "muted");
    const csv = el("button", "small", "Download CSV");
    csv.type = "button";
    bar.append(filter, count, csv);
    const wrap = el("div", "table-wrap"), t = el("table", "data");
    const head = t.createTHead().insertRow(), body = t.createTBody();
    let shown = pub.rows.slice(), sortBy = null, up = true;
    pub.columns.forEach((c) => {
      const th = el("th");
      if (pub.rows.some((r) => typeof r[c] === "number")) th.className = "num";
      const b = el("button", "sort", c.replace(/_/g, " "));
      b.type = "button";
      b.onclick = () => { up = sortBy === c ? !up : true; sortBy = c; paint(); };
      th.append(b); head.append(th);
    });
    function paint() {
      const q = filter.value.trim().toLowerCase();
      shown = pub.rows.filter((r) => !q || pub.columns.some((c) => String(r[c] ?? "").toLowerCase().includes(q)));
      if (sortBy) shown.sort((a, b) => { const x = a[sortBy], y = b[sortBy]; if (x === y) return 0; if (x === null) return 1; if (y === null) return -1; return (x > y ? 1 : -1) * (up ? 1 : -1); });
      body.textContent = "";
      shown.forEach((r) => {
        const tr = body.insertRow();
        pub.columns.forEach((c) => { const td = tr.insertCell(); td.textContent = fmt(r[c], c); td.title = fmt(r[c], c); if (typeof r[c] === "number") td.className = "num"; });
      });
      count.textContent = `${shown.length} of ${pub.rows.length} rows`;
    }
    filter.oninput = paint;
    csv.onclick = () => download(`MDO_Niger_${pub.result_id}.csv`, [pub.columns.join(",")].concat(shown.map((r) => pub.columns.map((c) => csvCell(r[c])).join(","))).join("\n"), "text/csv");
    paint();
    wrap.append(t); box.append(bar, wrap);
    return box;
  }

  function sources(entry) {
    const d = el("details", "sources");
    d.append(el("summary", "", `Sources and tool calls (${(entry.tool_calls || []).length})`));
    const ol = el("ol");
    (entry.tool_calls || []).forEach((c) => {
      const li = el("li");
      if (c.result_id) li.append(el("span", "rid", c.result_id + " "));
      li.append(el("code", "", c.tool), document.createTextNode(" " + Object.entries(c.args || {}).map(([k, v]) => `${k}=${v}`).join(", ")));
      if (c.period) li.append(el("span", "muted", ` (${c.period})`));
      ol.append(li);
    });
    d.append(ol);
    return d;
  }

  // The version of the tables and of the assistant behind the answer (mdo_agent/provenance.py): names, dates and hashes only.
  function versionText(pv) {
    if (!pv || !pv.data) return "";
    const d = pv.data, a = pv.assistant || {};
    const mode = d.mode === "demo" ? "demo tables (synthetic)" : d.mode === "real" ? "real tables" : "tables";
    const docs = pv.documents || {};
    return `Data: ${mode}, ${d.coverage}, built ${String(d.built_at).slice(0, 10)} from project outputs ${d.source_fingerprint}` +
      (d.mask_rule_version ? `, small-count rule v${d.mask_rule_version}` : "") + ` · Assistant ${a.version || "unknown"}, commit ${a.commit || "unknown"}` +
      (docs.index === "built" ? ` · Documents: index built ${String(docs.built_at).slice(0, 10)}, manifest ${docs.manifest_fingerprint}, ${docs.documents} documents` : "");
  }
  function provenanceLine(entry) {
    const text = versionText(entry.provenance);
    if (!text) return null;
    const p = el("p", "provenance", text);
    p.title = "Where this answer comes from. The fingerprint identifies the project outputs the tables were built from; it holds no value of the data.";
    return p;
  }
  function publishedSource(pub, entry) {
    const s = pub.source || {};
    const args = Object.entries(s.args || {}).map(([k, v]) => `${k}=${v}`).join(", ");
    const parts = [`Source: ${pub.result_id} ${s.tool || ""}${args ? " (" + args + ")" : ""}`];
    if (s.period) parts.push(s.period);
    const version = versionText(entry.provenance);
    if (version) parts.push(version);
    return el("p", "provenance", parts.join(" · "));
  }

  // The cautions of every table behind the answer, from the server: shown whatever the model wrote or published.
  function cautions(entry) {
    const list = entry.caveats || (entry.published && entry.published.caveats) || [];
    if (!list.length) return null;
    const ul = el("ul", "caveats");
    ul.setAttribute("aria-label", "Cautions");
    list.forEach((c) => ul.append(el("li", "", c)));
    return ul;
  }

  // The server's check of the answer's figures against the tool results of the question (mdo_agent/grounding.py).
  function grounding(entry) {
    const g = entry.grounding, out = [];
    if (!g || !(g.checked || g.skipped)) return out;
    if ((g.unverified || []).length) {
      const p = el("p", "grounding warn", `Not found in the tool results of this question, check before use: ${g.unverified.join(", ")}.`);
      p.title = "The assistant must take every figure from its tools. These were not found there, at the precision written.";
      out.push(p);
    }
    const fromDocs = g.from_documents || [];
    if (fromDocs.length) {
      const p = el("p", "grounding documents", `From the reference documents, attributed to them, not checked against the tables: ${fromDocs.join(", ")}.`);
      p.title = "These figures were found only in the passages of reference documents the assistant read, not in the data tools' results. They are the documents' own figures.";
      out.push(p);
    }
    if ((g.from_question || []).length) {
      const p = el("p", "grounding question", `From the question, not checked: ${g.from_question.join(", ")}.`);
      p.title = "These figures appear in the question only. The question is not a source: check them before use.";
      out.push(p);
    }
    if ((g.unit_mismatch || []).length) {
      const p = el("p", "grounding warn unit", `Found only as a value of another unit (a percentage that is a count in the tables, or a count that is a percentage), check before use: ${g.unit_mismatch.join(", ")}.`);
      p.title = "The figure is in the tool results, but only in a column of another unit.";
      out.push(p);
    }
    (g.direction_mismatch || []).forEach((d) => {
      const p = el("p", "grounding warn direction", `The direction does not match the figures (${d.from} to ${d.to} is not a ${d.says}), check before use: "${d.sentence}"`);
      p.title = "A sentence says a figure rose or fell, but its two figures go the other way, or are equal.";
      out.push(p);
    });
    if (g.corrected) {
      const p = el("p", "grounding corrected", "The answer was rewritten once after the check found a contradiction with the tool results.");
      p.title = "The server sent the sentences whose direction or unit contradicted the tool results back to the model, once, to correct or remove them.";
      out.push(p);
    }
    if (!out.some((p) => !p.classList.contains("corrected") && !p.classList.contains("documents"))) {
      const extra = [];
      if (g.unit_not_checked) extra.push(`unit not checked for ${g.unit_not_checked}`);
      if (g.directions_checked) extra.push(`${g.directions_checked} change${g.directions_checked > 1 ? "s" : ""} checked for direction`);
      const p = el("p", "grounding ok", `All ${g.checked - fromDocs.length} figures checked were found in the tool results; ${g.skipped || 0} not checked (years, small whole numbers, units)${extra.length ? "; " + extra.join("; ") : ""}.`);
      p.title = "Years, whole numbers from 0 to 12 not followed by % or a count, and the unit of a rate are not checked. A unit is checked where the tables say whether a value is a count or a percentage.";
      out.push(p);
    }
    return out;
  }

  // The reference documents behind the answer: those it cites, with a link to the source (http or https only), and the
  // other passages read. Titles and names go through textContent.
  function docItem(d) {
    const li = el("li");
    const url = /^https?:\/\//i.test(d.url || "") ? d.url : "";
    if (url) {
      const a = el("a", "", d.title);
      a.href = url; a.target = "_blank"; a.rel = "noopener noreferrer";
      li.append(a);
    } else li.append(el("span", "", d.title));
    li.append(document.createTextNode(` · ${d.organisation}, ${d.year}, p. ${d.page}`));
    return li;
  }
  function documentsBox(entry) {
    const all = entry.documents || [];
    if (!all.length) return null;
    const box = el("div", "documents-cited");
    const cited = all.filter((d) => d.cited), other = all.filter((d) => !d.cited);
    if (cited.length) {
      box.append(el("h4", "", "Documents cited"));
      const ul = el("ul");
      cited.forEach((d) => ul.append(docItem(d)));
      box.append(ul);
    }
    if (other.length) {
      const det = el("details", "documents-other");
      det.append(el("summary", "", `${cited.length ? "Other passages read" : "Passages of reference documents read"} (${other.length})`));
      const ul = el("ul");
      other.forEach((d) => ul.append(docItem(d)));
      det.append(ul);
      box.append(det);
    }
    return box;
  }

  // An opinion on the answer: kept with the account on the server, to find weak answers and new evaluation questions.
  function feedbackBox(entry, index) {
    const box = el("div", "feedback");
    if (entry.feedback) { box.append(el("span", "muted", "Thank you: your opinion was saved.")); return box; }
    if (!current || !current.id) return box;
    box.append(el("span", "", "Was this answer useful?"));
    const comment = el("textarea");
    comment.rows = 2; comment.maxLength = limits.feedback_comment_chars || 1000; comment.hidden = true;
    comment.placeholder = "Optional: what is wrong or missing?";
    comment.setAttribute("aria-label", "Your comment");
    const send = el("button", "small", "Send");
    send.type = "button"; send.hidden = true;
    let rating = null;
    const choose = (r, b) => {
      rating = r;
      box.querySelectorAll(".rate").forEach((x) => x.classList.toggle("on", x === b));
      comment.hidden = false; send.hidden = false; comment.focus();
    };
    [["up", "👍 Yes"], ["down", "👎 No"]].forEach(([r, label]) => {
      const b = el("button", "rate", label);
      b.type = "button"; b.setAttribute("aria-label", r === "up" ? "Useful" : "Not useful");
      b.onclick = () => choose(r, b);
      box.append(b);
    });
    send.onclick = async () => {
      send.disabled = true;
      const body = { chat_id: current.id, turn: index, rating, comment: comment.value.trim() };
      const res = await fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => null);
      if (res && res.ok) { entry.feedback = rating; box.replaceWith(feedbackBox(entry, index)); }
      else { send.disabled = false; box.append(el("span", "error", " Not saved, try again.")); }
    };
    box.append(comment, send);
    return box;
  }

  function renderTurn(entry, index) {
    const turn = el("article", "turn");
    turn.append(el("div", "q", entry.question));
    if (entry.example) turn.append(el("p", "example-tag", "Example · written by the server from the tables, no model"));
    const a = el("div", "a");
    if (entry.error) a.append(el("p", "error", entry.error));
    else {
      const text = el("div", "answer-text");
      if (entry.text) markdown(text, entry.text);
      else text.append(el("p", "muted no-text", "No text answer from the model."));
      a.append(text);
      const warn = cautions(entry);
      if (warn) a.append(warn);
      const pub = entry.published;
      if (pub) {
        const r = el("div", "result");
        r.append(el("h3", "", pub.title));
        if (pub.chart) {
          const c = el("div", "chart");
          r.append(c);
          requestAnimationFrame(() => window.mdoChart.draw(c, pub).catch(() => c.replaceWith(el("p", "error", "The chart could not be drawn; the table below has the figures."))));
        }
        if (pub.note) r.append(el("p", "note", pub.note));
        r.append(table(pub));
        r.append(publishedSource(pub, entry));
        a.append(r);
      }
      grounding(entry).forEach((p) => a.append(p));
      const docs = documentsBox(entry);
      if (docs) a.append(docs);
      const version = provenanceLine(entry);
      if (version) a.append(version);
      a.append(sources(entry));
      a.append(feedbackBox(entry, index));
    }
    turn.append(a);
    return turn;
  }

  function paintSidebar() {
    const ul = $("history");
    ul.textContent = "";
    chats.forEach((c) => {
      const li = el("li"), b = el("button", current && c.id === current.id ? "active" : "", c.title);
      b.type = "button";
      b.onclick = () => openChat(c.id);
      const del = el("button", "delete", "×");
      del.type = "button"; del.title = "Delete this chat"; del.setAttribute("aria-label", `Delete the chat ${c.title}`);
      del.onclick = () => deleteChat(c);
      li.append(b, del); ul.append(li);
    });
    const n = current ? current.turns.reduce((s, t) => s + (t.tool_calls || []).length, 0) : 0;
    $("tool-count").textContent = n;
    $("tool-note").textContent = n ? "In this chat" : "None in this chat";
  }
  function paintAll() {
    $("info").hidden = true;
    $("thread").hidden = false;
    const thread = $("thread");
    thread.textContent = "";
    $("welcome").hidden = !!(current && current.turns.length);
    if (current) current.turns.forEach((t, i) => thread.append(renderTurn(t, i)));
    paintSidebar();
    thread.lastElementChild && thread.lastElementChild.scrollIntoView({ block: "start" });
  }

  // The chats are kept with the account on the server; the browser keeps nothing.
  async function api(path, options) {
    const res = await fetch(path, options);
    if (res.status === 401) { boot(); throw new Error("Your session has ended: sign in again."); }
    const j = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(j.detail || `The server answered ${res.status}.`);
    return j;
  }
  async function loadChats() { chats = await api("/api/chats").catch(() => []); paintSidebar(); }
  async function openChat(id) {
    if (running) return;
    try { current = await api(`/api/chats/${encodeURIComponent(id)}`); } catch (e) { current = null; }
    paintAll();
  }
  async function deleteChat(c) {
    if (running || !window.confirm(`Delete the chat "${c.title}"?`)) return;
    await api(`/api/chats/${encodeURIComponent(c.id)}`, { method: "DELETE" }).catch(() => null);
    if (current && current.id === c.id) current = null;
    await loadChats();
    paintAll();
  }

  async function ask(question) {
    if (running) return;
    if (!current) current = { id: null, title: question.slice(0, 60), turns: [] };
    running = true;
    $("send").disabled = true;
    $("welcome").hidden = true; $("info").hidden = true; $("thread").hidden = false;
    const live = el("article", "turn");
    live.append(el("div", "q", question));
    const steps = el("ol", "steps");
    const wait = el("p", "working", "Working…");
    live.append(wait, steps);
    $("thread").append(live);
    live.scrollIntoView({ block: "start" });
    const entry = { question, tool_calls: [] };
    let answered = false;
    try {
      const res = await fetch("/api/chat/stream", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, chat_id: current.id }) });
      if (res.status === 401) { boot(); throw new Error("Your session has ended: sign in again."); }
      if (!res.ok) { const j = await res.json().catch(() => ({})); throw new Error(j.detail || `The server answered ${res.status}.`); }
      const reader = res.body.getReader(), dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let cut;
        while ((cut = buf.indexOf("\n\n")) >= 0) {
          const line = buf.slice(0, cut); buf = buf.slice(cut + 2);
          if (!line.startsWith("data: ")) continue;
          const ev = JSON.parse(line.slice(6));
          if (ev.type === "tool") { steps.append(el("li", "", `${ev.tool} ${Object.values(ev.args || {}).join(" · ")}`)); $("tool-count").textContent = Number($("tool-count").textContent) + 1; }
          if (ev.type === "answer") { const { type, chat_id, ...turn } = ev; Object.assign(entry, turn); current.id = chat_id; answered = true; }
          if (ev.type === "error") { entry.error = ev.message; current.id = ev.chat_id; }
        }
      }
      // An answer that arrived with no text still has its table and its cautions: only a missing answer is an error.
      if (!answered && !entry.error) entry.error = "The connection closed before an answer arrived.";
    } catch (e) {
      entry.error = e.message;
    }
    current.turns.push(entry);
    refreshUsage();
    running = false;
    $("send").disabled = false;
    live.remove();
    $("thread").append(renderTurn(entry, current.turns.length - 1));
    await loadChats();
    $("thread").lastElementChild.scrollIntoView({ block: "start" });
  }

  function showUsage(u) {
    if (!u) return;
    const left = Math.max(0, u.per_day - u.today);
    $("usage").textContent = `Questions today: ${u.today} of ${u.per_day}` + (left ? "" : " · limit reached, the example still works");
  }
  function refreshUsage() { fetch("/api/status").then((r) => r.json()).then((s) => showUsage(s.usage)).catch(() => {}); }

  // The fixed example: one answer written by the server from the tables, at no cost, kept as a new chat.
  async function showExample() {
    if (running) return;
    running = true;
    try {
      const j = await api("/api/example", { method: "POST" });
      current = { id: j.chat_id, title: "Example", turns: [j.turn] };
      await loadChats();
    } catch (e) {
      current = { id: null, title: "Example", turns: [{ question: "Example", error: e.message, tool_calls: [] }] };
    }
    running = false;
    paintAll();
  }

  // A small table of the information pages, built as DOM nodes.
  function infoTable(rows, names) {
    const cols = Object.keys(names).filter((c) => rows.some((r) => c in r));
    const t = el("table", "md"), head = t.createTHead().insertRow(), tb = t.createTBody();
    cols.forEach((c) => head.append(el("th", "", names[c])));
    rows.forEach((r) => { const tr = tb.insertRow(); cols.forEach((c) => { const td = tr.insertCell(); td.textContent = fmt(r[c], c); if (typeof r[c] === "number") td.className = "num"; }); });
    const wrap = el("div", "table-wrap");
    wrap.append(t);
    return wrap;
  }

  // "How it works" and "Years and data", filled from /api/about.
  async function showInfo(kind) {
    if (running) return;
    const body = $("info-body");
    body.textContent = "";
    $("welcome").hidden = true; $("thread").hidden = true; $("info").hidden = false;
    let about = {};
    try {
      const res = await fetch("/api/about");
      if (res.status === 401) { boot(); return; }
      about = await res.json();
    } catch (e) { /* the page still shows its fixed text */ }
    const data = about.data || {}, lim = about.limits || {}, mask = about.masking || {};
    if (kind === "how") {
      body.append($("how-it-works").content.cloneNode(true));
      const fill = { ...lim, ...data, rule_version: mask.rule_version, below: mask.below, small: mask.below ? mask.below - 1 : undefined };
      body.querySelectorAll("[data-fill]").forEach((n) => {
        const v = fill[n.dataset.fill];
        if (v !== undefined && v !== null) n.textContent = String(v);
      });
      return;
    }
    body.append(el("h2", "", "Years and data"));
    body.append(el("p", "", data.built_at
      ? `${data.first_year} to ${data.last_year} (${data.last_year} to week ${data.last_week_of_last_year}): ${data.diseases} disease series, ${data.regions} regions, ${data.districts} health districts. `
        + `Tables built ${String(data.built_at).slice(0, 10)} from the project's outputs.`
      : "The agent's tables are not built: run python build_agent_data.py."));
    if (data.synthetic) body.append(el("p", "error", "SYNTHETIC DEMO DATA: every value is invented."));
    const agent = about.agent || {};
    body.append(el("p", "muted", `Assistant version ${agent.version || "unknown"}, commit ${agent.commit || "unknown"}. `
      + `Fingerprint of the project's outputs: ${data.source_fingerprint ? String(data.source_fingerprint).slice(0, 12) : "not recorded (rebuild the tables)"}. `
      + "Each answer and each published table shows these, with the period it covers."));
    if ((about.years || []).length) {
      body.append(el("h3", "", "The years"));
      body.append(infoTable(about.years.map((r) => ({ ...r, complete: r.complete ? "yes" : "no, partial" })),
        { year: "Year", last_week: "Last week reported", districts: "Districts", population: "Population", complete: "Complete" }));
      body.append(el("p", "muted", "Compare a partial year with others over the same weeks: the tools cut them for you (compare_years, through_week). Districts are comparable only from 2017."));
    }
    if ((about.diseases || []).length) {
      body.append(el("h3", "", "The diseases"));
      body.append(infoTable(about.diseases, { disease: "Series", english: "In English", first_year: "First year", last_year: "Last year", years_reported: "Years reported" }));
    }
    if ((about.tables || []).length) {
      body.append(el("h3", "", "The tables the assistant reads"));
      const ul = el("ul");
      about.tables.forEach((t) => { const li = el("li"); li.append(el("code", "", t.name), document.createTextNode(" " + t.holds)); ul.append(li); });
      body.append(ul);
    }
    body.append(el("h3", "", "Reference documents"));
    const di = about.documents;
    body.append(el("p", "", di
      ? `${di.documents} public reference documents can be searched (guidelines, WHO reports, Niger's health yearbooks, articles), ${di.passages} passages; index built ${String(di.built_at).slice(0, 10)} from the manifest ${di.manifest_fingerprint}${di.skipped ? `, ${di.skipped} files skipped` : ""}. `
        + "A figure taken from a document is attributed to it and shown apart from the tables' figures; masked values are never completed from documents."
      : "The reference documents' index is not built here: the assistant answers from the tables alone. See the README, Reference documents."));
    body.append(el("h3", "", "What is masked"));
    body.append(el("p", "", `Deaths from 1 to ${mask.below ? mask.below - 1 : 4} in a district and a week are masked under a provisional small-count rule (version ${mask.rule_version || "?"}), and every death total that includes them is a range. "How it works" says why.`));
    body.append(el("h3", "", "The assistant's tools"));
    const ul = el("ul");
    (about.tools || []).forEach((t) => { const li = el("li"); li.append(el("code", "", t.name), document.createTextNode(" " + t.does)); ul.append(li); });
    body.append(ul);
    body.append(el("h3", "", "Limits"));
    body.append(el("p", "", `Each question: at most ${lim.max_tool_rounds || 12} tool rounds, ${lim.seconds_per_question || 180} seconds and ${lim.max_rows_shown || 500} rows shown. `
      + `Each account: ${lim.questions_per_day_per_user || 50} questions a day; all accounts: ${lim.questions_per_day || 300}.`));
  }

  function open(kind) {
    if (kind === "example") showExample(); else showInfo(kind);
  }

  function show(id) { ["lock", "change", "app"].forEach((x) => { $(x).hidden = x !== id; }); }

  // The password form: required while the password is temporary, optional from the side bar.
  function askNewPassword(required) {
    show("change");
    $("change-why").textContent = required ? "Your password is temporary: choose your own to continue." : "Change your password. Your other sessions will end.";
    $("change-cancel").hidden = required;
    $("pw-rule").textContent = `At least ${limits.password_min_chars || 10} characters, varied, without your email address.`;
    ["pw-current", "pw-new", "pw-again"].forEach((x) => { $(x).value = ""; });
    $("change-error").textContent = "";
    $("pw-current").focus();
  }

  function start(status) {
    show("app");
    limits = status.limits || limits;
    // Name and email on two lines: a long address is cut at the end of its own line, not the name.
    $("who").replaceChildren(el("span", "who-name", status.user.name), el("span", "who-email", status.user.email));
    const logo = $("logo");
    logo.onload = () => { logo.hidden = false; };
    logo.onerror = () => { logo.hidden = true; };
    logo.src = "/logo";
    const banner = $("banner");
    const notes = [];
    if (status.data && status.data.synthetic) notes.push("SYNTHETIC DEMO DATA: every value is invented.");
    if (!status.data) notes.push("The agent's tables are not built: run python build_agent_data.py.");
    if (!status.has_api_key) notes.push("No API key is set for the model: the assistant cannot answer yet, but the example works.");
    banner.textContent = notes.join(" "); banner.hidden = !notes.length;
    if (status.data) $("kicker").textContent = `Niger · ${status.data.first_year} to ${status.data.last_year} (week ${status.data.last_week_of_last_year}) · ${status.data.diseases} diseases · ${status.data.districts} districts`;
    const box = $("examples");
    box.textContent = "";
    EXAMPLES.forEach(([title, q], i) => {
      const b = el("button", "example");
      b.type = "button";
      // The card shows the question it sends: a click asks it at once.
      const words = el("span", "example-words");
      words.append(el("span", "example-title", title), el("span", "example-q", q));
      b.append(el("span", "num", String(i + 1).padStart(2, "0")), words);
      b.onclick = () => { $("question").value = q; ask(q); $("question").value = ""; };
      box.append(b);
    });
    showUsage(status.usage);
    current = null;
    paintAll();
    loadChats();
  }

  document.querySelectorAll("[data-open]").forEach((b) => { b.onclick = () => open(b.dataset.open); });
  $("info-back").onclick = () => paintAll();
  $("ask").addEventListener("submit", (e) => { e.preventDefault(); const q = $("question").value.trim(); if (q) { $("question").value = ""; ask(q); } });
  $("question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask").requestSubmit(); } });
  $("new-chat").onclick = () => { if (!running) { current = null; paintAll(); $("question").focus(); } };
  $("lock").addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await fetch("/api/login", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: $("email").value, password: $("password").value }) });
    $("password").value = "";
    if (res.ok) { $("lock-error").textContent = ""; boot(); }
    else { const j = await res.json().catch(() => ({})); $("lock-error").textContent = j.detail || "Could not sign in."; }
  });
  $("change").addEventListener("submit", async (e) => {
    e.preventDefault();
    if ($("pw-new").value !== $("pw-again").value) { $("change-error").textContent = "The two new passwords differ."; return; }
    const res = await fetch("/api/password", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current: $("pw-current").value, new: $("pw-new").value }) });
    const j = await res.json().catch(() => ({}));
    if (res.ok) { ["pw-current", "pw-new", "pw-again"].forEach((x) => { $(x).value = ""; }); boot(); }
    else $("change-error").textContent = j.detail || "Could not change the password.";
  });
  $("change-open").onclick = () => askNewPassword(false);
  $("change-cancel").onclick = () => show("app");
  $("sign-out").onclick = async () => {
    await fetch("/api/logout", { method: "POST" }).catch(() => null);
    chats = []; current = null;
    $("thread").textContent = "";
    boot();
  };

  async function boot() {
    const status = await fetch("/api/status").then((r) => r.json()).catch(() => ({ locked: true }));
    if (status.locked) { show("lock"); $("email").focus(); }
    else if (status.user.must_change) { limits = status.limits || limits; askNewPassword(true); }
    else start(status);
  }
  // Chats saved in the browser by earlier versions: they now live with the account on the server.
  try { Object.keys(localStorage).filter((k) => k.startsWith("mdo-agent-chats")).forEach((k) => localStorage.removeItem(k)); } catch (e) { /* nothing to remove */ }
  boot();
})();
