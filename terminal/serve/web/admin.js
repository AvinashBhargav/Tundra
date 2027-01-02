import {series, outcomes} from "./admin-charts.js";

const $ = id => document.getElementById(id);
const nav = document.querySelector("nav");
const tabs = [...nav.querySelectorAll("button")];
const when = seconds => seconds ? new Date(seconds * 1000).toLocaleString() : "-";
const count = value => value == null ? "Unknown" : value.toLocaleString();
const modal = $("modal");
let session, page, keys = [], cursor, auditCursor, version = 0, editing, authenticating;
const admin = () => session.key.scopes.includes("admin");

function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function button(text, action, cls) {
  const b = node("button",text,cls);
  b.onclick = () => guard(action);
  return b;
}
function table(root, headers, rows) {
  if (!rows.length) {
    root.replaceChildren(node("p","No matching records."));
    return;
  }
  const wrap = node("div",null,"scroll");
  const table = node("table");
  const thead = table.createTHead().insertRow();
  headers.forEach(h => thead.append(node("th",h)));
  const tbody = table.createTBody();
  for (const row of rows) {
    const tr = tbody.insertRow();
    for (const item of row) {
      const td = tr.insertCell();
      if (item instanceof Node) td.append(item);
      else td.textContent = item;
    }
  }
  wrap.append(table);
  root.replaceChildren(wrap);
}
function message(id, text="") {
  $(id).textContent = text;
  $(id).hidden = !text;
}
async function guard(action) {
  message("error");
  message("problem");
  try { await action(); }
  catch (e) { message(modal.open ? "problem" : "error", e.message); }
}
function signedOut() {
  ++version;
  session = null;
  keys = [];
  if (modal.open) modal.close();
  $("workspace").hidden = nav.hidden = $("identity").hidden = true;
  $("login").hidden = false;
  $("token").value = "";
  for (const id of ["requests","keylist","audit","kpis","composition","outcomes","topkeys","topmodels","series","health"]) {
    $(id).replaceChildren();
  }
  $("query").reset();
}
async function api(path, method="GET", data, download=false) {
  const headers = {"Content-Type":"application/json"};
  if (session && method !== "GET") headers["X-Tundra-CSRF"] = session.csrf_token;
  const response = await fetch("/v1/admin/"+path, {method, headers, cache:"no-store", redirect:"error",
    body:data == null ? undefined : JSON.stringify(data)});
  if (!response.ok) {
    if (response.status === 401) signedOut();
    const info = await response.json().catch(()=>null);
    throw new Error(info?.error?.message || "HTTP "+response.status);
  }
  return download ? response : response.json();
}
async function signedIn(result) {
  session = result;
  $("login").hidden = true;
  $("token").value = "";
  $("workspace").hidden = nav.hidden = $("identity").hidden = false;
  $("user").textContent = result.key.name;
  for (const tab of tabs) {
    tab.hidden = (!admin() && ["keys","events"].includes(tab.dataset.view)) ||
      (!session.metering && tab.dataset.view === "usage");
  }
  $("keyid").hidden = !admin();
  await view("overview");
}
$("login").onsubmit = e => {
  e.preventDefault();
  if (authenticating) return;
  guard(async()=>{
    authenticating = true;
    try { await signedIn(await api("session","POST",{key:$("token").value.trim()})); }
    finally { authenticating = false; $("token").value = ""; }
  });
};
$("logout").onclick = () => guard(async()=>{
  await api("session","DELETE",{});
  signedOut();
});
function range() {
  const hours = Number($("range").value);
  return {hours,start:(Math.floor(Date.now()/3600000)-hours+1)*3600};
}
function params() {
  const q = new URLSearchParams({from:range().start});
  for (const [k,id] of [["key_id","keyid"],["model","model"]]) if ($(id).value.trim()) q.set(k,$(id).value.trim());
  return q;
}
async function health(v) {
  const h = $("health");
  h.replaceChildren();
  if (!admin()) {
    h.append(node("strong","Read access"),node("span","Only your key's usage is shown."));
    return;
  }
  const status = await api("health");
  if (v !== version) return;
  const m = status.metering;
  h.classList.toggle("warn",Boolean(status.stale || m.incomplete || m.last_error || !m.enabled));
  h.append(node("strong",status.stale ? "Key data stale" : !m.enabled ? "Metering off" :
    m.last_error ? "Storage error" : m.incomplete ? "Incomplete totals" : "Operational"),
    node("span",status.auth_keys_active+(status.auth_keys_active === 1 ? " active key" : " active keys")));
  if (m.enabled) h.append(node("span",m.queue_depth+" queued"),node("span",m.folded+" aggregated"),
                         node("span",m.totals_dropped_db_error+" dropped"));
}
async function overview(v) {
  const {hours,start} = range();
  const [stats,data] = await Promise.all([api("summary?from="+start),api("usage?from="+start)]);
  if (v !== version) return;
  if (stats.incomplete) message("error","The selected period has incomplete totals.");
  const kpis = [["Requests",stats.requests],["Input tokens",stats.prompt_tokens],["Output tokens",stats.completion_tokens],
                ["Native tokens / s",stats.native_tok_s?.toFixed(1) ?? "-"]];
  $("kpis").replaceChildren(...kpis.map(([label,value])=>{
    const card = node("article",null,"panel");
    card.append(node("span",label),node("strong",count(value)));
    return card;
  }));
  series($("composition"),data.series,start,hours);
  outcomes($("outcomes"),stats);
  for (const [dim,id,title] of [["key_id","topkeys","Key ID"],["model","topmodels","Model"]]) {
    table($(id),[title,"Requests","Output tokens"],stats["top_"+dim].map(r=>
      [r[dim] || "Unauthenticated",count(r.requests),count(r.completion_tokens)]));
  }
}
function showKeys() {
  const q = $("search").value.toLowerCase(), filter = $("filter").value;
  const rows = [];
  for (const key of keys) {
    const state = key.active ? "Active" : key.revoked_at ? "Revoked" : "Expired";
    if ((filter && filter !== state) || !(key.name+" "+key.key_id).toLowerCase().includes(q)) continue;
    const actions = node("div");
    if (key.source !== "env" && !key.revoked_at) {
      actions.append(button("Edit",()=>edit(key)),button("Rotate",()=>change(key,true)),button("Revoke",()=>change(key,false),"danger"));
    }
    rows.push([key.name,node("code",key.key_id),node("span",state,state),key.scopes.join(", "),when(key.last_used),actions]);
  }
  table($("keylist"),["Name","Key ID","Status","Scopes","Last used",""],rows);
}
$("search").oninput = $("filter").onchange = showKeys;
function open(id,title) {
  $("modalTitle").textContent = title;
  for (const name of ["edit","reveal","detail"]) $(name).hidden = name !== id;
  message("problem");
  if (!modal.open) modal.showModal();
}
$("close").onclick = () => modal.close();
modal.onclose = () => {
  for (const id of ["secret","curl","python","detail"]) $(id).textContent = "";
  $("edit").reset();
  editing = null;
};
function edit(key) {
  editing = key;
  $("name").value = key?.name ?? "";
  $("reserved").value = key?.reserved_capacity ?? 0;
  $("limit").value = key?.max_concurrent ?? "";
  const d = new Date((key?.expires_at ?? 0)*1000);
  $("expiry").value = key?.expires_at ? new Date(d-d.getTimezoneOffset()*60000).toISOString().slice(0,16) : "";
  for (const check of document.querySelectorAll("[name=scope]")) {
    check.checked = (key?.scopes ?? ["inference"]).includes(check.value);
    check.disabled = !!key && check.value === "admin";
  }
  open("edit",key ? "Edit key" : "Create key");
  $("name").focus();
}
$("create").onclick = () => edit(null);
$("edit").onsubmit = e => {
  e.preventDefault();
  guard(async()=>{
    const scopes = [...document.querySelectorAll("[name=scope]:checked")].map(c=>c.value);
    if (!scopes.length) throw new Error("Select at least one scope.");
    const data = {scopes,name:$("name").value,max_concurrent:Number($("limit").value)||null,
      reserved_capacity:Number($("reserved").value),expires_at:$("expiry").value ? Math.floor(Date.parse($("expiry").value)/1000) : null};
    $("submit").disabled = true;
    try {
      const result = await api(editing ? "keys/"+editing.key_id : "keys", editing ? "PATCH" : "POST",data);
      if (result.key) reveal(result);
      else modal.close();
      await view("keys");
    } finally { $("submit").disabled = false; }
  });
};
function reveal(result) {
  open("reveal","Your new key");
  $("secret").textContent = result.key;
  $("copy").textContent = "Copy key";
  const inference = result.scopes.includes("inference");
  const target = inference ? "/v1/models" : result.scopes.includes("admin") ? "/v1/admin/keys" : "/v1/admin/summary";
  $("curl").textContent = "curl "+location.origin+target+" -H 'Authorization: Bearer "+result.key+"'";
  $("python").textContent = inference ?
    'from openai import OpenAI\nclient = OpenAI(base_url="'+location.origin+'/v1", api_key="'+result.key+'")\nprint(client.models.list())' :
    'import urllib.request as http\nrequest = http.Request("'+location.origin+target+'", headers={"Authorization": "Bearer '+result.key+'"})\nprint(http.urlopen(request).read())';
  $("samples").querySelectorAll("h3")[1].textContent = inference ? "Python · OpenAI SDK" : "Python";
}
$("copy").onclick = ()=>guard(async()=>{
  if (!navigator.clipboard) {
    const selection = window.getSelection();
    selection.selectAllChildren($("secret"));
    if (!document.execCommand("copy")) throw new Error("Select the key and copy it manually.");
  } else await navigator.clipboard.writeText($("secret").textContent);
  $("copy").textContent = "Copied";
});
async function change(key,rotate) {
  if (!confirm((rotate ? "Rotate " : "Revoke ")+key.name+"? The current key will stop working immediately.")) return;
  const result = await api("keys/"+key.key_id+(rotate ? "/rotate" : ""),rotate ? "POST" : "DELETE",{});
  if (rotate) reveal(result);
  if (key.key_id === session.key.key_id) {
    if (rotate) modal.addEventListener("close",signedOut,{once:true});
    else signedOut();
    return;
  }
  await view("keys");
}
async function usage(v,older) {
  const lookup = $("lookup").value.trim(), q = params();
  if (older) q.set("cursor",cursor);
  const [data,rows] = await Promise.all([api("usage?"+q),api("usage/requests"+(lookup ? "/"+lookup : "?"+q))]);
  if (v !== version) return;
  cursor = rows.next_cursor;
  $("more").hidden = !cursor;
  series($("series"),data.series,range().start,range().hours);
  if (data.incomplete || data.folded_requests) message("error","Some requests have only aggregate totals or are unavailable.");
  table($("requests"),["Time","Request ID","Key","Model","Input","Cached","Output","Reasoning","Outcome"],
    (lookup ? [rows] : rows.requests).map(r=>[when(r.created_at),button(r.request_id,()=>{
      open("detail","Request details");
      $("detail").textContent = JSON.stringify(r,null,2);
    },"link"),r.key_id || "-",r.model,count(r.prompt_tokens),count(r.cached_prompt_tokens),count(r.completion_tokens),
    count(r.reasoning_tokens),r.http_status+" "+r.finish_reason]));
}
$("more").onclick = $("earlier").onclick = () => guard(()=>view(page,true));
$("query").onsubmit = e => { e.preventDefault(); guard(()=>view("usage")); };
for (const b of document.querySelectorAll("[data-export]")) b.onclick = ()=>guard(async()=>{
  const q = params();
  const lookup = $("lookup").value.trim();
  if (lookup) q.set("request_id",lookup);
  q.set("format",b.dataset.export);
  const r = await api("usage/export?"+q,"POST",{},true);
  if (r.headers.get("X-Tundra-Incomplete") === "true") message("error","Export is incomplete.");
  const a = node("a");
  a.href = URL.createObjectURL(await r.blob());
  a.download = "usage."+b.dataset.export;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
});
async function view(name,older=false) {
  const v = ++version;
  page = name;
  for (const tab of tabs) {
    if (tab.dataset.view === name) {
      tab.setAttribute("aria-current","page");
      $("heading").textContent = tab.textContent;
    } else tab.removeAttribute("aria-current");
    $(tab.dataset.view).hidden = tab.dataset.view !== name;
  }
  $("range").hidden = !session.metering || !["overview","usage"].includes(name);
  await health(v);
  if (v !== version) return;
  if (name === "overview" && !session.metering) {
    $("overview").hidden = true;
    message("error","Usage collection is disabled on this server.");
    return;
  }
  if (name === "overview") return overview(v);
  if (name === "usage") return usage(v,older);
  if (name === "keys") {
    const result = await api("keys");
    if (v !== version) return;
    keys = result.keys;
    showKeys();
  } else {
    const result = await api("events"+(older ? "?cursor="+auditCursor : ""));
    if (v !== version) return;
    auditCursor = result.events.at(-1)?.id;
    $("earlier").hidden = result.events.length < 100;
    table($("audit"),["Time","Actor","Action","Key ID"],result.events.map(e=>[when(e.created_at),e.actor,e.action,e.key_id]));
  }
}
for (const tab of tabs) tab.onclick = ()=>guard(()=>view(tab.dataset.view));
$("range").onchange = $("refresh").onclick = ()=>guard(()=>view(page));
guard(async()=>{
  try { await signedIn(await api("session")); }
  catch (e) {
    if (session) throw e;
    signedOut();
    if (e.message !== "invalid api key") throw e;
  }
});
