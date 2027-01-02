const count = n => n.toLocaleString();
function svg(tag, attrs, text) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== undefined) el.textContent = text;
  return el;
}
function canvas(root, height, label) {
  const chart = svg("svg", {viewBox:"0 0 520 " + height, class:"chart", role:"img", "aria-label":label});
  root.replaceChildren(chart);
  return chart;
}
export function series(root, data, start, hours) {
  const bins = new Map(data.map(r => [r.bucket_hour, r]));
  const step = hours === 24 ? 1 : hours / 24;
  const groups = [];
  for (let i=0; i<24; i++) {
    const at = start + i * step * 3600;
    const values = [0,0,0,0];
    for (let j=0; j<step; j++) {
      const r = bins.get(at + j * 3600);
      if (!r) continue;
      values[0] += Math.max(0,r.prompt_tokens-r.cached_prompt_tokens);
      values[1] += r.cached_prompt_tokens;
      values[2] += Math.max(0,r.completion_tokens-r.reasoning_tokens);
      values[3] += r.reasoning_tokens;
    }
    groups.push({at,values,total:values.reduce((a,b)=>a+b,0)});
  }
  const chart = canvas(root, 202, "Fresh input, cached input, output and reasoning tokens");
  const peak = Math.max(...groups.map(g=>g.total));
  const labels = ["Fresh input","Cached","Output","Reasoning"];
  chart.append(svg("text",{x:0,y:12,class:"scale"},peak ? count(peak)+" tokens" : "No tokens in this period"));
  groups.forEach(({at,values,total},i)=>{
    const x = 2+i*21.6;
    let y = 174;
    const g = svg("g",{});
    const date = new Date(at*1000);
    g.append(svg("title",{},date.toLocaleString()+" · "+count(total)+" tokens"));
    g.append(svg("rect",{x,y:25,width:15,height:149,rx:3,class:"track"}));
    values.forEach((v,j)=>{
      if (!v) return;
      const height = v*149/peak;
      y -= height;
      g.append(svg("rect",{x,y,width:15,height,class:"bar c"+j}));
    });
    if (i%5 === 0) g.append(svg("text",{x,y:196,class:"scale"},hours === 24 ?
      date.toLocaleTimeString([], {hour:"2-digit",minute:"2-digit",hour12:false}) :
      date.toLocaleDateString([], {month:"short",day:"numeric"})));
    chart.append(g);
  });
  const legend = document.createElement("div");
  legend.className = "legend";
  labels.forEach((label,i)=>{
    const el = document.createElement("span");
    el.textContent = label;
    el.className = "c"+i;
    legend.append(el);
  });
  root.append(legend);
}
export function outcomes(root, stats) {
  const chart = canvas(root, 216, "Request outcomes");
  const rows = [["Completed",stats.requests-stats.errors-stats.cancelled],["Cancelled",stats.cancelled],["Errors",stats.errors]];
  rows.forEach(([label,n],i)=>{
    const y = 24 + i*72;
    chart.append(svg("text",{x:0,y,class:"scale"},label),svg("text",{x:518,y,class:"scale","text-anchor":"end"},count(n)));
    chart.append(svg("rect",{x:0,y:y+12,rx:4,width:520,height:12,class:"track"}));
    chart.append(svg("rect",{x:0,y:y+12,rx:4,width:Math.max(0,n)*520/(stats.requests||1),height:12,class:"bar c"+[2,3,0][i]}));
  });
}
