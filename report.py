"""Write a single self-contained, interactive HTML report from the results dict.

No external assets: the data is embedded as JSON and the charts are drawn as
SVG by a small vanilla-JavaScript renderer, so the file works offline and on
GitHub Pages.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

METHOD_ORDER = ["Ensemble (epistemic)", "Quantile regression", "Split conformal", "Conformalized QR"]
DOMAIN_ORDER = ["nominal", "dense_stop_go", "sensor_noise"]


def _row(results, h, method, domain):
    for r in results["rows"]:
        if r["horizon"] == h and r["method"] == method and r["domain"] == domain:
            return r
    raise KeyError((h, method, domain))


def _monitor(results, h, domain):
    return next(m for m in results["shift_monitor"] if m["horizon"] == h and m["domain"] == domain)


def _findings(results) -> list[str]:
    """Data-driven key findings, computed from the results (longest horizon)."""
    h = max(results["config"]["horizons_s"])
    tgt = results["config"]["target_coverage"]
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    f = []

    ens = _row(results, h, "Ensemble (epistemic)", "nominal")
    qr = _row(results, h, "Quantile regression", "nominal")
    sc = _row(results, h, "Split conformal", "nominal")
    cqr = _row(results, h, "Conformalized QR", "nominal")
    f.append(
        f"<b>Ensemble disagreement alone is not a prediction interval.</b> At the {h:.0f} s horizon the "
        f"ensemble-only interval covers {pct(ens['coverage'])} of true positions against a {pct(tgt)} target, "
        f"because model disagreement reflects epistemic uncertainty only and ignores the inherent randomness "
        f"of driver behaviour (aleatoric uncertainty).")
    f.append(
        f"<b>Conformal calibration delivers the promised coverage in familiar conditions.</b> Split conformal "
        f"({pct(sc['coverage'])}) and conformalized quantile regression ({pct(cqr['coverage'])}) reach the "
        f"{pct(tgt)} target on nominal data, while uncalibrated quantile regression slightly under-covers "
        f"({pct(qr['coverage'])}).")

    shifted = [_row(results, h, m, d) for m in METHOD_ORDER for d in DOMAIN_ORDER[1:]]
    worst = min(shifted, key=lambda r: r["coverage"])
    best = max(shifted, key=lambda r: r["coverage"])
    f.append(
        f"<b>Every method loses its coverage under distribution shift.</b> In the shifted conditions coverage "
        f"ranges from {pct(worst['coverage'])} to {pct(best['coverage'])}. The conformal guarantee assumes "
        f"test data is exchangeable with calibration data, which is exactly what a shift violates - "
        f"so a calibrated interval cannot be trusted on its own outside the operating conditions it was "
        f"calibrated for.")

    sd = {e["domain"]: e["mean_std"] for e in results["ensemble_std"] if e["horizon"] == h}
    mon = {d: _monitor(results, h, d) for d in DOMAIN_ORDER}
    f.append(
        f"<b>Yet ensemble disagreement is a useful shift signal.</b> Mean disagreement rises "
        f"{sd['dense_stop_go'] / sd['nominal']:.1f}x in dense stop-and-go traffic and "
        f"{sd['sensor_noise'] / sd['nominal']:.1f}x with sensor noise. A threshold set for a 5% false-alarm "
        f"rate in nominal conditions flags {pct(mon['dense_stop_go']['flag_rate'])} and "
        f"{pct(mon['sensor_noise']['flag_rate'])} of shifted samples (AUROC "
        f"{mon['dense_stop_go']['auroc_vs_nominal']:.2f} and {mon['sensor_noise']['auroc_vs_nominal']:.2f}).")
    f.append(
        "<b>Implication for guardrails:</b> the results suggest pairing two signals - a calibrated interval "
        "to size safety margins inside the validated operating conditions, and an independent "
        "uncertainty / shift monitor that requests constrained operation or a fallback when the "
        "calibration assumptions no longer hold.")
    return f


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Uncertainty Calibration for Vehicle Trajectory Prediction under Distribution Shift</title>
<style>
.viz-root{color-scheme:light;
  --surface-0:#f7f7f5;--surface-1:#ffffff;--border:#e4e4e1;--grid:#ececea;
  --text-primary:#191919;--text-secondary:#666666;--accent:#1f3864;
  --series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
  --surface-0:#111111;--surface-1:#191919;--border:#2e2e2e;--grid:#2a2a2a;
  --text-primary:#efefef;--text-secondary:#9c9c9c;--accent:#8fb3ef;
  --series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;
  --surface-0:#111111;--surface-1:#191919;--border:#2e2e2e;--grid:#2a2a2a;
  --text-primary:#efefef;--text-secondary:#9c9c9c;--accent:#8fb3ef;
  --series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;}
*{box-sizing:border-box}
body{margin:0}
.viz-root{background:var(--surface-0);color:var(--text-primary);min-height:100vh;
  font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1080px;margin:0 auto;padding:40px 24px 64px}
h1{font-size:28px;line-height:1.25;margin:0 0 8px;color:var(--accent)}
h2{font-size:19px;margin:40px 0 6px}
h3{font-size:15px;margin:0 0 2px}
p{margin:6px 0 12px}
.sub{color:var(--text-secondary);margin:0 0 4px}
.meta{color:var(--text-secondary);font-size:13px}
a{color:var(--accent)}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:20px 20px 14px;margin:14px 0}
.caption{color:var(--text-secondary);font-size:13px;margin:2px 0 10px}
.filters{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:22px 0 4px;position:sticky;top:0;
  background:var(--surface-0);padding:10px 0;z-index:5}
.filters .lbl{font-size:13px;color:var(--text-secondary)}
.seg{display:inline-flex;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:var(--surface-1)}
.seg button{all:unset;cursor:pointer;padding:6px 14px;font-size:13px;color:var(--text-secondary)}
.seg button[aria-pressed="true"]{background:var(--text-primary);color:var(--surface-1);font-weight:600}
.seg button:focus-visible{outline:2px solid var(--series-1);outline-offset:-2px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:8px 0}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
.tile .v{font-size:30px;font-weight:700;line-height:1.1}
.tile .k{font-size:13px;color:var(--text-secondary);margin-top:6px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--text-secondary);margin:4px 0 8px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px}
.legend i.line{height:2px;width:16px;border-radius:1px}
.multiples{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--text-secondary);font-size:11px}
svg .ttl{fill:var(--text-primary);font-size:12px;font-weight:600}
svg .val{fill:var(--text-primary);font-size:11px}
.grid line{stroke:var(--grid);stroke-width:1}
.axis line{stroke:var(--border)}
.mark{cursor:default}
.mark:hover,.mark:focus{filter:brightness(1.12);outline:none}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:6px 8px;border-bottom:1px solid var(--border)}
th:first-child,td:first-child,#metricsTable th:nth-child(2),#metricsTable td:nth-child(2){text-align:left}
#monitorTable{margin-top:12px}
th{color:var(--text-secondary);font-weight:600}
details summary{cursor:pointer;color:var(--text-secondary);font-size:13px;margin-top:6px}
.tip{position:fixed;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);
  border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:0 4px 16px rgba(0,0,0,.12);display:none;z-index:20;min-width:150px}
.tip .h{color:var(--text-secondary);margin-bottom:4px}
.tip .r{display:flex;align-items:center;gap:8px;justify-content:space-between}
.tip .r b{font-size:13px}
.tip .r span{display:inline-flex;align-items:center;gap:6px;color:var(--text-secondary)}
.tip .r i{display:inline-block;width:12px;height:2px}
ul.findings li{margin:0 0 10px}
code{font-size:13px;background:var(--surface-1);border:1px solid var(--border);border-radius:4px;padding:1px 5px}
.theme{margin-left:auto}
</style>
</head>
<body>
<div class="viz-root">
<main>
  <h1>Uncertainty Calibration for Vehicle Trajectory Prediction under Distribution Shift</h1>
  <p class="sub">How well do common uncertainty estimation methods for learned trajectory prediction stay calibrated
  when the operating conditions change - and what does that imply for safety guardrails?</p>
  <p class="meta">Praveen Saki &middot; Personal project &middot; Python, NumPy, Scikit-learn &middot;
  Data: simulated highway car-following (IDM), see <a href="#setup">Setup</a></p>

  <div class="filters" role="group" aria-label="Filters">
    <span class="lbl">Prediction horizon</span>
    <div class="seg" id="horizonSeg"></div>
    <span class="lbl">Target interval</span><span class="meta">__TARGET__% (&alpha; = __ALPHA__)</span>
    <div class="seg theme" id="themeSeg" aria-label="Theme"></div>
  </div>

  <div class="tiles" id="tiles"></div>

  <h2>Key findings</h2>
  <div class="card"><ul class="findings">__FINDINGS__</ul>
  <p class="caption">Findings are generated from the results at the longest horizon (__HMAX__ s).</p></div>

  <h2>Coverage of the nominal __TARGET__% interval</h2>
  <p class="caption">Share of true future positions that fall inside the predicted interval. A calibrated method sits on the
  target line. Hover a bar for exact values.</p>
  <div class="card"><div class="legend" id="legBars"></div><div id="barChart"></div></div>

  <h2>Calibration curves</h2>
  <p class="caption">Nominal versus empirical coverage across interval levels from 50% to 95%. Points on the diagonal are
  perfectly calibrated; below the diagonal the method is over-confident.</p>
  <div class="card"><div class="legend" id="legCurves"></div><div class="multiples" id="curves"></div></div>

  <h2>Ensemble disagreement as a shift monitor</h2>
  <p class="caption">A sample is flagged when ensemble disagreement exceeds its 95th percentile on nominal calibration data
  (about 5% false alarms in nominal conditions). In a guardrail, a flag would request constrained operation or a fallback.</p>
  <div class="card"><div id="monitorChart"></div>
  <table id="monitorTable"></table></div>

  <h2>All metrics</h2>
  <div class="card">
  <p class="caption">Interval score (Winkler) balances width and misses - lower is better. Width-error &rho; is the Spearman
  correlation between interval width and absolute error; it is 0 for constant-width split conformal.</p>
  <table id="metricsTable"></table></div>

  <h2 id="setup">Setup</h2>
  <div class="card">
  <p><b>Data.</b> A stochastic car-following simulator: platoons of eight heavy-duty vehicles (12 m) in one lane. The lead
  vehicle follows a random speed profile with a braking event; followers use the Intelligent Driver Model with
  per-driver parameters plus an Ornstein-Uhlenbeck acceleration disturbance, so the future is genuinely uncertain.</p>
  <p><b>Task.</b> From the last 2 s of observed ego speed, gap and relative speed (sampled every 0.5 s), predict the ego
  vehicle's longitudinal displacement 1, 2 and 3 s ahead. Targets are residuals relative to constant-velocity
  extrapolation.</p>
  <p><b>Operating conditions.</b> Models are trained and calibrated only on <i>nominal</i> free-flowing traffic, then tested on
  (1) held-out nominal episodes, (2) <i>dense stop-and-go</i> traffic with stronger braking waves and more aggressive drivers,
  and (3) <i>sensor noise</i>: nominal traffic with noisy gap and speed measurements - perception uncertainty propagating
  into the prediction.</p>
  <p><b>Methods.</b> (1) Bootstrap ensemble of 5 MLPs, interval = mean &plusmn; z&middot;std; (2) gradient-boosted quantile
  regression; (3) split conformal prediction on the ensemble mean; (4) conformalized quantile regression (Romano et al., 2019).
  Splits are made by episode to avoid leakage.</p>
  <p class="meta">__SIZES__</p>
  <p><b>Limitations.</b> Data are simulated, longitudinal-only and single-lane, so absolute numbers should not be read as
  properties of real traffic; the value is in the controlled comparison. A natural next step is to repeat the protocol on a
  public naturalistic dataset such as highD.</p>
  </div>
</main>
<div class="tip" id="tip" role="tooltip"></div>
</div>

<script type="application/json" id="data">__DATA__</script>
<script>
(function(){
const D = JSON.parse(document.getElementById('data').textContent);
const METHODS = __METHODS__;
const DOMAINS = __DOMAINS__;
const SHORT = {nominal:'Nominal', dense_stop_go:'Dense stop-and-go', sensor_noise:'Sensor noise'};
const COLOR = m => `var(--series-${METHODS.indexOf(m)+1})`;
const HORIZONS = D.config.horizons_s;
const TARGET = D.config.target_coverage;
let H = HORIZONS[HORIZONS.length-1];
const NS = 'http://www.w3.org/2000/svg';
const pct = (x,d=0) => (x==null?'-':(100*x).toFixed(d)+'%');
const tip = document.getElementById('tip');

function el(tag, attrs={}, parent){ const e=document.createElementNS(NS,tag);
  for(const k in attrs) e.setAttribute(k, attrs[k]); if(parent) parent.appendChild(e); return e; }
function txt(tag, s, attrs, parent){ const e=el(tag, attrs, parent); e.textContent=s; return e; }
function hel(tag, s, parent, cls){ const e=document.createElement(tag); if(s!=null) e.textContent=s; if(cls) e.className=cls; if(parent) parent.appendChild(e); return e; }

function showTip(evt, head, rows){
  tip.replaceChildren(); hel('div', head, tip, 'h');
  rows.forEach(r=>{ const row=hel('div',null,tip,'r'); const s=hel('span',null,row);
    if(r.color){ const i=hel('i',null,s); i.style.background=r.color; }
    s.appendChild(document.createTextNode(r.label)); hel('b', r.value, row); });
  tip.style.display='block';
  const x = evt.clientX ?? (evt.target.getBoundingClientRect().left), y = evt.clientY ?? (evt.target.getBoundingClientRect().top);
  const w = tip.offsetWidth; tip.style.left = Math.min(window.innerWidth-w-8, x+14)+'px'; tip.style.top=(y+14)+'px';
}
function hideTip(){ tip.style.display='none'; }

const row = (m,d,h=H) => D.rows.find(r=>r.horizon===h && r.method===m && r.domain===d);
const mon = (d,h=H) => D.shift_monitor.find(r=>r.horizon===h && r.domain===d);

function legend(id, kind){ const L=document.getElementById(id); L.replaceChildren();
  METHODS.forEach(m=>{ const s=hel('span',null,L); const i=hel('i',null,s); if(kind==='line') i.className='line';
    i.style.background=COLOR(m); s.appendChild(document.createTextNode(m)); }); }

function tiles(){ const T=document.getElementById('tiles'); T.replaceChildren();
  const cqrN = row('Conformalized QR','nominal');
  const shifted = METHODS.flatMap(m=>DOMAINS.slice(1).map(d=>row(m,d)));
  const best = shifted.reduce((a,b)=>a.coverage>b.coverage?a:b);
  const sd = d => D.ensemble_std.find(e=>e.horizon===H && e.domain===d).mean_std;
  const ratio = Math.max(sd('dense_stop_go'), sd('sensor_noise'))/sd('nominal');
  [[pct(cqrN.coverage,1), `Conformalized QR coverage, nominal (target ${pct(TARGET)})`],
   [pct(best.coverage,1), `Best coverage of any method under shift (${best.method}, ${SHORT[best.domain]})`],
   [ratio.toFixed(1)+'x', 'Largest rise in ensemble disagreement under shift vs nominal']]
  .forEach(([v,k])=>{ const t=hel('div',null,T,'tile'); hel('div',v,t,'v'); hel('div',k,t,'k'); });
}

function barChart(){
  const host=document.getElementById('barChart'); host.replaceChildren();
  const W=980,Hh=300,m={l:44,r:10,t:16,b:34}; const iw=W-m.l-m.r, ih=Hh-m.t-m.b;
  const svg=el('svg',{viewBox:`0 0 ${W} ${Hh}`,role:'img','aria-label':'Coverage by method and condition'},host);
  const g=el('g',{transform:`translate(${m.l},${m.t})`},svg);
  const y=v=>ih-v*ih; const grid=el('g',{class:'grid'},g);
  [0,.25,.5,.75,1].forEach(v=>{ el('line',{x1:0,x2:iw,y1:y(v),y2:y(v)},grid); txt('text',pct(v),{x:-8,y:y(v)+4,'text-anchor':'end'},g); });
  const band=iw/DOMAINS.length, bw=Math.min(24,(band*0.7)/METHODS.length), gap=2;
  DOMAINS.forEach((d,i)=>{ const groupW=METHODS.length*bw+(METHODS.length-1)*gap; const x0=i*band+(band-groupW)/2;
    txt('text',D.domain_labels[d],{x:i*band+band/2,y:ih+22,'text-anchor':'middle',class:'ttl'},g);
    METHODS.forEach((mm,j)=>{ const r=row(mm,d); const x=x0+j*(bw+gap), h=ih-y(r.coverage), r4=Math.min(4,h/2);
      const p=el('path',{d:`M${x},${ih}V${ih-h+r4}Q${x},${ih-h} ${x+r4},${ih-h}H${x+bw-r4}Q${x+bw},${ih-h} ${x+bw},${ih-h+r4}V${ih}Z`,
        fill:COLOR(mm),class:'mark',tabindex:0},g);
      const hit=el('rect',{x:x-gap/2,y:0,width:bw+gap,height:ih,fill:'transparent'},g);
      const on=e=>showTip(e,`${D.domain_labels[d]} · ${H} s`,[{label:mm,value:pct(r.coverage,1),color:COLOR(mm)},{label:'Mean width',value:r.mean_width.toFixed(2)+' m'}]);
      [p,hit].forEach(t=>{ t.addEventListener('pointermove',on); t.addEventListener('pointerleave',hideTip); });
      p.addEventListener('focus',e=>{const b=p.getBoundingClientRect(); showTip({clientX:b.right,clientY:b.top},`${D.domain_labels[d]} · ${H} s`,[{label:mm,value:pct(r.coverage,1),color:COLOR(mm)}]);});
      p.addEventListener('blur',hideTip);
    });
  });
  el('line',{x1:0,x2:iw,y1:y(TARGET),y2:y(TARGET),stroke:'var(--text-primary)','stroke-width':1.5},g);
  txt('text',`Target ${pct(TARGET)}`,{x:iw,y:y(TARGET)-6,'text-anchor':'end',class:'val'},g);
  el('line',{x1:0,x2:iw,y1:ih,y2:ih,stroke:'var(--text-secondary)'},g);
}

function curves(){
  const host=document.getElementById('curves'); host.replaceChildren();
  DOMAINS.forEach(d=>{
    const W=340,Hh=300,m={l:40,r:12,t:26,b:36}; const iw=W-m.l-m.r, ih=Hh-m.t-m.b;
    const box=hel('div',null,host);
    const svg=el('svg',{viewBox:`0 0 ${W} ${Hh}`,role:'img','aria-label':`Calibration curves, ${D.domain_labels[d]}`},box);
    txt('text',D.domain_labels[d],{x:m.l,y:14,class:'ttl'},svg);
    const g=el('g',{transform:`translate(${m.l},${m.t})`},svg);
    const x=v=>v*iw, y=v=>ih-v*ih; const grid=el('g',{class:'grid'},g);
    [0,.25,.5,.75,1].forEach(v=>{ el('line',{x1:0,x2:iw,y1:y(v),y2:y(v)},grid); txt('text',pct(v),{x:-6,y:y(v)+4,'text-anchor':'end'},g);
      txt('text',pct(v),{x:x(v),y:ih+16,'text-anchor':'middle'},g); });
    txt('text','Nominal coverage',{x:iw/2,y:ih+32,'text-anchor':'middle'},g);
    el('line',{x1:x(0),y1:y(0),x2:x(1),y2:y(1),stroke:'var(--text-secondary)','stroke-width':1},g);
    const cs = METHODS.map(mm=>({m:mm,pts:D.curves.find(c=>c.horizon===H&&c.method===mm&&c.domain===d).points}));
    cs.forEach(c=>{ el('polyline',{points:c.pts.map(p=>`${x(p.nominal)},${y(p.empirical)}`).join(' '),fill:'none',stroke:COLOR(c.m),
      'stroke-width':2,'stroke-linejoin':'round','stroke-linecap':'round'},g);
      c.pts.forEach(p=>el('circle',{cx:x(p.nominal),cy:y(p.empirical),r:4,fill:COLOR(c.m),stroke:'var(--surface-1)','stroke-width':2},g)); });
    const hair=el('line',{y1:0,y2:ih,stroke:'var(--text-secondary)','stroke-width':1,visibility:'hidden'},g);
    const ov=el('rect',{x:0,y:0,width:iw,height:ih,fill:'transparent',tabindex:0},g);
    const levels=cs[0].pts.map(p=>p.nominal);
    const show=(e,nom)=>{ hair.setAttribute('x1',x(nom)); hair.setAttribute('x2',x(nom)); hair.setAttribute('visibility','visible');
      showTip(e,`${SHORT[d]} · nominal ${pct(nom)} · ${H} s`, cs.map(c=>({label:c.m,color:COLOR(c.m),value:pct(c.pts.find(p=>p.nominal===nom).empirical,1)}))); };
    ov.addEventListener('pointermove',e=>{ const b=ov.getBoundingClientRect(); const v=(e.clientX-b.left)/b.width;
      const nom=levels.reduce((a,c)=>Math.abs(c-v)<Math.abs(a-v)?c:a); show(e,nom); });
    ov.addEventListener('pointerleave',()=>{hideTip();hair.setAttribute('visibility','hidden');});
    ov.addEventListener('focus',()=>{const b=ov.getBoundingClientRect(); show({clientX:b.right,clientY:b.top},TARGET);});
    ov.addEventListener('blur',()=>{hideTip();hair.setAttribute('visibility','hidden');});
  });
}

function monitor(){
  const host=document.getElementById('monitorChart'); host.replaceChildren();
  const W=980,Hh=150,m={l:180,r:110,t:6,b:10}; const iw=W-m.l-m.r, ih=Hh-m.t-m.b;
  const svg=el('svg',{viewBox:`0 0 ${W} ${Hh}`,role:'img','aria-label':'Share of samples flagged by the uncertainty monitor'},host);
  const g=el('g',{transform:`translate(${m.l},${m.t})`},svg);
  const band=ih/DOMAINS.length, bh=24;
  DOMAINS.forEach((d,i)=>{ const r=mon(d); const yy=i*band+(band-bh)/2, w=Math.max(r.flag_rate*iw,1), r4=Math.min(4,w/2);
    txt('text',D.domain_labels[d],{x:-10,y:yy+bh/2+4,'text-anchor':'end',class:'ttl'},g);
    const p=el('path',{d:`M0,${yy}H${w-r4}Q${w},${yy} ${w},${yy+r4}V${yy+bh-r4}Q${w},${yy+bh} ${w-r4},${yy+bh}H0Z`,fill:COLOR(METHODS[0]),class:'mark',tabindex:0},g);
    txt('text',pct(r.flag_rate,1)+' flagged',{x:w+8,y:yy+bh/2+4,class:'val'},g);
    const on=e=>showTip(e,`${D.domain_labels[d]} · ${H} s`,[{label:'Flagged',value:pct(r.flag_rate,1),color:COLOR(METHODS[0])},
      {label:'AUROC vs nominal',value:r.auroc_vs_nominal==null?'-':r.auroc_vs_nominal.toFixed(2)}]);
    p.addEventListener('pointermove',on); p.addEventListener('pointerleave',hideTip);
  });
  el('line',{x1:0,x2:0,y1:0,y2:ih,stroke:'var(--text-secondary)'},g);
  const t=document.getElementById('monitorTable'); t.replaceChildren();
  const hr=hel('tr',null,hel('thead',null,t));
  ['Condition','Flagged','CQR coverage (not flagged)','CQR coverage (flagged)','AUROC vs nominal'].forEach(s=>hel('th',s,hr));
  const tb=hel('tbody',null,t);
  DOMAINS.forEach(d=>{ const r=mon(d), tr=hel('tr',null,tb);
    [D.domain_labels[d],pct(r.flag_rate,1),pct(r.cqr_coverage_unflagged,1),pct(r.cqr_coverage_flagged,1),
     r.auroc_vs_nominal==null?'-':r.auroc_vs_nominal.toFixed(2)].forEach(s=>hel('td',s,tr)); });
}

function table(){
  const t=document.getElementById('metricsTable'); t.replaceChildren();
  const hr=hel('tr',null,hel('thead',null,t));
  ['Condition','Method','Coverage','Mean width (m)','Interval score','Width-error ρ'].forEach(s=>hel('th',s,hr));
  const tb=hel('tbody',null,t);
  DOMAINS.forEach(d=>METHODS.forEach(mm=>{ const r=row(mm,d), tr=hel('tr',null,tb);
    [D.domain_labels[d],mm,pct(r.coverage,1),r.mean_width.toFixed(2),r.interval_score.toFixed(2),r.width_error_spearman.toFixed(2)].forEach(s=>hel('td',s,tr)); }));
}

function seg(id, opts, cur, onPick){ const S=document.getElementById(id); S.replaceChildren();
  opts.forEach(([val,label])=>{ const b=hel('button',label,S); b.type='button'; b.setAttribute('aria-pressed', String(val===cur));
    b.addEventListener('click',()=>onPick(val)); }); }

function render(){
  seg('horizonSeg', HORIZONS.map(h=>[h,`${h} s`]), H, v=>{H=v;render();});
  const theme=document.documentElement.getAttribute('data-theme')||'auto';
  seg('themeSeg', [['auto','Auto'],['light','Light'],['dark','Dark']], theme, v=>{
    if(v==='auto') document.documentElement.removeAttribute('data-theme'); else document.documentElement.setAttribute('data-theme',v); render(); });
  legend('legBars','rect'); legend('legCurves','line');
  tiles(); barChart(); curves(); monitor(); table();
}
render();
})();
</script>
</body>
</html>
"""


def write_report(results: dict, path) -> None:
    cfg = results["config"]
    h_max = max(cfg["horizons_s"])
    sizes = (f"Samples - train: {cfg['n_train']:,}, calibration: {cfg['n_cal']:,}, test: "
             + ", ".join(f"{results['domain_labels'][d]} {n:,}" for d, n in cfg["n_test"].items())
             + f". Random seed {cfg['seed']}.")
    data = json.dumps(results).replace("</", "<\\/")
    out = (TEMPLATE
           .replace("__DATA__", data)
           .replace("__METHODS__", json.dumps(METHOD_ORDER))
           .replace("__DOMAINS__", json.dumps(DOMAIN_ORDER))
           .replace("__FINDINGS__", "".join(f"<li>{x}</li>" for x in _findings(results)))
           .replace("__TARGET__", f"{100 * cfg['target_coverage']:.0f}")
           .replace("__ALPHA__", f"{1 - cfg['target_coverage']:.2f}")
           .replace("__HMAX__", f"{h_max:.0f}")
           .replace("__SIZES__", html.escape(sizes)))
    Path(path).write_text(out, encoding="utf-8")
