#!/usr/bin/env python3
"""Local GUI for sweep_architectures.py. Keep both files next to each other in SNN/.

Run from the repo root:
    python SNN/view_snn_sweep.py --runs .build/snn-sweep-cuda-2
Click a validation point, then Run independent test. Scores use integer replay
of the selected checkpoint, not the current HLS weights or FPGA hardware.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import traceback
import webbrowser

SNN = Path(__file__).resolve().parent
ROOT = SNN.parent
METRICS = ("accuracy","square","triangle","train_loss")
RUN_ID = re.compile(r"[a-zA-Z0-9_-]+\Z")
CLASSES = ("idle","square","triangle","circle","stroke")


def jread(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def scan(root):
    """Use only the sweep's own completed-run files and actual saved epochs."""
    runs={}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not RUN_ID.fullmatch(folder.name):
            continue
        if not all((folder/n).is_file() for n in ("done.json","history.json","run.json")):
            continue
        done=jread(folder/"done.json")
        spec=jread(folder/"run.json")
        history=jread(folder/"history.json")
        if folder.name!=f"{spec['config']}_s{spec['seed']}":
            raise ValueError(f"{folder.name}: run folder does not agree with its saved config/seed.")
        epochs=[]
        for row in history:
            ep=int(row["epoch"])
            if (folder/f"epoch_{ep:04}.pt").is_file():
                values={k:float(row[k]) for k in METRICS}
                if all(math.isfinite(v) for v in values.values()):
                    epochs.append({"epoch":ep,**values})
        if epochs:
            runs[folder.name]={"id":folder.name, "config":str(spec["config"]),
                              "seed":int(spec["seed"]), "history":epochs,
                              **{k:done[k] for k in ("accuracy","square","triangle","parameters",
                                                      "shape_floor","tail_accuracy","epoch")}}
    return sorted(runs.values(),key=lambda r:(-r["shape_floor"],-r["tail_accuracy"],r["parameters"],r["id"]))


def evaluate(a, rid, epoch):
    """Read the exact checkpoint and prepare an independent split with its own training metadata."""
    os.environ.setdefault("OMP_NUM_THREADS","1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    import numpy as np
    import torch
    import sweep_architectures as sweep
    import evaluate_test as prep
    torch.set_num_threads(min(a.test_jobs,4))
    sweep.deps()

    # run.json is authoritative for the expected config, data hashes, and seed.
    if not RUN_ID.fullmatch(rid) or epoch<1:
        raise ValueError("Invalid run or epoch.")
    folder=a.runs/rid
    meta=jread(folder/"run.json")
    point=folder/f"epoch_{epoch:04}.pt"
    arch=meta["config"]
    if epoch>meta["epochs"] or rid!=f"{arch}_s{meta['seed']}" or arch not in sweep.ARCH:
        raise ValueError("Run or epoch does not match the recorded sweep configuration.")
    ck=torch.load(point,map_location="cpu",weights_only=True)
    if (ck["settings"]!=meta or not ck["history"] or ck["history"][-1]["epoch"]!=epoch
        or json.loads(json.dumps(sweep.ARCH[arch]))!=meta["arch"]):
        raise ValueError("Checkpoint, selected epoch, and sweep script do not match.")
    if meta["code_sha256"]!=sha(SNN/"sweep_architectures.py"):
        raise ValueError("Use the original sweep_architectures.py that produced this checkpoint.")
    if not a.dataset.is_file():
        raise ValueError(f"Training export not found: {a.dataset}. Pass the original --dataset path.")
    dataset=sweep.Dataset(a.dataset)
    if meta["dataset"]!=dataset.fingerprints:
        raise ValueError("Training export does not match this checkpoint. Pass the original --dataset path.")
    cfg=dataset.preprocessing
    if tuple(prep.CLASSES)!=CLASSES or tuple(dataset.classes)!=CLASSES or cfg["window_samples"]!=147:
        raise ValueError("The test and training class map or input size differs.")
    cal=a.calibration or prep.DEFAULT_CAL
    if sha(cal)!=cfg["calibration_sha256"]:
        raise ValueError("Calibration differs from training. Pass the original file with --calibration.")
    constants=prep.preprocessing_constants(cal)
    _,b,num,den=constants
    dh=lambda z:hashlib.sha256(z.astype("<f8").tobytes()).hexdigest()
    if (dh(b)!=cfg["fir_coefficients_sha256"] or
        dh(np.concatenate((num.ravel(),den.ravel())))!=cfg["iir_coefficients_sha256"]
        or prep.DEFAULT_IIR_DELAY!=cfg["iir_delay_s_approx"] or (len(b)-1)//2!=cfg["fir_delay_samples"]):
        raise ValueError("Current filter coefficients or delay do not match the training export.")
    norms=dataset.normalization["modes"]
    mu=np.asarray(norms["FIR"]["MU_Q6"])
    gain=np.asarray(norms["FIR"]["K_Q20"])
    if any(not(np.array_equal(mu,norms[m]["MU_Q6"]) and np.array_equal(gain,norms[m]["K_Q20"]))
           for m in prep.MODES):
        raise ValueError("This viewer requires the same hardware normalization across modes.")
    groups=[sorted((a.data/c).glob("*.csv")) for c in CLASSES]
    if not all(groups):
        raise ValueError(f"No independent raw test captures for at least one class under {a.data}.")
    paths=[p for g in groups for p in g]
    ids=[f"{p.parent.name}/{p.stem}" for p in paths]
    if set(dataset.recording_ids)&set(ids):
        raise ValueError("At least one test recording ID already exists in the training export.")
    raw_hashes=[sha(p) for p in paths]
    if len(set(raw_hashes))!=len(paths):
        raise ValueError("Duplicate raw test capture bytes detected.")
    y=np.repeat(np.arange(len(CLASSES)), [len(g) for g in groups])
    hashes=[[r,h,sha(p.with_suffix(".json")) if p.with_suffix(".json").is_file() else ""]
            for r,h,p in zip(ids,raw_hashes,paths)]
    code_paths=[SNN/"evaluate_test.py",Path(__file__).resolve()]
    code_paths+=sorted((ROOT/"PCFiles/dataset").glob("*.py"))
    signature=hashlib.sha256(json.dumps([hashes,meta["dataset"],[sha(p) for p in code_paths]],
                                       sort_keys=True).encode()).hexdigest()
    save_root=a.runs/"independent_test"
    save_root.mkdir(exist_ok=True)
    cache=save_root/f"q12_{signature[:24]}.npz"
    views=None
    if cache.is_file():
        with np.load(cache,allow_pickle=False) as z:
            if str(z["signature"])==signature:
                views=z["windows"]
    if views is None:
        print(f"Preparing {len(paths)} raw recordings with the original calibration, FIR/IIR and Q12 normalization.",flush=True)
        args=((p,constants,cfg["decimation"],147,mu,gain) for p in paths)
        rows=[]
        with ProcessPoolExecutor(max_workers=a.test_jobs,mp_context=multiprocessing.get_context("spawn")) as pool:
            for i,result in enumerate(pool.map(prep.prepare_recording,args,chunksize=4),1):
                rows.append(result[0])
                if i%50==0 or i==len(paths):
                    print(f"Prepared {i}/{len(paths)} recordings",flush=True)
        views=np.stack(rows)
        tmp=cache.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,windows=views,signature=signature)
        tmp.replace(cache)
    if views.shape!=(len(paths),len(prep.MODES),147,6) or views.dtype!=np.int16:
        raise ValueError("Invalid preprocessed test windows.")
    model=sweep.build_model(arch)
    model.load_state_dict(ck["model"])
    model.eval()
    scores={}
    for j,mode in enumerate(prep.MODES):
        print(f"Scoring {mode} with fixed-point integer replay",flush=True)
        xs=torch.from_numpy(np.ascontiguousarray(views[:,j]))
        with torch.no_grad():
            scores[mode]=np.concatenate([sweep.integer_scores(model,arch,sweep.encode(b))[0]
                                         for b in xs.split(32)])
    predicted={m:z.argmax(1) for m,z in scores.items()}
    fir_iir=prep.metrics(np.tile(y,2),np.concatenate([predicted[m] for m in ("FIR","IIR")]))
    result={"run":rid,"config":arch,"seed":meta["seed"],"epoch":epoch,"checkpoint_sha256":sha(point),
            "test_fingerprint":signature,"recordings":len(paths),"classes":CLASSES,
            "method":"Fixed-point software replay of the selected epoch; not an FPGA timing result.",
            "fir_iir":fir_iir,"by_mode":{m:prep.metrics(y,p) for m,p in predicted.items()}}
    out=save_root/rid
    out.mkdir(exist_ok=True)
    name=f"epoch_{epoch:04}_{signature[:10]}_{result['checkpoint_sha256'][:10]}"
    csv_path=out/(name+".csv")
    with csv_path.with_suffix(".csv.tmp").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["recording","expected","mode","predicted",*[f"score_{c}_q12" for c in CLASSES]])
        for i,r in enumerate(ids):
            for m,p in predicted.items():
                w.writerow([r,CLASSES[y[i]],m,CLASSES[p[i]],*map(int,scores[m][i])])
    csv_path.with_suffix(".csv.tmp").replace(csv_path)
    json_path=out/(name+".json")
    result["predictions_file"]=str(csv_path)
    dump(json_path,result)
    print(f"FIR/IIR accuracy {fir_iir['accuracy']:.2%} ({len(paths)} real recordings).",flush=True)
    return json_path

def serve(a):
    rows=scan(a.runs)
    options={r["id"]:{e["epoch"] for e in r["history"]} for r in rows}
    nonce=secrets.token_urlsafe(24)
    lock=threading.Lock()
    status={"state":"idle"}

    def work(rid,ep):
        cmd=[sys.executable,str(Path(__file__).resolve()),"--runs",str(a.runs),"--data",str(a.data),
             "--dataset",str(a.dataset),"--test-jobs",str(a.test_jobs),"--test",rid,str(ep)]
        if a.calibration:
            cmd+=["--calibration",str(a.calibration)]
        log_path=a.runs/"independent_test"
        result_path=None
        recent=""
        env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
        try:
            log_path.mkdir(exist_ok=True)
            with (log_path/"viewer.log").open("a",encoding="utf-8") as log:
                with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      text=True,encoding="utf-8",errors="replace",env=env) as child:
                    for line in child.stdout:
                        recent=line.strip() or recent
                        log.write(line); log.flush()
                        if line.startswith("RESULT_FILE="):
                            result_path=Path(line.partition("=")[2].strip())
                        with lock:
                            status["message"]=recent
                    if child.wait()!=0 or result_path is None:
                        raise RuntimeError(recent or "The test process failed. See independent_test/viewer.log.")
            result=jread(result_path)
            with lock:
                status.update(state="done",result=result,message="Finished")
        except Exception as exc:
            with lock:
                status.update(state="error",message=str(exc))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):
            pass

        def send_bytes(self, data, kind, code=200):
            self.send_response(code)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("X-Frame-Options","DENY")
            self.end_headers()
            self.wfile.write(data)

        def data(self,obj,code=200):
            self.send_bytes(json.dumps(obj,allow_nan=False).encode(),"application/json; charset=utf-8",code)

        def valid_host(self):
            if self.headers.get("Host")==f"127.0.0.1:{self.server.server_port}":
                return True
            self.data({"message":"Use the localhost URL printed by the viewer."},403)
            return False

        def do_GET(self):
            if not self.valid_host():
                return
            if self.path=="/":
                self.send_bytes(PAGE.replace("__NONCE__",nonce).encode(),"text/html; charset=utf-8")
            elif self.path=="/runs":
                self.data({"runs":rows,"folder":str(a.runs)})
            elif self.path=="/status":
                with lock:
                    current=dict(status)
                self.data(current)
            else:
                self.data({"message":"Not found."},404)

        def do_POST(self):
            if not self.valid_host():
                return
            if self.path!="/test" or self.headers.get("X-Viewer-Token")!=nonce:
                self.data({"message":"Invalid viewer request."},403)
                return
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=1024:
                    raise ValueError
                args=json.loads(self.rfile.read(n))
                rid=args["run"]; ep=args["epoch"]
                if not isinstance(rid,str) or type(ep) is not int or ep not in options.get(rid,()):
                    raise ValueError
            except (TypeError,KeyError,ValueError):
                self.data({"message":"Choose a valid run and saved epoch."},400)
                return
            with lock:
                if status["state"]=="running":
                    self.data({"message":"A test is already running."},409)
                    return
                status.clear()
                status.update(state="running",run=rid,epoch=ep,message="Loading saved checkpoint")
            threading.Thread(target=work,args=(rid,ep),daemon=True).start()
            self.data({"state":"running"},202)

    with ThreadingHTTPServer(("127.0.0.1",a.port),Handler) as server:
        url=f"http://127.0.0.1:{server.server_port}/"
        print(f"Open {url}   (Ctrl+C in this terminal to close)",flush=True)
        if not a.no_browser:
            threading.Thread(target=webbrowser.open,args=(url,),daemon=True).start()
        server.serve_forever()

PAGE=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SNN sweep viewer</title>
<style>
:root {color-scheme:dark; font:15px system-ui,sans-serif; --fg:#e9eff8; --dim:#a4b3c9; --line:#2b3b53; --panel:#142034; background:#0b1423; color:var(--fg)}
body {margin:0} main{max-width:1180px; margin:auto; padding:24px}
h1{font-size:30px;margin:0 0 6px} h2{font-size:19px;margin:0 0 10px}
p{margin:8px 0;color:var(--dim)} .sub{font-size:13px;color:var(--dim)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:17px;margin:15px 0}
.controls,.legend{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:10px 0}
button,select,input{font:inherit;color:var(--fg);background:#1b2b43;border:1px solid #496181;border-radius:6px;padding:7px 10px}
button{cursor:pointer} button.primary{background:#77ddec;border-color:#77ddec;color:#092334;font-weight:bold}
button:disabled{opacity:.55;cursor:not-allowed} button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #8ce3ed}
.twrap{overflow:auto} table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);text-align:right;padding:8px 10px; white-space:nowrap}
th:first-child,td:first-child{text-align:left} th{color:#c6d6ee;font-size:13px}
tr.active{background:#223752} td button{border:0;background:transparent;padding:2px;text-align:left;color:#c5f8ff;text-decoration:underline}
svg{display:block;width:100%;background:#101a2d;border-radius:8px;cursor:crosshair;touch-action:manipulation}
svg text{fill:#c5d2e6;font-size:13px} svg .grid{stroke:#2c3b52}
.legend span{font-size:13px} .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
#folder,#outputs{overflow-wrap:anywhere} #status{min-height:20px}.warn{color:#f8cc83}.err{color:#ffadae}
label{color:#dae4f6} #epoch{width:5em} #selected{font-weight:bold}
@media(max-width:640px){main{padding:10px}.card{padding:10px}}
</style></head>
<body><main>
<h1>SNN sweep viewer</h1>
<p id="folder">Loading finished runs…</p>
<section class="card"><h2>Top 5 · validation</h2>
<p class="sub">Ranked like the sweep: five-epoch square/triangle recall floor, then mean FIR/IIR accuracy. Click a model to select its recommended epoch.</p>
<div class="twrap"><table>
<thead><tr><th>Run</th><th>Epoch</th><th>FIR/IIR accuracy</th><th>Square recall</th><th>Triangle recall</th><th>Shape floor</th><th>Parameters</th></tr></thead>
<tbody id="top"></tbody></table></div></section>
<section class="card"><h2>Validation curves</h2>
<div class="controls">
<label>Graph <select id="metric"><option value="accuracy">FIR/IIR accuracy</option><option value="square">Square recall</option><option value="triangle">Triangle recall</option><option value="train_loss">Training loss</option></select></label>
<label>Show <select id="scope"><option value="top">Top 5 + selected</option><option value="one">Selected only</option><option value="all">All runs</option></select></label>
<label>Run <select id="model"></select></label>
<label>Epoch <input id="epoch" type="number" step="1" min="1"></label>
</div>
<svg id="chart" viewBox="0 0 1040 330" role="img" aria-label="Clickable curve chart: use the run and epoch inputs for keyboard selection"></svg>
<div class="legend" id="legend"></div>
<p class="sub">Click near a point to select its run and saved epoch, or set both using the controls above.</p>
<div class="controls"><span id="selected"></span><button class="primary" id="test" disabled>Run independent test</button></div>
<p class="sub warn">Pick checkpoints using validation. Repeatedly choosing the best test result turns the test set into another validation set.</p>
<div id="status" role="status" aria-live="polite"></div></section>
<section class="card" id="results" hidden><h2 id="testTitle"></h2>
<p id="testNote"></p><div class="twrap"><table id="scores"></table></div>
<h3>FIR/IIR confusion matrix</h3><div class="twrap"><table id="matrix"></table></div>
<p id="outputs" class="sub"></p></section>
</main><script>
"use strict";
const token="__NONCE__", $=x=>document.getElementById(x);
const colors=["#54dae9","#f6b969","#d2a4ff","#87e1a3","#ff9cba","#85aaff","#f8de77","#f89778","#82ddd1","#c5c6e8"];
let runs=[], selected=null, epoch=null, hit=[], busy=false, state="idle";
const title={accuracy:"FIR/IIR validation accuracy (%)",square:"Square validation recall (%)",triangle:"Triangle validation recall (%)",train_loss:"Training cross-entropy"};
const percent=v=>(100*v).toFixed(1)+"%";
const color=r=>colors[runs.indexOf(r)%colors.length];
const svgNS="http://www.w3.org/2000/svg";
function element(tag,txt){let e=document.createElement(tag); if(txt!==undefined)e.textContent=txt;return e;}
function svg(tag, attrs, value){
  let n=document.createElementNS(svgNS,tag); Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));
  if(value!==undefined)n.textContent=value; $("chart").append(n);return n;
}
function choose(r,ep,update=true){
  selected=r; epoch=ep;
  $("model").value=r.id; $("epoch").value=ep; $("epoch").min=r.history[0].epoch;
  $("epoch").max=r.history.at(-1).epoch;
  $("selected").textContent=r.id+" · epoch "+ep;
  $("test").disabled=busy;
  if(update){ renderTable(); draw(); }
}
function renderTable(){
  const top=$("top"); top.replaceChildren();
  runs.slice(0,5).forEach((r,i)=>{
    const row=element("tr"); if(r===selected)row.className="active";
    const cell=element("td"); const b=element("button", (i+1)+". "+r.id);
    b.onclick=()=>choose(r,r.epoch); cell.append(b);row.append(cell);
    [r.epoch,percent(r.accuracy),percent(r.square),percent(r.triangle),percent(r.shape_floor),
      r.parameters.toLocaleString()].forEach(v=>row.append(element("td",v)));
    top.append(row);
  });
}
function draw(){
  $("chart").replaceChildren(); $("legend").replaceChildren();hit=[];
  const metric=$("metric").value, loss=metric==="train_loss";
  const scope=$("scope").value;
  const visible=scope==="all"?runs:scope==="one"?[selected]:Array.from(new Set([...runs.slice(0,5),selected]));
  const points=visible.flatMap(r=>r.history);
  const xlo=Math.min(...points.map(p=>p.epoch));
  const xhi=Math.max(xlo+1,...points.map(p=>p.epoch));
  const values=points.map(p=>p[metric]*(loss?1:100));
  const vmin=Math.min(...values),vmax=Math.max(...values);
  const lo=loss?Math.max(0,vmin-.08):Math.max(0,Math.floor((vmin-5)/10)*10);
  const hi=loss?Math.max(lo+.12,vmax+.08):Math.min(100,Math.max(lo+10,Math.ceil((vmax+5)/10)*10));
  const X=e=>68+944*(e-xlo)/(xhi-xlo),Y=v=>282-243*(v-lo)/(hi-lo);
  for(let i=0;i<6;i++) {
    let v=lo+(hi-lo)*i/5,y=Y(v);
    svg("line",{x1:68,x2:1012,y1:y,y2:y,class:"grid"});
    svg("text",{x:60,y:y+4,"text-anchor":"end"},v.toFixed(loss?2:0));
  }
  for(const ep of new Set(Array.from({length:7},(_,i)=>Math.round(xlo+(xhi-xlo)*i/6)))) {
    let x=X(ep);
    svg("line",{x1:x,x2:x,y1:39,y2:282,class:"grid"});
    svg("text",{x,y:302,"text-anchor":"middle"},ep);
  }
  svg("text",{x:68,y:24},title[metric]); svg("text",{x:540,y:324,"text-anchor":"middle"},"Epoch");
  for(const r of visible){
    let series=r.history.map(p=>({x:X(p.epoch),y:Y(p[metric]*(loss?1:100)),epoch:p.epoch,r}));
    let col=color(r), active=r===selected;
    svg("polyline",{points:series.map(p=>p.x+","+p.y).join(" "),fill:"none",stroke:col,"stroke-width":active?3:1.55,
                    opacity:active?1:.73});
    for(const p of series) {
      hit.push(p); let marked=active&&p.epoch===epoch;
      svg("circle",{cx:p.x,cy:p.y,r:marked?7:2,fill:col,stroke:marked?"#fff":"none","stroke-width":1.5});
    }
    const l=element("span");let d=element("i");d.className="dot";d.style.background=col;
    l.append(d,document.createTextNode(r.id));$("legend").append(l);
  }
}
$("chart").onclick=e=>{
  const svgEl=$("chart"), m=svgEl.getScreenCTM();
  if(!m||!hit.length)return;
  const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(m.inverse());
  const dist=q=>(q.x-p.x)**2+(q.y-p.y)**2+(q.r===selected?0:4);
  const nearest=hit.reduce((a,b)=>dist(b)<dist(a)?b:a);
  choose(nearest.r,nearest.epoch);
};
$("metric").onchange=draw; $("scope").onchange=draw;
$("model").onchange=()=>{
  let r=runs.find(r=>r.id===$("model").value); if(r)choose(r,r.epoch);
};
$("epoch").onchange=()=>{
  if(!selected)return;const e=Number($("epoch").value);
  let nearest=selected.history.reduce((a,b)=>Math.abs(a.epoch-e)<=Math.abs(b.epoch-e)?a:b);
  choose(selected,nearest.epoch);
};
function table(id,head,lines){
  let tb=$(id);tb.replaceChildren();
  let row=element("tr");head.forEach(t=>row.append(element("th",t))); tb.append(row);
  lines.forEach(line=>{let tr=element("tr");line.forEach(cell=>tr.append(element("td",cell)));tb.append(tr);});
}
function showResult(r){
  $("results").hidden=false;
  $("testTitle").textContent=r.run+" · epoch "+r.epoch+" · independent test";
  $("testNote").textContent=r.recordings+" real recordings per mode. "+r.method;
  const rows=[["FIR/IIR combined",r.fir_iir], ...["FIR","IIR","unfiltered"].map(m=>[m,r.by_mode[m]])];
  table("scores",["Mode","Accuracy","Macro F1","Square recall","Triangle recall"],
    rows.map(([mode,z])=>[mode,percent(z.accuracy),percent(z.macro_f1),percent(z.per_class.square.recall),percent(z.per_class.triangle.recall)]));
  table("matrix",["Actual ↓ / Predicted →",...r.classes],
    r.fir_iir.confusion_matrix.map((row,i)=>[r.classes[i],...row]));
  $("outputs").textContent="Saved predictions: "+r.predictions_file;
}
async function statusPoll(){
  try{
    const x=await (await fetch("/status")).json();
    if(x.state==="idle")return;
    busy=x.state==="running"; $("test").disabled=busy;
    $("status").className=x.state==="error"?"err":"";
    $("status").textContent=(x.run?x.run+" · epoch "+x.epoch+" · ":"")+(x.message||"");
    if(x.state==="done"&&state!=="done")showResult(x.result);
    state=x.state;
  }catch(e){if(busy)$("status").textContent="Waiting for local viewer…";}
}
$("test").onclick=async()=>{
  if(!selected||busy)return;
  busy=true; $("test").disabled=true;
  $("status").className=""; $("status").textContent="Starting the test…";
  try{
    const res=await fetch("/test",{method:"POST",headers:{"Content-Type":"application/json","X-Viewer-Token":token},
                                body:JSON.stringify({run:selected.id,epoch})});
    if(!res.ok)throw Error((await res.json()).message);
    state="running";
  }catch(e){busy=false;$("test").disabled=false;$("status").className="err";$("status").textContent=e.message;}
};
(async()=>{
  try{
    const data=await (await fetch("/runs")).json();runs=data.runs;
    $("folder").textContent=runs.length+" completed runs · "+data.folder;
    runs.forEach(r=>{$("model").add(new Option(r.id,r.id));});
    choose(runs[0],runs[0].epoch);
    await statusPoll();setInterval(statusPoll,750);
  }catch(e){$("folder").textContent="Could not load sweep: "+e.message;}
})();
</script></body></html>"""
def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs",type=Path,required=True,help="completed sweep output folder")
    p.add_argument("--dataset",type=Path,default=ROOT/".build/trainingData_OAS_v2/dataset.npz")
    p.add_argument("--data",type=Path,default=ROOT/"TestData/raw",help="independent raw capture folders")
    p.add_argument("--calibration",type=Path,help="override the repo's default with the exact training calibration")
    p.add_argument("--test-jobs",type=int,default=min(8,os.cpu_count() or 1))
    p.add_argument("--port",type=int,default=0,help="local browser port; default picks a free port")
    p.add_argument("--no-browser",action="store_true",help="print URL but don't open the browser")
    p.add_argument("--test",nargs=2,metavar=("RUN","EPOCH"),help="test one finished run's exact epoch without the GUI")
    a=p.parse_args()
    for key in ("runs","data","dataset","calibration"):
        value=getattr(a,key)
        if value is not None:
            setattr(a,key,value.expanduser().resolve())
    if not a.runs.is_dir() or not 1<=a.test_jobs<=32 or not 0<=a.port<=65535:
        p.error("Use an existing --runs directory, 1–32 test jobs, and a valid port.")
    try:
        if a.test:
            print("RESULT_FILE="+str(evaluate(a,a.test[0],int(a.test[1]))),flush=True)
        else:
            if not scan(a.runs):
                raise ValueError(f"No completed sweep runs with saved epochs in {a.runs}.")
            serve(a)
    except KeyboardInterrupt:
        return
    except Exception as exc:
        p.exit(1,f"{type(exc).__name__}: {exc}\n")

if __name__=="__main__":
    main()
