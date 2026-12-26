from pathlib import Path
import json,csv
counts=json.loads(Path('report/counts.json').read_text())
base=json.loads(Path('report/counts_original.json').read_text())
extension={r['model']:r for r in csv.DictReader(open('report/extension/results.csv')) if r['set']=='check' and r['subset']=='all'}
names={'classical':'HOG + SVM','cnn32':'CNN 32','mobile32':'MobileNetV2 0.5','yolo':'YOLOv8n'}
times={r['model']:r for r in csv.DictReader(open('report/timing_v5.csv'))}
test={r['model']:r for r in csv.DictReader(open('report/test_results.csv')) if r['scope']=='pucpr'}
assert names.keys()==times.keys()==test.keys()==counts.keys()
for m in names:
 for path in counts[m]:assert Path('report/demo/'+m+'_'+path).exists()
html="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Parkview | PKLot</title>
<style>
*{box-sizing:border-box}body{background:#0b1720;color:#edf4f6;font:15px system-ui;margin:0 auto;padding:3vw;max-width:1320px}header,.bar,.metrics{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}h1{font-size:clamp(24px,3vw,38px);margin:8px 0 18px;letter-spacing:-1px}small{color:#8dcfc8;font-weight:650;letter-spacing:2px}p{color:#afc5d1;line-height:1.6}select,button{font:inherit;font-weight:600;color:white;background:#1b3342;border:1px solid #345064;border-radius:9px;padding:11px;cursor:pointer;max-width:100%}button.active,button:hover{color:#09212a;background:#57e4ca}nav{display:flex;gap:6px;flex-wrap:wrap}.metrics{margin:18px 0}.metrics div{flex:1;background:#152934;border-radius:12px;padding:14px 18px;color:#afc5d1;min-width:130px}b{display:block;color:white;font-size:26px}img{width:100%;border-radius:10px;display:block}table{width:100%;text-align:right;border-collapse:collapse;white-space:nowrap}td,th{border-bottom:1px solid #2c4554;padding:14px 8px}th{color:#a6c0cf}td:first-child,th:first-child{text-align:left}tr.on{background:#153a41;color:#7af7dd}section{overflow:auto}h2{margin-top:30px}a{color:#65decc}</style>
<header><div><small>PKLOT &nbsp; / &nbsp; COMPUTER VISION</small><h1>Parking occupancy</h1></div><select id=scene aria-label="Choose a camera frame"></select></header>
<div class=bar><nav id=tabs></nav><label id=toggle><input type=checkbox id=expand checked> Extended PUCPR</label><button id=raw>Show original</button></div>
<div class=metrics><div>Available<b id=free style="color:#63e1b6"></b></div><div>Occupied<b id=busy style="color:#ff9989"></b></div><div>Total spaces<b id=total></b></div><div>Predicted occupancy<b id=rate></b></div></div>
<p id=scope></p><img id=photo alt="Selected parking frame"><p>Saved predictions on six sample frames. Green outlines mark available spaces. Red outlines mark occupied spaces. Use Start_Classic.cmd to analyze a new frame from a supported camera.</p>
<h2>Additional spaces &middot; Visual review</h2>
<p>15 separate cropped frames cover 28 of the 202 new spaces in full. Three unclear observations are excluded. The references come from an AI visual review and need human verification. The far rows and curb are outside these test crops.</p>
<section><table><thead><tr><th>Method</th><th>Agreement</th><th>Correct / reviewed</th><th>False vacancies</th><th>False occupied</th></tr></thead><tbody id=addedRows></tbody></table></section>
<p><a href="PUCPR_Review.html">Explore errors on each frame (Arabic)</a> &nbsp; / &nbsp; <a href="report/extension/id_map.jpg">Numbered map</a> &nbsp; / &nbsp; <a href="report/extension/results.csv">Scores by zone</a></p>
<h2>Original PUCPR map &middot; 100 spaces</h2><p>Only the original layouts are used in the timing table. 1,500 spaces across 15 frames from three held-out days. A false vacancy means an occupied space was reported as available. Timing uses all six demo frames on the same CPU.</p>
<section><table><thead><tr><th>Method</th><th>Accuracy</th><th>F1</th><th>False vacancies</th><th>Mean ms / frame</th><th>FPS</th></tr></thead><tbody id=rows></tbody></table></section>
<p><a href="report/cnn_errors/index.html">CNN errors</a> &nbsp; / &nbsp; <a href="report/test_results.csv">Test results</a> &nbsp; / &nbsp; <a href="report/test_predictions.csv">Per-space predictions</a> &nbsp; / &nbsp; <a href="report/visual_review.csv">Separate validation review</a></p>
<script>
const [labels,counts,results,times,base,additional]=DATA;
const el=id=>document.getElementById(id),scene=el('scene');
let key='cnn32',original=false;
for(const n of Object.keys(counts.cnn32).sort()){scene.add(new Option(n.slice(0,-4).replaceAll('_',' ').toUpperCase(),n))}
scene.selectedIndex=2;
const pct=v=>(Number(v)*100).toFixed(2)+'%';
for(const [m,title] of Object.entries(labels)){
 const b=document.createElement('button');b.textContent=title;b.id='btn'+m;b.onclick=()=>{key=m;original=false;refresh()};el('tabs').append(b);
 const a=additional[m],ar=el('addedRows').insertRow();ar.id='added'+m;
 for(const x of [title,pct(a.accuracy),a.correct+' / '+a.n,a.FN,a.FP])ar.insertCell().textContent=x;
 const r=results[m],t=times[m],tr=el('rows').insertRow();tr.id='row'+m;
 for(const x of [title,pct(r.accuracy),pct(r.F1),r.FN,t.mean_ms_per_image,t.images_per_second])tr.insertCell().textContent=x;
}
function refresh(){
 const pu=scene.value.startsWith('pucpr_'), old=pu&&!el('expand').checked;
 el('toggle').hidden=!pu;
 const [free,total]=(old?base:counts)[key][scene.value];
 const f=base[key][scene.value][0];
 el('scope').textContent=(pu&&!old)?'Available in original map   '+f+' / 100     •     Available in added rows   '+(free-f)+' / 202.   Check the distant rows, curb and trees visually.':'Original camera map';
 for(const m of Object.keys(labels)){el('btn'+m).classList.toggle('active',m===key);el('added'+m).classList.toggle('on',m===key);el('row'+m).classList.toggle('on',m===key)}
 el('free').textContent=free;el('busy').textContent=total-free;el('total').textContent=total;el('rate').textContent=Math.round(100*(total-free)/total)+'%';
 el('photo').src=(original?'data/own_samples/':'report/demo/'+(old?'base_':'')+key+'_')+scene.value;el('raw').textContent=original?'Show predictions':'Show original';
}
el('expand').onchange=refresh;scene.onchange=refresh;el('raw').onclick=()=>{original=!original;refresh()};refresh()
</script></html>"""
Path('Classic.html').write_text(html.replace('=DATA;','='+json.dumps([names,counts,test,times,base,extension])+';'),encoding='utf8')
