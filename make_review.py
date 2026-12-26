"""Build a standalone Arabic review page with the original JPEGs embedded."""
import base64
import csv
import json
from pathlib import Path

root = Path("report/extension")
layout = json.loads(Path("slots/pucpr_extended.json").read_text())["slots"]
models = dict(cnn32="CNN 32", mobile32="MobileNetV2 0.5", classical="HOG + SVM", yolo="YOLOv8n")
photos = {}
data = {}
for r in csv.DictReader((root / "predictions.csv").open()):
    name = r["file"]
    if name not in photos:
        folder = root / "frames" if r["set"] == "check" else Path("data/own_samples")
        photos[name] = "data:image/jpeg;base64," + base64.b64encode((folder / name).read_bytes()).decode("ascii")
    data.setdefault(r["set"], {}).setdefault(name, []).append(
        [int(r["id"]), None if not r["occupied"] else int(r["occupied"])] + [int(r[m]) for m in models])
zones = {s["id"]: [s["zone"],s["polygon"]] for s in layout if s.get("extension")}
html = """<!DOCTYPE html><html lang="ar" dir="rtl"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>مراجعة الركنات الإضافية | PUCPR</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1250px;padding:24px 4%;background:#0b1927;color:#f0f6fb;font:16px/1.7 Tahoma,Arial,sans-serif}
h1{font-size:clamp(23px,3vw,36px);margin:.2em 0}small{color:#68e1c9;font-weight:700;letter-spacing:2px}p{color:#c4d4e4;margin:.6em 0}h2{font-size:20px;margin:18px 0 6px}
nav,section,header{display:flex;gap:12px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
select,button{border-radius:8px;border:1px solid #44647d;padding:8px;background:#172c40;color:white;font:inherit;max-width:100%;cursor:pointer}button:hover{border-color:#60dfcb}
section{margin:18px 0}section>div{min-width:132px;flex:1;padding:14px 18px;border-radius:12px;background:#162d43;color:#b9d5e8}
b{font-size:26px;display:block;color:white;font-variant-numeric:tabular-nums}
#agree{color:#7aecd4}#miss{color:#ff9486}#false{color:#ffcc66}
figure{margin:16px 0 0;position:relative;direction:ltr}img,svg{width:100%;display:block;border-radius:8px}svg{position:absolute;top:0;left:0;height:100%}polygon{cursor:pointer}polygon:hover{stroke:white;stroke-width:4}
table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;border-bottom:1px solid #284159;padding:8px}th{color:#8edccf}
aside{color:#d9e4ef;background:#142b3d;border-right:4px solid #76ddd0;padding:11px 16px;border-radius:5px;margin:10px 0}label{display:flex;align-items:center;gap:5px}input{accent-color:#64d0b9}
</style>
<header><div><small dir="ltr">PUCPR &nbsp; / &nbsp; SMART PARKING</small>
<h1>مراجعة الركنات الإضافية</h1></div><nav>
<select aria-label="مجموعة الصور" id="split"><option value="check">صور الاختبار المنفصلة</option><option value="design">صور رسم الخريطة</option></select>
<select id="model" dir="ltr" aria-label="الموديل"></select></nav></header>
<p id="scope"></p><p>المرجع هنا مراجعة بصرية بالذكاء الاصطناعي، وتحتاج تأكيدًا بشريًا. لا تتوفر تسميات أصلية من PKLot للركنات المضافة في ملفات الفريق. استُبعدت الحالات غير الواضحة من حساب النسب.</p>
<section>
<div>نسبة الاتفاق<b id="agree" dir="ltr"></b></div>
<div>صحيح من إجمالي المراجَع<b id="right" dir="ltr"></b></div>
<div>مشغولة ظهرت فاضية<b id="miss"></b></div>
<div>فاضية ظهرت مشغولة<b id="false"></b></div>
<div>حالات غير واضحة<b id="skip"></b></div>
</section>
<h2>مكان الخطأ في كل صورة</h2>
<nav><select aria-label="الصورة" dir="ltr" id="frame"></select><button id="next">الصورة التالية</button><label><input type="checkbox" id="only">الأخطاء فقط</label><label><input type="checkbox" id="raw">إخفاء الحدود</label></nav>
<figure><img id="image" alt="صورة الجراج من الداتا الأصلية"><svg id="overlay" xmlns="http://www.w3.org/2000/svg"></svg></figure>
<p><span style="color:#70edc9">● اتفاق</span> &nbsp; <span style="color:#ff928a">● مشغولة ظهرت فاضية</span> &nbsp; <span style="color:#ffd264">● فاضية ظهرت مشغولة</span> &nbsp; <span style="color:#c8c6ff">● مستبعدة</span> &nbsp; اضغط على أي ركنة محددة لمعرفة التفاصيل.</p>
<aside id="inspect" aria-live="polite"></aside>
<h2>النتائج حسب المنطقة في كل صور المجموعة</h2>
<div style="overflow:auto"><table><thead><tr><th>المنطقة</th><th>الحالات</th><th>الاتفاق</th><th>مشغولة ظهرت فاضية</th><th>فاضية ظهرت مشغولة</th><th>مستبعدة</th></tr></thead><tbody id="rows"></tbody></table></div>
<p>الصور المتقاربة زمنيًا تشترك في نفس زاوية التصوير. النسب تخص الموديل والمناطق المختارة فقط. تكرار صورة نفس الركنة لا يعني اختبار ركنة جديدة.</p>
<script>
const [models,data,zones,photos]=DATA;
const el=id=>document.getElementById(id), split=el('split'), model=el('model'), frame=el('frame'), svg=el('overlay');
for(const [m,t] of Object.entries(models))model.add(new Option(t,m));
const pct=(a,b)=>b?(100*a/b).toFixed(2)+'%':'—';
const state=x=>x===null?'غير واضحة':x?'مشغولة':'فاضية';
function kind(row){
 const actual=row[1],pred=row[model.selectedIndex+2];
 return actual===null?3:actual===pred?0:actual===1?1:2;
}
function stats(rows){
 const n=[0,0,0,0];
 for(const r of rows)n[kind(r)]++;
 return [rows.length-n[3],...n];
}
function update(){
 const group=data[split.value], check=split.value==='check';
 el('scope').textContent=check?'١٥ صورة مقصوصة من ثلاثة أيام مختلفة. تظهر ٢٨ ركنة جديدة بالكامل في كل صورة، منها ٢١ على اليسار و٧ في الصف السفلي. باقي الركنات المضافة خارج نطاق هذا الاختبار.':'٣ صور كاملة استُخدمت في رسم الخريطة واختيار طريقة القص. تشمل المراجعة الركنات الـ٢٠٢ المضافة. النسب هنا وصفية، والصورتان الممطرة والغائمة فيهما عدد قليل جدًا من السيارات.';
 const all=Object.values(group).flat(),[total,ok,fn,fp,skip]=stats(all);
 el('agree').textContent=pct(ok,total);el('right').textContent=ok+' / '+total;
 el('miss').textContent=fn;el('false').textContent=fp;el('skip').textContent=skip;
 el('rows').replaceChildren();
 for(const z of new Set(all.map(r=>zones[r[0]][0]))){
  const [n,c,a,b,d]=stats(all.filter(r=>zones[r[0]][0]===z)), tr=el('rows').insertRow();
  for(const v of [z,n,pct(c,n),a,b,d])tr.insertCell().textContent=v;
 }
 frame.replaceChildren();
 const sorted=Object.keys(group).sort((a,b)=>{const errors=k=>stats(group[k]).slice(2,4).reduce((u,v)=>u+v);return errors(b)-errors(a)});
 for(const name of sorted){
  const [n,c]=stats(group[name]);
  frame.add(new Option(name.slice(6,-4).replaceAll('_',' ')+'  ('+(n-c)+')',name));
 }
 draw();
}
function draw(){
 const name=frame.value, check=split.value==='check', slots=data[split.value][name];
 const [n,c,fn,fp,skip]=stats(slots);
 el('inspect').textContent='في الصورة دي اتفق الموديل مع المراجعة في '+c+' من '+n+' حالة. عدد الأخطاء '+(fn+fp)+'، والمستبعد '+skip+'. الصور مرتبة من الأكثر أخطاءً للأقل.';
 el('image').src=photos[name]; svg.replaceChildren();
 svg.setAttribute('viewBox',check?'16 160 1152 432':'0 0 1280 720');
 if(el('raw').checked)return;
 for(const row of slots){
  const status=kind(row), id=row[0], [zone,poly]=zones[id];
  if(el('only').checked&&![1,2].includes(status))continue;
  const p=document.createElementNS(svg.namespaceURI,'polygon'), color=['#00faac','#ff313e','#ffbb00','#bcb8ff'][status];
  p.setAttribute('points',poly.map(pair=>pair.join(',')).join(' '));p.setAttribute('fill',color);
  p.setAttribute('fill-opacity',status===0?'.05':'.24');p.setAttribute('stroke',color);
  p.setAttribute('stroke-width',status===0?'1.6':'3');
  p.onclick=()=>{el('inspect').textContent='الركنة رقم '+id+'  /  '+zone+'  —  المراجعة البصرية حسبت الركنة '+state(row[1])+'، والموديل صنّفها '+state(row[model.selectedIndex+2])+'.'};
  svg.appendChild(p);
 }
}
model.onchange=split.onchange=update;frame.onchange=el('only').onchange=el('raw').onchange=draw;
el('next').onclick=()=>{frame.selectedIndex=(frame.selectedIndex+1)%frame.options.length;draw()};
update();
</script></html>"""
Path("PUCPR_Review.html").write_text(html.replace("=DATA;", "="+json.dumps([models,data,zones,photos],separators=(",",":"))+";"), encoding="utf-8")

