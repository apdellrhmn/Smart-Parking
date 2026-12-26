"""Build Demo.html with all local images, or --preview for a portable 12-frame sample."""
import base64,json,csv,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
report=ROOT/"report/wide"
data=json.loads((report/"scenes.json").read_text())
metrics=list(csv.DictReader((report/"test_results.csv").open()))
preview="--preview" in sys.argv
if preview:
    # Show the six full photos and two distinct camera crops for each camera.
    names=list(data)
    data={k:data[k] for k in [names[i] for i in (5,3,2,4,0,1,48,86,98,152,194,239)]}
    for r in data.values():
        r["src"]="data:image/jpeg;base64,"+base64.b64encode((ROOT/r["src"]).read_bytes()).decode("ascii")
html="""<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Smart Parking | عرض الجراج</title>
<style>
*{box-sizing:border-box}body{background:#081624;color:#f2f6ff;margin:auto;padding:22px 3%;max-width:1340px;font:16px/1.55 Tahoma,Arial,sans-serif}header,nav,section,footer{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}small{font-weight:700;color:#6be7c4;letter-spacing:2px;font-size:12px}h1{font-size:clamp(22px,3vw,34px);margin:0 0 12px}button,select{font:inherit;max-width:100%;border:1px solid #335068;background:#132b41;color:white;border-radius:8px;padding:7px 12px;cursor:pointer}button:hover{border-color:#60e2be}button.on{color:#002f28;background:#65dfc0}
section{margin:14px 0}section div{background:#142a3e;flex:1;min-width:105px;border-radius:12px;color:#bed1df;padding:10px 16px}b{display:block;font-size:25px}
figure{margin:10px 0;position:relative;overflow:hidden;direction:ltr;background:#112438}img{width:100%;display:block}svg{width:100%;height:100%;position:absolute;top:0;left:0}polygon,rect{cursor:pointer}polygon:hover,rect:hover{stroke:white;stroke-width:3;fill-opacity:.25}footer{font-size:14px;justify-content:flex-start;gap:16px}p{color:#c4d6e6}#caption{font-size:15px;min-height:24px;color:#8bf3d3}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:11px;border-bottom:1px solid #284157;text-align:right}th{color:#9dc5d7}a{color:#74e1c8}#wide{flex:1}h2{font-size:22px}#view{justify-content:flex-start}
</style>
<header><div><small dir="ltr">SMART PARKING &nbsp; / &nbsp; PKLOT</small><h1>تحليل الجراج بالكامل</h1></div>
<nav><button id="prev">السابق</button><span id="idx"></span><button id="next">التالي</button></nav></header>
<nav><select id="filter" aria-label="اختيار الكاميرا"><option value="">كل الكاميرات</option><option>PUCPR</option><option>UFPR04</option><option>UFPR05</option></select>
<select id="weather" aria-label="الطقس"><option value="">كل الأجواء</option><option value="sunny">شمس</option><option value="cloudy">غيوم</option><option value="rainy">مطر</option></select>
<select id="wide" dir="ltr" aria-label="الصورة"></select></nav>
<section><div>فاضية<b style="color:#76ec98" id="free"></b></div><div>مشغولة<b style="color:#ff918d" id="busy"></b></div><div>للمراجعة<b style="color:#ffcc6b" id="review"></b></div><div>كل الركنات<b id="total"></b></div><div>المركبات المكتشفة<b style="color:#6ae1ff" id="vehicles"></b></div></section>
<nav id="view"><button class="on">الكل</button><button>المركبات فقط</button><button>الركنات فقط</button><button>الصورة الأصلية</button></nav>
<figure><img id="photo" alt="صورة الجراج"><svg id="overlay" xmlns="http://www.w3.org/2000/svg"></svg></figure>
<footer><span style="color:#7aed8c">● فاضية</span><span style="color:#ff918d">● مشغولة</span><span style="color:#ffd075">● محتاجة مراجعة</span><span style="color:#6ae1ff">● مركبة مكتشفة</span><span style="color:#f6a2eb">● مركبة محتملة بجوار الرصيف</span></footer>
<p id="caption"></p>
<p>الأزرق في عرض الكل يوضّح المركبات اللي ما اتربطتش بركنة مشغولة. المركبات في الممرات وعلى الطريق بتدخل في عدد المركبات المكتشفة فقط. العلامات البنفسجية تقديرات إضافية خارج العدّين. النتائج محفوظة للعرض، وتشغيل البرنامج على صورة جديدة متاح من Start_Demo.cmd بعد فك ضغط المشروع.</p>
<h2>اختبار الركنات الأصلية على ٢٦٧ صورة مقصوصة</h2>
<div style="overflow:auto"><table><thead><tr><th>الكاميرا</th><th>الصور</th><th>الحالات</th><th>صحيح</th><th>للمراجعة</th><th>مشغولة ظهرت فاضية</th><th>فاضية ظهرت مشغولة</th><th>دقة القرارات المحسومة</th></tr></thead><tbody id="rows"></tbody></table></div>
<p>المرجع هو ملفات الداتا اللي جهّزها الفريق. الحالات المعلّمة للمراجعة مستبعدة من دقة القرارات المحسومة. النسب دي ما بتقيسش دقة كشف كل المركبات أو الركنات الإضافية أو أي كاميرا جديدة.</p>
LINKS
<script>
const [scenes,results]=DATA;
const el=k=>document.getElementById(k),select=el('wide'),g=el('overlay');
let mode=0;
const colors={free:'#13e14f',busy:'#ff292e',review:'#ffba13',vehicle:'#00d7ff',curb:'#ea69dd'};
const arabic={free:'فاضية',busy:'مشغولة',review:'للمراجعة'};
function list(){
 let selected=select.value||'ufpr04_sunny_2012-12-07_17-12-25.jpg';
 select.replaceChildren();
 for(const name of Object.keys(scenes))if(name.startsWith(el('filter').value.toLowerCase())&&name.includes(el('weather').value)){
  select.add(new Option(name.replace('.jpg','').replaceAll('_',' '),name));
 }
 if(!select.options.length){el('weather').value='';list();return}
 if([...select.options].some(o=>o.value===selected))select.value=selected;
 draw();
}
function mark(type,attr,kind,title,thin=false){
 const o=document.createElementNS(g.namespaceURI,type);
 for(const [key,v] of Object.entries(attr))o.setAttribute(key,v);
 for(const [k,v] of Object.entries({fill:colors[kind],'fill-opacity':.025,stroke:colors[kind],'stroke-width':thin?1.3:2.5,'stroke-linejoin':'round'}))o.setAttribute(k,v);
 o.onclick=()=>el('caption').textContent=title;
 g.appendChild(o)
}
function draw(){
 const scene=scenes[select.value], slots=scene.slots;
 el('idx').textContent=(select.selectedIndex+1)+' / '+select.options.length;
 for(const s of ['free','busy','review'])el(s).textContent=slots.filter(v=>v.status===s).length;
 el('total').textContent=slots.length;el('vehicles').textContent=scene.boxes.length;
 el('photo').src=scene.src;g.replaceChildren();g.setAttribute('viewBox','0 0 '+scene.size.join(' '));
 el('caption').textContent=(scene.layout.includes('_crop')?'صورة مقصوصة من الاختبار':'صورة كاملة')+' • اضغط على أي تحديد لعرض تفاصيله.';
 if(mode===0||mode===2)for(const s of slots)mark('polygon',{points:s.polygon.map(p=>p.join(',')).join(' ')},s.status,'ركنة رقم '+s.id+' • '+arabic[s.status]+' • '+(s.added?'مضافة':'أصلية'),Math.abs(s.polygon[0][0]-s.polygon[1][0])<43);
 if(mode===0||mode===1)scene.boxes.forEach(([x,y,r,b,c],i)=>{
  if(mode===0&&!scene.outside.includes(i))return;
  mark('rect',{x,y,width:r-x,height:b-y},'vehicle','مركبة مكتشفة • درجة ثقة الكاشف '+Math.round(100*c)+'%',r-x<44);
 });
 if(mode===0)for(const a of scene.curbs)mark('polygon',{points:a.map(p=>p.join(',')).join(' ')},'curb','مركبة محتملة خارج الركنات المعتمدة',true);
}
[...el('view').children].forEach((btn,k)=>btn.onclick=()=>{mode=k;for(const b of el('view').children)b.classList.toggle('on',btn===b);draw()});
function step(delta){select.selectedIndex=(select.selectedIndex+delta+select.options.length)%select.options.length;draw()}
el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);
el('filter').onchange=el('weather').onchange=list;select.onchange=draw;
for(const r of results){
 let tr=el('rows').insertRow();
 for(const v of [r.camera.toUpperCase(),r.frames,r.total,r.correct,r.review,r.false_vacant,r.false_occupied,(r.accuracy_answered*100).toFixed(2)+'%'])tr.insertCell().textContent=v
}
list();
</script></html>"""
links='<p><a href="report/wide/gallery.csv">ملخص الصور</a> &nbsp; / &nbsp; <a href="report/wide/test_by_slot.csv">نتيجة كل ركنة</a> &nbsp; / &nbsp; <a href="Classic.html">مقارنة الموديلات الأصلية</a></p>'
dest=Path(sys.argv[sys.argv.index('--preview')+1]) if preview else ROOT/"Demo.html"
dest.write_text(html.replace('LINKS','' if preview else links).replace('=DATA;', '='+json.dumps([data,metrics],separators=(',',':'))+';'),encoding='utf8')

