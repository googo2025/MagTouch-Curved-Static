'use strict';
const el=id=>document.getElementById(id);
const colors=['#047971','#347ac4','#df8a28','#c64536','#8c2670'];
const areas=['lower_sidewall','middle_sidewall','seam_sidewall','seam_cap','cap_interior','all'];
const labels=[['Lower wall','Mid wall','Wall seam','Cap seam','Cap','Total'],['下段柱侧','中段柱侧','接缝柱侧','接缝球帽侧','球帽内部','合计']];
let zh=0, active=0;
const words=Array.from(document.querySelectorAll('[data-zh]'));
words.forEach(e=>e.dataset.en=e.textContent);
const fmt=(v,n=3)=>v==null?'—':v.toFixed(n);
el('key').innerHTML=colors.map((c,i)=>'<span><i style="background:'+c+'"></i>'+['<0.25','0.25–0.5','0.5–1','1–2','≥2 mm'][i]+'</span>').join('');
function draw(){
 const mode=el('mode').value, k=+el('load').value;
 const data=study[mode][k], pos=study.sites, tab=data.table;
 const x=a=>51+490*a/360, y=t=>349-t*2.45;
 let s='';
 for(const u of [0,90,180,270,360]){
   s+='<path class="grid" d="M'+x(u)+' 24 V349"/><text text-anchor="middle" x="'+x(u)+'" y="374">'+u+'°</text>';
 }
 for(const t of [0,25,50,75,100,125]){
   s+='<path class="grid" '+(t===100?'style="stroke:#204854" stroke-dasharray="6 5"':'')+' d="M51 '+y(t)+' H541"/><text text-anchor="end" x="40" y="'+(y(t)+4)+'">'+t+'</text>';
 }
 s+='<text x="12" y="20">mm</text>';
 pos.forEach(([a,t],i)=>{
   const v=data.points[i][0], j=[.25,.5,1,2].filter(z=>v>=z).length;
   s+='<circle class="spot" tabindex="0" role="button" aria-label="'+(i+1)+' · '+fmt(v)+' mm" data-id="'+i+'" cx="'+x(a)+'" cy="'+y(t)+'" r="5.5" fill="'+(v==null?'#777':colors[j])+'"/>';
 });
 el('map').innerHTML=s;
 const row=i=>{
   const v=tab[i];
   return '<tr><td>'+labels[zh][i]+'</td><td>'+v[0]+' / '+v[1]+'</td><td>'+fmt(v[2])+'</td><td>'+fmt(v[3])+'</td><td>'+fmt(v[4]*1000,2)+'</td></tr>';
 };
 el('areas').innerHTML=areas.slice(0,5).map((a,i)=>row(i)).join('');
 el('overall').innerHTML=row(5);
 el('note').textContent=(zh?'检出且误差小于 2 mm 的窗口占比为 ':'Detected within 2 mm in ')+tab[5][5]+' / '+tab[5][1]+' ('+fmt(tab[5][5]*100/tab[5][1],1)+'%).';
 function display(i){
  active=i;
  const [a,t,reg]=pos[i],[v,h,n]=data.points[i];
  el('detail').textContent=labels[zh][reg]+' · '+fmt(a,1)+'° · '+fmt(t,1)+' mm · '+(zh?'均误 ':'mean ')+fmt(v)+' mm · '+(zh?'压深 MAE ':'depth MAE ')+fmt(h==null?null:h*1000,2)+' µm · '+n+'/'+(mode==='ideal'?1:32);
 }
 el('map').querySelectorAll('.spot').forEach(c=>['mouseenter','click','focus'].forEach(e=>c.addEventListener(e,()=>display(+c.dataset.id))));
 display(active);
}
el('mode').onchange=el('load').onchange=draw;
el('lang').onclick=()=>{
 zh=1-zh;
 document.documentElement.lang=zh?'zh-CN':'en';
 words.forEach(e=>e.textContent=e.dataset[zh?'zh':'en']);
 el('lang').textContent=zh?'English':'中文';
 draw();
};
draw();
