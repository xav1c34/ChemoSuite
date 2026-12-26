const $ = id => document.getElementById(id);
const repo = 'https://github.com/xav1c34/ChemoSuite/blob/main/';
const names = ['FT-ICR MS','Van Krevelen','Kendrick','EEM','PARAFAC','PCA','PLS-DA'];
const modules = [
 ['fticr_core','FT-ICR mass spectrometry','Масс-спектрометрия FT-ICR MS'],
 ['irms_core','Isotope ratio mass spectrometry','Изотопная масс-спектрометрия'],
 ['eem_core','EEM fluorescence and UV–Vis absorption','Флуоресценция EEM и УФ-видимое поглощение'],
 ['ftir_core','Fourier transform infrared spectroscopy','ИК-Фурье-спектроскопия'],
 ['raman_core','Raman spectroscopy','Рамановская спектроскопия'],
 ['nmr_core','Nuclear magnetic resonance (¹³C, ¹H)','ЯМР-спектроскопия (¹³C, ¹H)'],
 ['thermal_core','Pyrolysis and thermogravimetry','Пиролиз и термогравиметрия'],
 ['sec_core','Size-exclusion chromatography','Эксклюзионная хроматография'],
 ['ic_core','Ion chromatography','Ионная хроматография'],
 ['elemental_core','Elemental analysis (CHNS-O)','Элементный анализ (CHNS-O)'],
 ['chemo_ml','Multiblock chemometrics and machine learning','Многоблочная хемометрика и машинное обучение']
];
let ru = new URLSearchParams(location.search).get('lang')==='ru', index=0, d, rows;
const t=(en,rus)=>ru?rus:en;
const labels=[...document.querySelectorAll('[data-ru]')];
labels.forEach(el=>el.dataset.en=el.textContent);
const dataReady=fetch('figures.json').then(r=>r.json()).then(data=>{d=data;drawSurface()}).catch(fail);
function fail(){
 $('error').textContent=t('Could not load figures. Reload the page or open the source data.','Не удалось загрузить графики. Обновите страницу или откройте исходные данные.');
}
function drawSurface(){
 const peak=Math.max(...d.surface.flat());
 let art='';
 for(let j=d.ex.length-1;j>=0;j--){
   const f=j/(d.ex.length-1), x=28+123*f, y=271-101*f;
   const path=d.surface.map((row,i)=>[x+i*370/(d.em.length-1),y-149*row[j]/peak].map(v=>v.toFixed(1)).join(',')).join(' ');
   art+='<polygon points="'+x+','+y+' '+path+' '+(x+370)+','+y+'" fill="hsl('+(182+9*f)+' 45% '+(29+65*f)+'%)" stroke="#146865" stroke-width=".8"/>';
   art+='<polyline points="'+path+'" stroke="#12615f" fill="none" stroke-width="1.2"/>';
 }
 art+='<g font-family="monospace" font-size="12" fill="#43626b">';
 for(let k=0;k<5;k++)art+='<text x="'+(28+92.5*k)+'" y="289" text-anchor="middle">'+(280+80*k)+'</text>';
 $('ridges').innerHTML=art+'<text x="213" y="307" text-anchor="middle">'+t('Emission (nm)','Эмиссия (нм)')+'</text><text x="471" y="239" text-anchor="middle" transform="rotate(-39 471 239)">Ex 240–450 '+t('nm','нм')+'</text></g>';
}
function language(value){
 ru=value;
 document.documentElement.lang=ru?'ru':'en';
 document.title='ChemoSuite — '+t('Multimodal chemometrics','Мультимодальная хемометрика');
 labels.forEach(el=>el.textContent=el.dataset[document.documentElement.lang]);
 $('en').setAttribute('aria-pressed',!ru);$('ru').setAttribute('aria-pressed',ru);
 $('manual').href=repo+t('README.md','README_RU.md');
 $('list').innerHTML=modules.map(([file,en,r],i)=>'<a href="'+repo+'modules/'+file+'.py"><span>'+String(i+1).padStart(2,'0')+'</span>'+t(en,r)+'</a>').join('');
 $('tabs').setAttribute('aria-label',t('Figures','Графики'));
 if(d)drawSurface();
}
function plot(){
 if(!d||!window.Plotly)return;
 $('error').textContent='';
 const i=index, teal='#006963', blue='#21568a', orange='#b24a1f';
 [...$('tabs').children].forEach((el,k)=>el.setAttribute('aria-pressed',k===i));
 $('source').href=repo+'demo_data/'+(i<3?'fticr_ms/sample_A_full.csv':i===3?'eem/Baikal_Control_01_eem.csv':i===4?'eem/':'multimodal_ml/chemo_unified_multimodal.csv');
 $('kind').textContent='0'+(i+1)+' / '+(i<3?t('Experimental','Эксперимент'):t('Simulated','Модельные данные'));
 $('title').textContent=[
 t('Mass spectrum','Масс-спектр'),t('Van Krevelen diagram','Диаграмма Ван-Кревелена'),t('Kendrick mass defect','Дефект массы по Кендрику'),
 t('Fluorescence map','Карта флуоресценции'),t('Emission profiles','Профили эмиссии'),t('Principal components','Главные компоненты'),t('Class separation','Разделение классов')][i];
 $('desc').textContent=[
 t('The experimental file sample_A_full.csv contains 5,700 peaks from m/z 179.07 to 995.25. Intensity is expressed relative to the strongest peak.','В файле sample_A_full.csv содержится 5 700 пиков в диапазоне m/z 179,07–995,25. За 100 % принята интенсивность самого сильного пика.'),
 t('ChemoSuite assigned '+d.oc.length+' candidate formulas to the 300 most intense peaks at a tolerance of 2 ppm. Atomic ratios describe composition but cannot distinguish isomers.','Для 300 самых интенсивных пиков при допуске 2 ppm подобрано формул: '+d.oc.length+'. Атомные отношения характеризуют состав, но не позволяют различить изомеры.'),
 t('Masses are rescaled using CH₂ as the repeating unit. Horizontal series can indicate peaks separated by one or more CH₂ units.','Массы пересчитаны относительно звена CH₂. Горизонтальные ряды могут указывать на различия в одно или несколько звеньев CH₂.'),
 t('The Baikal_Control_01 matrix shows fluorescence intensity in arbitrary units for each excitation and emission wavelength pair.','Матрица Baikal_Control_01 показывает интенсивность флуоресценции в условных единицах для каждой пары длин волн возбуждения и эмиссии.'),
 t('A two-component PARAFAC model was fitted to 12 simulated matrices. Each emission profile is normalized to its own maximum.','Модель PARAFAC с двумя компонентами построена по 12 модельным матрицам. Каждый профиль эмиссии нормирован на собственный максимум.'),
 t('Three principal components summarize 12 samples. Only complete, standardized features were used. Class labels were excluded from the fit.','Три главные компоненты описывают 12 образцов. В расчёт вошли стандартизованные признаки без пропусков. Метки классов исключены.'),
 t('PLS-DA uses class labels and complete standardized features for 12 samples. The groups differ by design. These training scores do not estimate accuracy on field samples.','Для 12 образцов использованы метки классов и полные стандартизованные признаки. Различия заданы при генерации. Проекции обучающей выборки не оценивают точность на реальных пробах.')][i];
 $('hint').textContent=i>=5?t('Drag to rotate. Select a group in the legend to hide it.','Вращайте график перетаскиванием. Нажмите на группу в легенде, чтобы скрыть её.'):t('Drag over a region to zoom. Hover or tap to inspect values.','Выделите область для увеличения. Наведите курсор или коснитесь графика, чтобы увидеть значения.');
 const axis=text=>({title:{text,standoff:10},automargin:true,gridcolor:'#e4ebeb',zerolinecolor:'#aac0bf',linecolor:'#92a9ad',ticks:'outside',ticklen:4});
 let traces=[],x,y;
 const layout={margin:{t:16,r:18,b:52,l:58},font:{family:'Arial, sans-serif',color:'#254552',size:12},legend:{orientation:'h',y:1.04,x:0},hoverlabel:{font:{family:'Arial'}},showlegend:i>=4};
 const table=(headers,...cols)=>{rows=[headers,...cols[0].map((_,k)=>cols.map(c=>c[k]))]};
 if(i===0){
   x='m/z';y=t('Relative intensity, %','Отн. интенсивность, %');
   traces=[{type:'scattergl',mode:'lines',x:d.mass.flatMap(m=>[m,m,null]),y:d.intensity.flatMap(v=>[0,v,null]),line:{width:1,color:teal},hovertemplate:'m/z %{x:.5f}<br>%{y:.2f}%<extra></extra>'}];
   table(['mz','relative_intensity_percent'],d.mass,d.intensity);
 }else if(i===1){
   x='O/C';y='H/C';
   traces=[{type:'scatter',mode:'markers',x:d.oc,y:d.hc,text:d.formula,customdata:d.error,marker:{size:7,color:teal,opacity:.75},hovertemplate:'%{text}<br>O/C %{x:.3f} · H/C %{y:.3f}<br>%{customdata:.3f} ppm<extra></extra>'}];
   table(['formula','O/C','H/C','error_ppm'],d.formula,d.oc,d.hc,d.error);
 }else if(i===2){
   x=t('Nominal Kendrick mass','Номинальная масса Кендрика');y='KMD (CH₂)';
   traces=[{type:'scattergl',mode:'markers',x:d.nominal,y:d.kmd,marker:{size:4,color:blue,opacity:.6},hovertemplate:'NKM %{x}<br>KMD %{y:.5f}<extra></extra>'}];
   table(['mz','NKM','KMD'],d.mass,d.nominal,d.kmd);
 }else if(i===3){
   x=t('Excitation, nm','Возбуждение, нм');y=t('Emission, nm','Эмиссия, нм');
   traces=[{type:'contour',x:d.ex,y:d.em,z:d.z,colorscale:'Viridis',contours:{showlines:false},colorbar:{thickness:12,len:.9},hovertemplate:'Ex %{x} nm · Em %{y} nm<br>%{z:.1f}<extra></extra>'}];
   rows=[['Em_nm/Ex_nm',...d.ex],...d.em.map((v,k)=>[v,...d.z[k]])];
 }else if(i===4){
   x=t('Emission, nm','Эмиссия, нм');y=t('Normalized loading','Нормированная нагрузка');
   traces=d.profiles.map((v,k)=>({type:'scatter',mode:'lines',name:'C'+(k+1),x:d.wavelengths,y:v,line:{color:k?orange:teal,width:2.5,dash:k?'dash':'solid'}}));
   table(['Em_nm','C1','C2'],d.wavelengths,...d.profiles);
 }else{
   const coords=i===5?d.pca:d.pls;
   const dims=coords.map((_,k)=>i===5?'PC'+(k+1)+' ('+d.variance[k].toFixed(1)+'%)':'LV'+(k+1));
   traces=[0,1].map(g=>{
     const select=arr=>arr.filter((_,k)=>d.groups[k]===g);
     return {type:'scatter3d',mode:'markers',name:g?t('Sludge lignin','Шлам-лигнин'):t('Control','Контроль'),x:select(coords[0]),y:select(coords[1]),z:select(coords[2]),text:select(d.ids),marker:{color:g?orange:teal,size:6,symbol:g?'diamond':'circle'},hovertemplate:'%{text}<br>%{x:.2f}, %{y:.2f}, %{z:.2f}<extra></extra>'};
   });
   layout.scene={xaxis:{title:{text:dims[0]}},yaxis:{title:{text:dims[1]}},zaxis:{title:{text:dims[2]}}};
   layout.margin={l:0,r:0,b:0,t:30};
   table(['sample','class',...dims],d.ids,d.groups,...coords);
 }
 if(x){layout.xaxis=axis(x);layout.yaxis=axis(y)}
 $('chart').setAttribute('aria-label',$('title').textContent);
 Plotly.newPlot('chart',traces,layout,{responsive:true,displayModeBar:false,scrollZoom:false}).catch(fail);
}
names.forEach((name,k)=>{
 const b=document.createElement('button');b.textContent=name;
 b.onclick=()=>{index=k;plot()};$('tabs').append(b);
});
for(const id of ['en','ru'])$(id).onclick=()=>{
 language(id==='ru');history.replaceState(null,'','?lang='+id+location.hash);plot();
};
$('reset').onclick=plot;
$('save').onclick=()=>Plotly.downloadImage('chart',{format:'png',filename:'ChemoSuite-'+names[index],scale:2});
$('csv').onclick=()=>{
 if(!rows)return;
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\n')],{type:'text/csv'}));
 a.download='ChemoSuite-'+names[index]+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
language(ru);
document.addEventListener('DOMContentLoaded',async()=>{await dataReady;if(window.Plotly)plot();else fail()});
