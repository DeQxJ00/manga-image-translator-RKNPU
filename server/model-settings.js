const storageKey='manga-translator-settings'
const controls={
 textDetector:['文字检测',{default:'Default · DBNet / ResNet-34',ctd:'CTD',paddle:'PaddleOCR',craft:'CRAFT',none:'None · 关闭检测'}],
 detectionResolution:['检测长边',['1536','1024','2048','2560']],
 ocrEngine:['文字识别',{'48px':'48px','32px':'32px','48px_ctc':'48px CTC'}],
 srModel:['图像放大',srNames],
 inpainter:['图像修复',{lama_large:'LaMa Large',lama_mpe:'LaMa MPE',default:'Default · AOT',sd:'Stable Diffusion',none:'None · 填白',original:'Original · 保留原图'}],
 inpaintingSize:['修复长边',['2048','516','1024','2560']],
 sdSteps:['SD 去噪步数',{'6':'6 步','50':'50 步（较慢）'}],
}
function localOptions(){return JSON.parse(localStorage.getItem(storageKey)||'{}')}
function saveChoices(){
 const options=localOptions()
 for(const key of Object.keys(controls))options[key]=$(key).value
 options.srRestore=$('srRestore').checked
 localStorage.setItem(storageKey,JSON.stringify(options))
}
function refresh(){
 const sd=$('inpainter').value==='sd'
 $('sdSteps').parentElement.hidden=!sd
 $('inpaintingSize').parentElement.hidden=sd
 $('srRestore').parentElement.hidden=$('srModel').value==='off'
 $('detectionResolution').disabled=$('textDetector').value==='none'
 const selected=new Set([
  {default:'default',paddle:'paddle',ctd:'ctd',craft:'craft'}[$('textDetector').value],
  {'48px':'ocr48','32px':'ocr32','48px_ctc':'ctc'}[$('ocrEngine').value],
  {default:'aot',lama_large:'balanced256',lama_mpe:'packed256'}[$('inpainter').value],
  'upscale/'+({waifu2x:'cunet',esrgan:'sr'}[$('srModel').value]||$('srModel').value)
 ])
 if($('ocrEngine').value!=='48px_ctc')selected.add('decoder')
 for(const row of document.querySelectorAll('.mode')){
  const id=row.querySelector('input').name
  row.querySelector('em').hidden=!(selected.has(id)||(sd&&id.startsWith('sd/')))
 }
}
function modelPage(){
 document.title='模型选择与设置 · Rock 5B'
 main.innerHTML='<h1>模型选择与设置</h1><p>模型选择与本浏览器的翻译主页同步。Suwayomi 的模型选择在 <a href="/settings/api">Suwayomi API</a> 中单独保存。<a class="on" href="/settings/guide">查看效果与耗时 →</a></p>'+
 '<section><h2>翻译流程</h2><div class="grid" id="choices"></div><label hidden><input type="checkbox" id="srRestore"> 翻译后恢复原尺寸</label></section>'+
 '<section><h2>执行设备与 NPU 工作模式</h2><p><strong>NPU 核心模式按模型共享。</strong>保存后，网页翻译、原版 API 和 Suwayomi（/translate、/upscale）后续使用该模型的任务都会采用新模式。</p><p>融合用三个核心执行一次推理，并行将独立任务分给不同核心。任务较少时可能只用一个或两个核心。灰色选项不可用。</p><div id="modes"></div><small>CPU 负责预处理、动态解码、合并、蒙版和排版。当前流程未使用 GPU。</small></section>'+
 '<div class="row actions"><button class="primary" id="save">保存设置</button><button id="reset">恢复推荐核心模式</button><a href="/">返回翻译</a></div>'
 const options=localOptions()
 for(const [key,[title,choices]] of Object.entries(controls)){
  const label=document.createElement('label'),select=document.createElement('select')
  label.textContent=title
  select.id=key
  const pairs=Array.isArray(choices)?choices.map(v=>[v,v+' px']):Object.entries(choices)
  for(const [value,name] of pairs){
   const opt=new Option(name,value)
   opt.disabled=(key==='srModel'&&value!=='off'&&!data.upscalers.includes(value))||
    (['textDetector','inpainter'].includes(key)&&!['default','none','original'].includes(value)&&!data.available.includes(value))
   if(opt.disabled)opt.textContent+=' · 缺模型'
   select.add(opt)
  }
  const chosen=[...select.options].find(o=>o.value===options[key]&&!o.disabled)||[...select.options].find(o=>!o.disabled)
  select.value=chosen.value
  select.onchange=refresh
  label.append(select)
  $('choices').append(label)
 }
 $('srRestore').checked=!!options.srRestore
 const notes={paddle:'融合曾导致 NPU 挂起，已禁用。',decoder:'32px 和 48px 共用投影设置。','sd/clip':'单页最多两个独立提示。','sd/sdenc':'CPU 使用 ncnn，失败时回退至 NPU 融合。','sd/sddec':'CPU 使用 ncnn，失败时回退至 NPU 融合。'}
 for(const [key,[name,stage,allowed,rec]] of Object.entries(data.specs)){
  const row=document.createElement('div')
  row.className='mode'
  const tip=notes[key]||(!allowed.includes('parallel')?'单页流程不支持三核并行。':'')
  row.innerHTML='<div>'+stage+' · <b>'+name+'</b> <em hidden>已选</em><small>'+tip+'</small></div><div>'+
    Object.entries(mnames).filter(([v])=>v!=="cpu"||allowed.includes(v)).map(([v,n])=>'<label><input type="radio" name="'+key+'" value="'+v+'" '+(allowed.includes(v)?'':'disabled ')+(data.modes[key]===v?'checked':'')+'>'+n+' </label>').join('')+
    '<small>推荐 '+mnames[rec]+'</small></div>'
  $('modes').append(row)
 }
 refresh()
 $('save').onclick=()=>save()
 $('reset').onclick=()=>{
  for(const [key,s] of Object.entries(data.specs))document.querySelector('input[name="'+key+'"][value="'+s[3]+'"]').checked=true
  msg('已选推荐核心模式，保存后生效。')
 }
}
api().then(d=>{data=d;Object.assign(providers,d.labels);models?modelPage():translation()}).catch(e=>msg(e.message))
