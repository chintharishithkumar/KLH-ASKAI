const $=s=>document.querySelector(s);
const form=$('#ask-form'), input=$('#question'), send=$('#send'), messages=$('#messages'), scroll=$('#chat-scroll'), welcome=$('#welcome'), sourceList=$('#sources'), evidence=$('.evidence');
let busy=false, currentController=null, sequence=0, activeProvider='groq', lastHealth=null;
function make(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function down(){scroll.scrollTop=scroll.scrollHeight;}
function setBusy(v){busy=v;send.disabled=v;input.disabled=v;$('#new-chat').disabled=v;document.querySelectorAll('[data-question],[data-provider]').forEach(e=>e.disabled=v);}
function syncProviderUI(){const sw=document.querySelector('.provider-switch');const ollamaEnabled=lastHealth?lastHealth.ollama_enabled!==false:true;if(sw){sw.hidden=!ollamaEnabled;}if(!ollamaEnabled&&activeProvider==='ollama')activeProvider='groq';document.querySelectorAll('[data-provider]').forEach(btn=>{const on=btn.dataset.provider===activeProvider;btn.classList.toggle('active',on);btn.setAttribute('aria-pressed',String(on));});if(lastHealth)updateHealthPill(lastHealth);}
function updateHealthPill(h){const status=$('#health'),label=$('#health-text');$('#page-count').textContent=h.pages;$('#chunk-count').textContent=h.chunks;const rMode=h.retrieval_mode||(h.semantic_enabled?'Hybrid (BM25 + embeddings)':'BM25');if(activeProvider==='groq'){const ok=Boolean(h.groq_configured);status.className='status '+(ok?'ready':'offline');label.textContent=ok?'Groq ready':'Groq key missing';status.title=ok?'Provider: Groq ('+h.groq_model+', reasoning: '+h.groq_reasoning_effort+') | Retrieval: '+rMode:'Set GROQ_API_KEY on the server'+(h.ollama_enabled===false?'':' or switch to Offline (Ollama)');}else{status.className='status '+(h.chat_ready?'ready':'offline');label.textContent=h.chat_ready?(h.embedding_ready?'Ollama ready':'Keyword search ready'):(h.ollama?'Pull chat model':'Ollama offline');status.title=h.chat_ready?'Provider: Ollama ('+h.model+') | Retrieval: '+rMode:'Open Ollama and run ollama pull '+h.model;}}
let lastHealthOk=true;
async function health(init=false){const status=$('#health'),label=$('#health-text');try{const r=await fetch('/api/health');const h=await r.json();lastHealth=h;if(init&&h.default_provider)activeProvider=h.default_provider;lastHealthOk=activeProvider==='groq'?Boolean(h.groq_configured):Boolean(h.chat_ready);syncProviderUI();}catch(e){lastHealthOk=false;status.className='status offline';label.textContent='Server unavailable';}}
document.querySelectorAll('[data-provider]').forEach(btn=>btn.addEventListener('click',()=>{if(busy)return;activeProvider=btn.dataset.provider;lastHealthOk=lastHealth?(activeProvider==='groq'?Boolean(lastHealth.groq_configured):Boolean(lastHealth.chat_ready)):false;syncProviderUI();}));
$('#health').addEventListener('click',()=>health(false));health(true);
function showSources(list,caption='Cited passages'){sourceList.replaceChildren();sourceList.append(make('div','nav-label',caption));if(!list.length){sourceList.append(make('p','empty-sources','No supporting citations were returned.'));return;}
for(const source of list){const card=make('article','source-card');card.id='source-'+source.id;card.append(make('span','source-id',source.id+' · p. '+source.printed_page),make('strong','',source.section),make('small','', 'Printed page '+source.printed_page+' · PDF viewer page '+source.pdf_page));
const details=make('details');details.append(make('summary','','Read retrieved text'),make('pre','',source.text));card.append(details);const link=make('a','','Open exact PDF page ↗');link.href='/document#page='+source.pdf_page;link.target='_blank';link.rel='noopener';card.append(link);sourceList.append(card);}}
function focusSource(id,list){showSources(list);evidence.classList.add('open');const card=document.getElementById('source-'+id);if(card){card.classList.add('highlight');card.querySelector('details').open=true;card.scrollIntoView({behavior:'smooth',block:'nearest'});}}
function responseHead(){const r=make('article','response');const h=make('div','response-head');h.append(make('span','response-mark','✦'),make('span','','KLH AskAI'));r.append(h);return r;}
function renderResponse(r,result){if(result.status==='not_found'){r.append(make('p','response-status','This information is not available in the provided KLH academic regulations.'));showSources([]);}
else if(result.status==='needs_review'){r.append(make('p','response-status','I could not produce a citation-checked answer. Review the retrieved passages or try rephrasing the question.'));showSources(result.retrieved,'Retrieved passages');}
else {const claims=make('div','claims');for(const i of result.items){const p=make('p','claim',i.claim);for(const id of i.source_ids){const s=result.sources.find(x=>x.id===id);if(!s)continue;const b=make('button','cite','p. '+s.printed_page);b.type='button';b.title=s.section+' ('+id+')';b.onclick=()=>focusSource(id,result.sources);p.append(b);}claims.append(p);}r.append(claims);showSources(result.sources);if(result.status==='partial')r.append(make('p','response-status','Some parts of the question are not available in the retrieved document evidence.'));}
const meta=make('div','response-meta');
const providerName=result.provider==='groq'?'Groq':'Ollama';
meta.append(make('span','provider-badge '+ (result.provider==='groq'?'online':'offline'),providerName+' · '+result.model));
meta.append(make('span','',result.mode));
const t=result.timings||{};
const retMs=result.retrieval_ms??t.retrieval_ms??0;
const genMs=result.generation_ms??t.generation_ms??0;
const totMs=result.elapsed_ms??t.total_ms??(retMs+genMs);
const fmt=ms=>ms<1000?Math.round(ms)+'ms':(ms/1000).toFixed(2)+'s';
const timing=make('span','timing-badge','Retrieval '+fmt(retMs)+' · Generation '+fmt(genMs)+' · Total '+fmt(totMs));
const detailsParts=[];
if(t.bm25_ms!==undefined)detailsParts.push('BM25: '+t.bm25_ms+'ms');
if(t.embedding_ms!==undefined)detailsParts.push('Query embed: '+t.embedding_ms+'ms'+(t.query_cache_hit?' (cached)':''));
if(t.load_ms)detailsParts.push('Model load: '+fmt(t.load_ms));
if(t.prompt_eval_ms)detailsParts.push('Prompt: '+t.prompt_tokens+' tok in '+fmt(t.prompt_eval_ms));
else if(t.prompt_tokens)detailsParts.push('Prompt: '+t.prompt_tokens+' tok');
if(t.eval_ms)detailsParts.push('Output: '+t.eval_tokens+' tok in '+fmt(t.eval_ms));
if(t.reasoning_tokens)detailsParts.push('Reasoning: '+t.reasoning_tokens+' tok');
if(t.context_chars)detailsParts.push('Context: '+t.context_chars+' chars');
if(detailsParts.length)timing.title=detailsParts.join(' | ');
meta.append(timing);
const view=make('button','details-btn','View retrieval');view.onclick=()=>{showSources(result.retrieved,'Retrieved passages');evidence.classList.add('open');};meta.append(view);
if(result.items.length){const copy=make('button','copy-btn','Copy answer');copy.onclick=async()=>{const text=result.items.map(i=>i.claim+' ('+i.source_ids.map(id=>{const s=result.sources.find(x=>x.id===id);return s?s.section+', p. '+s.printed_page:id;}).join('; ')+')').join('\n');try{await navigator.clipboard.writeText(text);copy.textContent='Copied';}catch{copy.textContent='Copy unavailable';}};meta.append(copy);}r.append(meta);if(result.warning)r.append(make('p','response-status',result.warning));}
async function submit(q){q=q.trim();if(busy||q.length<2)return;welcome.hidden=true;messages.append(make('div','question-bubble',q));const response=responseHead();messages.append(response);const usedProvider=activeProvider;const load=make('div','loading');load.append(make('i'),make('i'),make('i'),make('span','','Searching and consulting '+(usedProvider==='groq'?'Groq Cloud…':'local Ollama…')));response.append(load);input.value='';input.style.height='auto';setBusy(true);down();const token=++sequence;currentController=new AbortController();
try{const res=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,provider:usedProvider}),signal:currentController.signal});const result=await res.json();if(token!==sequence)return;load.remove();if(!res.ok){const err=Error(typeof result.detail==='string'?result.detail:'Request failed. Please try again.');err.status=res.status;err.retryAfter=res.headers.get('Retry-After');throw err;}renderResponse(response,result);if(!lastHealthOk)health(false);}catch(err){if(token===sequence){load.remove();const box=make('div','error',err.message);if(err.status===429){const retryBtn=make('button','details-btn fallback-btn','Retry');retryBtn.type='button';retryBtn.onclick=()=>submit(q);box.append(retryBtn);}if(usedProvider==='groq'&&(!lastHealth||lastHealth.ollama_enabled!==false)){const sw=make('button','details-btn fallback-btn','Switch to Offline (Ollama)');sw.type='button';sw.onclick=()=>{activeProvider='ollama';syncProviderUI();};box.append(sw);}response.append(box);health(false);}}finally{if(token===sequence){setBusy(false);down();input.focus();}}}
form.onsubmit=e=>{e.preventDefault();submit(input.value);};
input.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();submit(input.value);}});input.addEventListener('input',()=>{input.style.height='auto';input.style.height=Math.min(input.scrollHeight,160)+'px';});
document.querySelectorAll('[data-question]').forEach(e=>e.addEventListener('click',()=>submit(e.dataset.question)));
$('#new-chat').onclick=()=>{sequence++;currentController?.abort();setBusy(false);messages.replaceChildren();welcome.hidden=false;showSources([]);sourceList.replaceChildren(make('div','empty-sources','Relevant source passages will appear here when you ask a question.'));input.focus();};
$('#mobile-sources').onclick=()=>evidence.classList.add('open');$('#close-evidence').onclick=()=>evidence.classList.remove('open');
