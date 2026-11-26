import { groups, roleName, tools } from './tools.js';

const $ = (id) => document.getElementById(id);
const canvas = $('image');
const context = canvas.getContext('2d');
const state = {
  board: null, catalog: null, tool: 'view-zones', selection: null, page: 'desk',
  image: null, requestID: 0, activeBoardID: 0, mode: null, drag: null, latest: null,
  archives: new Set(), saved: null, busy: false, fieldInputs: new Map(),
  lastRun: null, witnessView: null
};

const pageTabs = Array.from(document.querySelectorAll('[data-page]'));
const roles = ['target','scan','photo','reference','black','flat','glare'];
const ordered = (list, order) => [...list].sort((a,b) => (order.indexOf(a.role) - order.indexOf(b.role)));
const signed = (n) => n >= 0 ? '+' + n : String(n);
const nameField = (name) => name.replaceAll('_',' ').replace(/^./, c => c.toUpperCase());
const picture = (source) => '/api/boards/' + state.board.id + '/originals/' + source.id + '/pixels.png';
const boardPath = (fragment = '') => '/api/boards/' + state.board.id + fragment;
const byID = id => state.board?.sources.find(source => source.id === id);
const spec = () => tools[state.tool];
const planeID = () => state.board?.sources.find(source => source.role === 'target')?.id || state.selection;

function element(tag, className = '', value = '') {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== '') node.textContent = String(value);
  return node;
}
function button(text, className, action) {
  const node = element('button', className, text);
  node.type = 'button';
  node.addEventListener('click', action);
  return node;
}
function link(label, url, className) {
  const item = element('a',className,label);
  item.href=url;
  return item;
}
function message(text, error = false) {
  const box = $('message');
  box.textContent = text;
  box.hidden = text === '';
  box.classList.toggle('error',error);
}
function action(work) {
  return async event => {
    event?.preventDefault?.();
    try { await work(event); } catch (err) { message(err.message,true); }
  };
}
async function request(url, { method='GET', data, raw=false } = {}) {
  const options = {method};
  if (data instanceof FormData) options.body = data;
  else if (data !== undefined) {
    options.headers = {'Content-Type':'application/json'};
    options.body = JSON.stringify(data);
  }
  const result = await fetch(url,options);
  if (!result.ok) {
    let error;
    try { error = (await result.json()).error; } catch { /* Some server errors have an HTML body. */ }
    throw new Error(error || 'The reading failed. Check the image setup and try again.');
  }
  return raw ? result : result.json();
}
function switchPage(page) {
  state.page = page;
  $('welcome').hidden = Boolean(state.board) || page !== 'desk';
  $('desk').hidden = !state.board || page !== 'desk';
  $('archive').hidden = page !== 'archive';
  $('guide').hidden = page !== 'guide';
  pageTabs.forEach(tab => {
    tab.classList.toggle('selected',tab.dataset.page === page);
    tab.setAttribute('aria-pressed',String(tab.dataset.page === page));
  });
  if (page === 'archive') drawArchive();
}
async function catalog(select = state.board?.id) {
  state.catalog = await request('/api/catalog');
  const options = $('boards');
  const placeholder = element('option','','No board open');
  placeholder.value = '';
  options.replaceChildren(placeholder);
  for (const board of state.catalog.boards) {
    const value = element('option','',board.name);
    value.value=board.id;
    options.append(value);
  }
  if (select && state.catalog.boards.some(board => board.id === select)) options.value=select;
  $('samples').replaceChildren();
  for (const sample of state.catalog.samples) {
    const art = element('img');
    art.src = sample.thumbnail;
    art.alt = 'Artwork and reference patches in the practice sample';
    const card = button('', 'sample-card', action(async () => {
      message('Preparing practice originals…');
      const board = await request('/api/samples/'+sample.id,{method:'POST'});
      await catalog(board.id);
      openBoard(board);
      message('');
    }));
    card.append(art,element('span','eyebrow','Synthetic practice board'),element('strong','',sample.title),
      element('small','',sample.note),element('span','open-sample','Open practice board →'));
    $('samples').append(card);
  }
}
function openBoard(board) {
  state.board = board;
  state.selection = board?.active || board?.sources[0]?.id || null;
  state.latest = null;
  state.saved = null;
  state.archives.clear();
  state.fieldInputs.clear();
  state.mode = null;
  state.activeBoardID++;
  localStorage.setItem('angleproof-board',board?.id || '');
  $('board-title').textContent = board?.name || '';
  $('board-note').textContent = board?.note || '';
  $('result').hidden = true;
  redrawSources();
  setupForm();
  loadImage();
  switchPage('desk');
}
function selectOriginal(id, { keepDisplay=false } = {}) {
  const original = byID(id);
  if (!original) return;
  state.selection=id;
  if (spec()[2] && !keepDisplay) {
    state.tool = 'pixel';
    $('tool').value=state.tool;
  }
  state.latest=null;
  state.mode=null;
  $('result').hidden = true;
  redrawSources();
  setupForm();
  loadImage();
  request(boardPath('/active'),{method:'POST',data:{source:id}}).catch(error => message(error.message, true));
}
function originalForForm() {
  const explicit = state.fieldInputs.get('plane')?.node.value;
  return spec()[2] ? byID(explicit || planeID()) : byID(state.selection);
}
function redrawSources() {
  $('source-count').textContent = state.board ? String(state.board.sources.length) : '0';
  const list = $('source-list');
  list.replaceChildren();
  const shown = originalForForm()?.id || state.selection;
  for (const role of roles) {
    const entries = state.board?.sources.filter(source => source.role === role) || [];
    if (!entries.length) continue;
    list.append(element('h3','source-group-title',roleName[role]));
    for (const source of entries) {
      const selected = button('', 'source-button'+(source.id === shown ? ' selected' : ''), () => selectOriginal(source.id));
      selected.title=source.name;
      const image = element('img');
      image.src = picture(source);
      image.alt = '';
      image.loading = 'lazy';
      const words = element('div');
      const title = element('span','',source.name);
      if (source.angle !== null) title.title = signed(source.angle) + '° / ' + source.name;
      words.append(title);
      selected.append(image,words);
      list.append(selected);
    }
  }
}
function loadImage() {
  const selected = originalForForm();
  const generation = ++state.requestID;
  state.image=null;
  canvas.hidden = !selected;
  $('canvas-empty').hidden = Boolean(selected);
  $('raw-file').hidden = !selected;
  $('source-edit').hidden = !selected;
  $('source-title').textContent = selected?.name || 'Image view';
  $('dimensions').textContent = selected ? selected.width+' × '+selected.height+' px · '+selected.image_format : '';
  if (!selected) return;
  $('raw-file').href = boardPath('/originals/'+selected.id+'/download');
  const image = new Image();
  image.onload = () => {
    if (generation !== state.requestID) return;
    state.image=image;
    canvas.width=image.naturalWidth;
    canvas.height=image.naturalHeight;
    paint();
  };
  image.onerror = () => {
    if (generation !== state.requestID) return;
    $('canvas-empty').hidden = false;
    message('The oriented image could not be loaded.',true);
  };
  image.src=picture(selected);
}
const strokes = {teal:'#117c75',orange:'#e08830',blue:'#546bd1'};
function paintShape(mark) {
  const stroke = strokes[mark.tone] || strokes.teal;
  const unit = Math.max(1,canvas.width/(canvas.clientWidth || canvas.width));
  context.strokeStyle=stroke;
  context.lineWidth=1.7*unit;
  context.fillStyle=stroke;
  let x,y;
  if (mark.kind==='point') {
    ({x,y}=mark);
    context.beginPath();context.arc(x,y,3.4*unit,0,2*Math.PI);context.stroke();
    context.beginPath();context.moveTo(x-8*unit,y);context.lineTo(x+8*unit,y);
    context.moveTo(x,y-8*unit);context.lineTo(x,y+8*unit);context.stroke();
  } else if (mark.kind==='rect') {
    ({x,y}=mark);
    context.strokeRect(x+.5,y+.5,mark.w-1,mark.h-1);
  } else if (mark.kind==='line') {
    [x,y]=mark.start;
    context.beginPath();context.moveTo(x,y);context.lineTo(...mark.end);context.stroke();
  } else return;
  if (mark.label) {
    context.font=(11*unit)+'px sans-serif';
    const textWidth=context.measureText(mark.label).width;
    const labelX=Math.min(Math.max(x,0),canvas.width-textWidth-7);
    const labelY=y < 21*unit ? y+18*unit : y-3*unit;
    context.fillRect(labelX,labelY-12*unit,textWidth+6*unit,13*unit);
    context.fillStyle='#fffaf1';
    context.fillText(mark.label,labelX+3*unit,labelY-2*unit);
  }
}
function paint() {
  if (!state.image) return;
  context.clearRect(0,0,canvas.width,canvas.height);
  context.drawImage(state.image,0,0);
  if (state.latest?.scope?.source_id===originalForForm()?.id) {
    for (const mark of state.latest.marks) paintShape(mark);
  }
  if (state.witnessView?.sourceId===originalForForm()?.id) {
    for (const mark of state.witnessView.marks || []) paintShape(mark);
  }
  for (const [key,input] of state.fieldInputs.entries()) {
    if (!['rect','point','points','targets'].includes(input.type)) continue;
    if (input.type==='points' && key!=='plane_points') continue;
    const value = readControl(input,false);
    const style = {tone:key.includes('dark')?'orange':'teal',label:key==='field'?'':input.name};
    if (value && input.type==='rect') paintShape({kind:'rect',...value,...style});
    if (value && input.type==='point') paintShape({kind:'point',x:value[0],y:value[1],...style});
    if (value && input.type==='points') value.forEach(([x,y],i) => paintShape({kind:'point',x,y,label:String(i+1)}));
    if (value && input.type==='targets' && Array.isArray(value)) value.forEach((t,i) =>
      paintShape({kind:'rect',x:t.x,y:t.y,w:t.w,h:t.h,tone:'orange',
        label:(i+1)+' · '+t.angle+'°'+(t.label?' '+t.label:'')}));
  }
  if (state.drag) paintShape({kind:'rect',...fromDrag(state.drag.begin,state.drag.end),tone:'orange'});
}
function domPoint(event) {
  const bounds=canvas.getBoundingClientRect();
  const x=Math.max(0,Math.min(canvas.width-1,Math.floor((event.clientX-bounds.left)*canvas.width/bounds.width)));
  const y=Math.max(0,Math.min(canvas.height-1,Math.floor((event.clientY-bounds.top)*canvas.height/bounds.height)));
  return [x,y];
}
function fromDrag(a,b) {
  return {x:Math.min(a[0],b[0]),y:Math.min(a[1],b[1]),w:Math.abs(a[0]-b[0])+1,h:Math.abs(a[1]-b[1])+1};
}
function picking(key) {
  state.mode=state.mode===key ? null : key;
  for (const entry of state.fieldInputs.values()) {
    entry.picker?.classList.toggle('active',state.mode===entry.key);
    entry.picker?.setAttribute('aria-pressed',String(state.mode===entry.key));
  }
  const entry=state.fieldInputs.get(state.mode);
  $('pick-help').textContent=entry ? ((entry.type==='rect'?'Drag to mark ':entry.type==='targets'?'Drag to circle a fine-text block, then repeat; toggle the button when done · ':'Click to mark ')+entry.name.toLowerCase()) :
    'Mark an area with the form or enter exact coordinates.';
}
canvas.addEventListener('pointermove', event => {
  if (!state.image) return;
  const loc=domPoint(event);
  $('coordinates').textContent='x '+loc[0]+' / y '+loc[1];
  if (state.drag) {
    state.drag.end=loc;
    paint();
  }
});
canvas.addEventListener('pointerdown', event => {
  const entry=state.fieldInputs.get(state.mode);
  if (!entry || !state.image || event.button!==0) return;
  event.preventDefault();
  const loc=domPoint(event);
  if (entry.type==='rect' || entry.type==='targets') {
    state.drag={begin:loc,end:loc};
    canvas.setPointerCapture(event.pointerId);
  } else if (entry.type==='point') {
    setValue(entry,loc);
    picking(entry.key);
  } else if (entry.type==='points') {
    const previous=readControl(entry,false) || [];
    if (previous.length>=12) {
      message('Keep at most 12 points. Edit the coordinate list to remove one.',true);
      return;
    }
    setValue(entry,[...previous,loc]);
  }
  paint();
});
canvas.addEventListener('pointerup', event => {
  if (!state.drag) return;
  const current=state.fieldInputs.get(state.mode);
  const rect=fromDrag(state.drag.begin,domPoint(event));
  if (current?.type==='targets') {
    appendTarget(current,rect);
    state.drag=null;
    paint();
    return;
  }
  if (current) setValue(current,rect);
  state.drag=null;
  picking(current?.key);
  paint();
});
function appendTarget(input,rect) {
  if (rect.w<2 || rect.h<2) return;
  const existing=input.node.value.trim();
  const index=existing ? existing.split('\n').filter(l=>l.trim()).length : 0;
  const line=serializeTarget({...rect,angle:0,label:'Block '+(index+1)});
  input.node.value=existing ? existing+'\n'+line : line;
  input.node.dispatchEvent(new Event('input',{bubbles:true}));
}
canvas.addEventListener('pointercancel',() => {state.drag=null;paint();});

function putList(node,type) {
  const sources=state.board?.sources || [];
  let entries=[];
  if (type==='plane') entries=sources.filter(item => ['target','scan','reference'].includes(item.role));
  if (['photo','photos','photo-b'].includes(type)) entries=sources.filter(item => item.role==='photo');
  if (type==='any-original') entries=ordered(sources,roles).filter(item => item.id!==planeID());
  if (type==='references') entries=sources.filter(item => item.role==='reference');
  if (type==='blacks') entries=sources.filter(item => item.role==='black');
  if (type==='flats') entries=sources.filter(item => item.role==='flat');
  if (type==='reading'||type==='reading-b') entries=state.board?.readings || [];
  if (type==='plan') entries=(state.board?.readings || [])
    .filter(row => ['reshoot-plan','reshoot-check'].includes(row.kind));
  if (type==='plan') {
    const blank=element('option','',entries.length ? '— No saved plan / use blocks below —' : 'No saved plan; circle blocks below');
    blank.value='';
    node.append(blank);
  }
  if (!entries.length && type!=='plan') {
    const option=element('option','','No matching originals');
    option.value='';
    node.append(option);
  }
  for (const entry of entries) {
    const option=element('option','',entry.name);
    option.value=entry.id;
    option.selected=node.multiple;
    node.append(option);
  }
  if (type==='plane'&&planeID()) node.value=planeID();
  if ((type==='photo-b'||type==='reading-b')&&entries.length>1) node.selectedIndex=1;
}
function physicalSetting(source, key) {
  const scoped = source?.settings?.[key]?.value;
  if (scoped) return scoped;
  const legacy = state.board?.[key];
  return legacy && (!legacy.source_id || legacy.source_id === source?.id) ? legacy : null;
}
function setValue(input,value) {
  const {node,type}=input;
  if (type==='rect') node.value=value ? [value.x,value.y,value.w,value.h].join(', ') : '';
  else if (['point','pair','values'].includes(type)) node.value=value?.join(', ') || '';
  else if (type==='points'||type==='spans') node.value=value ? value.map(pair => pair.join(', ')).join(' / ') : '';
  else if (type==='targets') node.value=Array.isArray(value) ? value.map(serializeTarget).join('\n') : (value ?? '');
  else if (type==='bool') node.checked=Boolean(value);
  else node.value=value ?? '';
}
function serializeTarget(target) {
  const base=[target.x,target.y,target.w,target.h,target.angle ?? 0].join(', ');
  return target.label ? base+' # '+target.label : base;
}
function parseTargets(text) {
  const lines=text.split('\n').map(line=>line.trim()).filter(Boolean);
  if (!lines.length) return undefined;
  return lines.map((line,index)=>{
    let body=line, label='';
    const hash=line.indexOf('#');
    if (hash>=0) { body=line.slice(0,hash); label=line.slice(hash+1).trim(); }
    const nums=values(body,5);
    const [x,y,w,h,angle]=nums;
    if ([x,y,w,h].some(n=>n<0) || w<=1 || h<=1) throw new Error('Block '+(index+1)+' needs positive x, y, w, h.');
    return {x,y,w,h,angle,label,key:'t'+(index+1)};
  });
}
function values(text, count) {
  const raw = text.trim().split(/[\s,]+/).filter(x=>x!=='');
  const output=raw.map(Number);
  if (output.some(x=>!Number.isFinite(x)) || (count && output.length!==count)) throw new Error('Use '+(count || 'valid')+' numeric values.');
  return output;
}
function readControl(input,strict=true) {
  const {node,type,name}=input;
  try {
    if (node.multiple) return Array.from(node.selectedOptions).map(option=>option.value).filter(Boolean);
    if (type==='bool') return node.checked;
    if (!node.value.trim()) return undefined;
    if (type==='number') {
      if (!Number.isFinite(node.valueAsNumber)) throw new Error('Use a number.');
      return node.valueAsNumber;
    }
    if (type==='rect') {
      const [x,y,w,h]=values(node.value,4);
      return {x,y,w,h};
    }
    if (type==='targets') return parseTargets(node.value);
    if (type==='point'||type==='pair') return values(node.value,2);
    if (type==='values') return values(node.value);
    if (type==='points'||type==='spans') return node.value.split('/').map(part=>values(part,type==='spans'?5:2));
    return node.value;
  } catch (err) {
    if (strict) throw new Error(name+'. '+err.message);
    return undefined;
  }
}
function setupForm() {
  const current=spec();
  state.fieldInputs.clear();
  $('tool-description').textContent=current[1];
  $('controls').replaceChildren();
  $('advanced-controls').replaceChildren();
  $('advanced').hidden=!(current[4]?.length);
  $('advanced').open=false;
  for (const [controls,parent] of [[current[3],$('controls')],[current[4] || [],$('advanced-controls')]]) {
    const available = parent.id==='controls' && current[2] && !controls.some(entry=>entry[0]==='plane')
      ? [['plane','Reference original','plane'],...controls] : controls;
    for (const [key,name,type,preset,choices] of available) {
      const shell=element('div','param');
      const caption=element('div','param-caption');
      const label=element('label','',name);
      const id='input-'+key;
      label.htmlFor=id;
      caption.append(label);
      let node;
      if (type==='select') {
        node=element('select');
        for (const value of choices) {
          const option=element('option','',nameField(value));option.value=value;node.append(option);
        }
      } else if (['plane','photo','photo-b','photos','references','any-original','reading','reading-b','plan','blacks','flats'].includes(type)) {
        node=element('select');
        node.multiple=['photos','references','blacks','flats'].includes(type);
        if (node.multiple) node.size=4;
        putList(node,type);
      } else if (type==='targets') {
        node=element('textarea');
        node.rows=6;
        node.placeholder='x, y, w, h, angle # label  (one block per line)';
        node.spellcheck=false;
      } else {
        node=element('input');
        node.type=({number:'number',bool:'checkbox'})[type] || 'text';
        if (type==='number') node.step='any';
        if (type==='rect') node.placeholder='left, top, width, height';
        if (type==='point'||type==='pair') node.placeholder='x, y';
        if (type==='points') node.placeholder='x, y / x, y';
        if (type==='spans') node.placeholder='x, y, x, y, mm / x, y, x, y, mm';
      }
      node.id=id;
      node.name=key;
      const input={key,name,type,node};
      if (['rect','point','targets'].includes(type)||key==='plane_points') {
        const pickLabel=type==='targets'?'Circle blocks':(type==='rect'?'Mark field':'Pick');
        input.picker=button(pickLabel,'pick',()=>picking(key));
        input.picker.setAttribute('aria-label','Mark '+name.toLowerCase());
        input.picker.setAttribute('aria-pressed','false');
        input.picker.dataset.testid='pick-'+key;
        caption.append(input.picker);
      }
      state.fieldInputs.set(key,input);
      const adopted=physicalSetting(originalForForm(),'field');
      if (key==='field' && !preset && adopted?.rect &&
          (!adopted.source_id || adopted.source_id===originalForForm()?.id)) setValue(input,adopted.rect);
      else if (preset!==undefined && (state.board?.sample || !['rect','point','points','pair','spans'].includes(type))) setValue(input,preset);
      else if (type==='select') setValue(input,preset);
      if (type==='bool') {
        label.classList.add('checkbox');
        label.prepend(node);
        shell.append(caption);
      } else {
        shell.append(caption,node);
        node.addEventListener('input',paint);
      }
      node.addEventListener('change',() => {
        if (key==='plane') {
          state.latest=null;
          redrawSources();
          loadImage();
          drawAdopted();
        }
      });
      parent.append(shell);
    }
  }
  state.mode=null;
  $('pick-help').textContent='Use the reading form to mark an area or point.';
  const planInput=state.fieldInputs.get('plan_reading');
  const targetsInput=state.fieldInputs.get('targets');
  if (planInput && targetsInput) {
    planInput.node.addEventListener('change',()=>{
      if (planInput.node.value) { targetsInput.node.value=''; paint(); }
    });
    targetsInput.node.addEventListener('input',()=>{
      if (targetsInput.node.value.trim() && planInput.node.value) planInput.node.value='';
    });
  }
  drawAdopted();
  $('run').disabled=!state.board?.sources.length;
}
function drawAdopted() {
  const target=$('adopted');
  target.replaceChildren();
  if (!state.board) return;
  target.append(element('strong','','Adopted settings'));
  const list=element('ul');
  const original=originalForForm();
  const lens=physicalSetting(original,'lens');
  const calibration=physicalSetting(original,'calibration');
  const zones=state.board.zones;
  if (lens) list.append(element('li','',Number(lens.pitch.toFixed(4))+' px pitch'));
  if (calibration) list.append(element('li','',Number(calibration.px_per_mm.toFixed(4))+' px per mm'));
  if (zones && zones.plane===original?.id) list.append(element('li','',zones.ranges.length+' readable band(s)'));
  if (!list.children.length) target.append(element('p','','No readings adopted.'));
  else target.append(list);
}
function chooseTool(key) {
  if (!tools[key]) return;
  state.tool=key;
  $('tool').value=key;
  const type=spec()[5];
  if (type && byID(state.selection)?.role!==type) {
    const candidate=state.board?.sources.find(item=>item.role===type);
    if (candidate) state.selection=candidate.id;
  }
  state.latest=null;
  $('result').hidden=true;
  setupForm();
  redrawSources();
  loadImage();
  message('');
}
function textValue(value) {
  if (value===null || value===undefined) return '—';
  if (typeof value==='boolean') return value?'Yes':'No';
  if (Array.isArray(value)) {
    if (value.every(x=>x===null || typeof x!=='object')) return value.map(textValue).join(' / ');
    return JSON.stringify(value);
  }
  if (typeof value==='object') {
    const keys=Object.keys(value);
    if (['x','y','w','h'].every(key=>keys.includes(key))) return [value.x,value.y,value.w,value.h].join(', ');
    return JSON.stringify(value);
  }
  if (typeof value==='number') return Number(value.toFixed(7)).toLocaleString('en-US',{maximumFractionDigits:7});
  return String(value);
}
function table(rows, {jump=false}={}) {
  if (!rows.length) return null;
  const frame=element('div','table-scroll');
  const body=element('table');
  const names=[...new Set(rows.flatMap(row=>Object.keys(row)))];
  const head=element('thead');
  const caps=element('tr');
  names.forEach(name=>caps.append(element('th','',nameField(name))));
  if (jump && rows.some(row=>row.source_id && byID(row.source_id))) caps.append(element('th','','Original'));
  head.append(caps);
  body.append(head);
  const values=element('tbody');
  for (const row of rows) {
    const line=element('tr');
    for (const key of names) {
      const value=row[key];
      line.append(element('td',value && typeof value==='object'?'nested':'',textValue(value)));
    }
    if (jump && row.source_id && byID(row.source_id)) {
      const next=element('td');
      next.append(button('View original','link-button',()=>selectOriginal(row.source_id)));
      line.append(next);
    }
    values.append(line);
  }
  body.append(values);
  frame.append(body);
  return frame;
}
function chart(specification) {
  const points=specification.points || [];
  const all=points.filter(item=>Number.isFinite(item.x) && Number.isFinite(item.y));
  if (all.length<1) return null;
  const sorted=[...points].sort((a,b)=>a.x-b.x);
  const width=720,height=238;
  const chart=element('canvas','chart');
  const scale=window.devicePixelRatio || 1;
  chart.width=width*scale;chart.height=height*scale;
  chart.setAttribute('aria-label',specification.label || 'Reading chart');
  chart.setAttribute('role','img');
  const axis=chart.getContext('2d');
  axis.scale(scale,scale);
  const xs=all.map(({x})=>x), ys=all.map(({y})=>y);
  const x0=Math.min(...xs), x1=Math.max(...xs);
  const threshold=specification.threshold;
  if (threshold) ys.push(threshold,-threshold);
  const bottom=height-42;
  const minY=Math.min(...ys), maxY=Math.max(...ys), g=Math.max(.0001,(maxY-minY)*.08);
  const y0=minY-g, y1=maxY+g;
  const xTo=n=>67+(n-x0)/(Math.max(1e-8,x1-x0))*(width-92);
  const yTo=n=>bottom-(n-y0)/(y1-y0)*(height-63);
  axis.font='11px ui-monospace, monospace';
  axis.fillStyle='#566962';
  axis.lineWidth=1;
  for (let i=0;i<=4;i++) {
    const line=y0+i*(y1-y0)/4;
    const y=yTo(line);
    axis.strokeStyle='#e1e4d8';
    axis.beginPath();axis.moveTo(67,y);axis.lineTo(width-25,y);axis.stroke();
    axis.fillText(Number(line.toFixed(3)).toString(),7,y+3);
  }
  const ticks=x0===x1?[x0]:[x0,x0+(x1-x0)*.25,(x0+x1)/2,x0+(x1-x0)*.75,x1];
  for (const i of ticks) axis.fillText(Number(i.toFixed(2)).toString(),xTo(i)-8,bottom+15);
  if (specification.bands) {
    for (const band of specification.bands) {
      axis.fillStyle=band.sign===1?'#b6d3bd56':'#dc9f6655';
      axis.fillRect(xTo(band.from_deg),18,Math.max(1,xTo(band.to_deg)-xTo(band.from_deg)),bottom-18);
    }
  }
  if (threshold) {
    axis.strokeStyle='#a94b2b';
    axis.setLineDash([4,4]);
    for (const level of [threshold,-threshold]) {
      axis.beginPath();axis.moveTo(67,yTo(level));axis.lineTo(width-25,yTo(level));axis.stroke();
    }
    axis.setLineDash([]);
  }
  axis.strokeStyle='#245a51';
  axis.lineWidth=2;
  axis.beginPath();
  let next=false;
  for (const item of sorted) {
    if (!Number.isFinite(item.y)) {next=false;continue;}
    if (!next) axis.moveTo(xTo(item.x),yTo(item.y));
    else axis.lineTo(xTo(item.x),yTo(item.y));
    next=true;
  }
  axis.stroke();
  axis.fillStyle='#245a51';
  for (const item of all) {
    axis.beginPath();axis.arc(xTo(item.x),yTo(item.y),3,0,Math.PI*2);axis.fill();
  }
  axis.fillStyle='#566962';
  axis.fillText(specification.label || 'Reading position',width/2-49,height-7);
  return chart;
}
function addFieldGroup(target,fields) {
  const simple=Object.entries(fields).filter(([key,value]) =>
    key!=='chart' && (value===null || typeof value!=='object' ||
      Array.isArray(value) && value.length<8 && value.every(x=>x === null || typeof x!=='object')));
  if (!simple.length) return;
  const grid=element('div','summary-grid');
  simple.forEach(([key,value])=>{
    const cell=element('div','metric');
    cell.dataset.metric=key;
    cell.append(element('small','',nameField(key)),element('strong','',textValue(value)));
    grid.append(cell);
  });
  target.append(grid);
}
function resultBody(target, data, prefix, savedID=null) {
  target.replaceChildren();
  const head=element('div','result-top');
  const headline=element('h2','',data.name);
  head.append(headline);
  const buttons=element('div','result-actions');
  if (!savedID) {
    if (data.adoptable) buttons.append(button('Adopt reading','button outline',
      action(()=>adoptReading(data))));
    buttons.append(button('Save reading','button outline',
      action(()=>saveReading(data))));
  } else {
    buttons.append(link('JSON ↓',boardPath('/readings/'+savedID+'/export/json'),'button subtle'));
    if (data.rows.length) buttons.append(link('CSV ↓',boardPath('/readings/'+savedID+'/export/csv'),'button subtle'));
  }
  head.append(buttons);
  target.append(head);
  const {fields}=data;
  addFieldGroup(target,fields);
  if (fields.chart) {
    const graphic=chart(fields.chart);
    if (graphic) target.append(graphic);
  }
  if (Array.isArray(fields.zones) && fields.zones.length) {
    target.append(element('h3','','Readable angle bands'));
    target.append(table(fields.zones));
  }
  for (const hint of data.hints) target.append(element('p','hint',hint));
  if (data.artifacts.length) {
    const exports=element('div','exports');
    data.artifacts.forEach(file=>exports.append(link(file+' ↓',prefix+encodeURIComponent(file)+'?download=1','button subtle')));
    target.append(exports);
    const image=data.artifacts.find(file=>file.endsWith('.png'));
    if (image) {
      const article=element('article');
      const preview=element('img','file-preview');
      preview.alt=image;
      preview.src=prefix+encodeURIComponent(image);
      article.append(preview);
      target.append(article);
    }
  }
  if (data.rows.length) target.append(table(data.rows,{jump:!savedID}));
  const details=Object.entries(fields).filter(([key,value])=>key!=='chart'&&key!=='zones'&&value!==null
    && typeof value==='object'&&!(Array.isArray(value)&&value.length<8&&value.every(x=>x===null||typeof x!=='object')));
  if (details.length) {
    const expandable=element('details');
    expandable.append(element('summary','','Reading metadata'));
    for (const [key,value] of details) {
      const part=element('section');
      part.append(element('h3','',nameField(key)));
      if (Array.isArray(value)&&value[0]&&typeof value[0]==='object'&&!Array.isArray(value[0])) part.append(table(value));
      else part.append(element('p','hint',textValue(value)));
      expandable.append(part);
    }
    target.append(expandable);
  }
  reshootExtras(target,data,savedID);
}

function pixelsURL(id) {
  return boardPath('/originals/'+id+'/pixels.png');
}
function witnessAnchor(witness,side) {
  const wrap=element('span','witness witness-'+side);
  const sideCN=side==='before'?'前照':'后照';
  if (!witness) {
    wrap.append(element('span','witness missing','✕ '+sideCN+' missing / 缺一侧'));
    return wrap;
  }
  if (!witness.real || witness.expected || !witness.source_id) {
    const planned=element('span','witness planned','◌ '+sideCN+' 待拍 @'+witness.angle_deg+'° (可望补齐)');
    planned.dataset.testid=side+'-planned';
    wrap.append(planned);
    return wrap;
  }
  const anchor=element('a','witness-link','📷 '+sideCN+' '+witness.name+' @'+witness.angle_deg+'°');
  anchor.href=pixelsURL(witness.source_id);
  anchor.target='_blank';
  anchor.rel='noopener';
  anchor.dataset.testid=side+'-original';
  anchor.dataset.sourceId=witness.source_id;
  const metrics=[];
  if (witness.eligible_pixels!=null) metrics.push(witness.eligible_pixels+' px');
  if (witness.frame_coverage!=null) metrics.push('frame '+(Math.round(witness.frame_coverage*100))+'%');
  if (metrics.length) anchor.title=metrics.join(' · ');
  const locate=button('在工作台查看','link-button witness-locate',()=>inspectOriginal(witness.source_id));
  locate.dataset.testid=side+'-inspect';
  locate.dataset.sourceId=witness.source_id;
  wrap.append(anchor);
  if (metrics.length) wrap.append(element('small','muted',metrics.join(' · ')));
  wrap.append(locate);
  return wrap;
}
function candidateLine(candidate,side) {
  if (!candidate || !candidate.source_id || candidate.qualifies) return null;
  const sideCN=side==='lower'?'前(低角)':'后(高角)';
  const reasons=(candidate.reasons||[]).map(r=>({
    frame_partial:'细字框只拍到一部分/一半',too_few_pixels:'可用原片像素不足',
    mostly_blown_white:'大面积拍白'}[r]||r)).join('；');
  const line=element('div','witness rejected-candidate');
  const anchor=element('a','witness-link bad','⚠ '+sideCN+'候选 '+candidate.name+' @'+candidate.angle_deg+'° — '+reasons);
  anchor.href=pixelsURL(candidate.source_id);
  anchor.target='_blank';anchor.rel='noopener';
  anchor.dataset.testid=side+'-rejected';
  anchor.dataset.sourceId=candidate.source_id;
  line.append(anchor);
  return line;
}
function reshootExtras(target,data,savedID) {
  const isPlan=data.kind==='reshoot-plan';
  const verification=data.fields?.reshoot ||
    (data.kind==='reshoot-check' ? {summary:data.fields,targets:data.fields.targets} : null);
  const plan=isPlan ? {order:data.fields.order,targets:data.fields.targets,summary:data.fields} : null;
  if (!verification && !plan) return;
  const panel=element('section','reshoot-panel');
  panel.dataset.testid='reshoot-panel';

  if (plan?.order?.steps?.length) {
    panel.append(element('h3','','补拍顺序 · Shooting order'));
    const ol=element('ol','reshoot-order');
    ol.dataset.testid='reshoot-order';
    for (const step of plan.order.steps) {
      const li=element('li','order-step');
      li.dataset.angle=String(step.angle);
      li.append(element('strong','',`第 ${step.step} 步 · ${step.angle}°`));
      li.append(element('span','muted',`移动 ${step.move_deg}°，累计 ${step.cumulative_deg}°`+
        (step.serves?.length ? ' · 补齐 '+step.serves.join(', ') : '')));
      ol.append(li);
    }
    panel.append(ol);
  }

  const actions=element('div','result-actions reshoot-actions');
  const recheck=button('导入新照后复查 · Re-check brackets','button outline',
    action(()=>runReshoot('reshoot-check',savedID)));
  recheck.dataset.testid='reshoot-recheck';
  const sweep=button('在「拍摄质量扫查」中复查 · Re-run quality sweep','button primary',
    action(()=>runReshoot('capture-sweep',savedID)));
  sweep.dataset.testid='reshoot-sweep';
  actions.append(recheck,sweep);
  panel.append(actions);

  const targets=(verification?.targets || plan?.targets || []);
  const list=element('div','reshoot-targets');
  list.dataset.testid='reshoot-targets';
  for (const item of targets) {
    const card=element('article','reshoot-target status-'+item.status);
    card.dataset.key=item.key;
    card.dataset.status=item.status;
    const head=element('div','reshoot-target-head');
    head.append(element('strong','',`${item.key} · ${item.label||''}`));
    const badge=element('span','status-badge',''+item.status+' · '+(item.status_zh||''));
    badge.dataset.testid='status-badge';
    head.append(badge);
    card.append(head);
    card.append(element('p','muted',`观察角 ${item.angle_deg}° · 两照间隔上限 ${data.fields?.config?.max_pair_span_deg ?? item.span_deg ?? '—'}°`+
      (item.span_deg!=null ? ` · 实际间隔 ${item.span_deg}°` : '')));
    const pair=element('div','bracket-pair');
    pair.append(witnessAnchor(item.before,'before'));
    pair.append(element('span','bracket-arrow','⇄'));
    pair.append(witnessAnchor(item.after,'after'));
    card.append(pair);
    const rejected=candidateLine(item.lower_candidate,'lower') || document.createElement('span');
    const upper=candidateLine(item.upper_candidate,'upper');
    if (rejected?.classList?.contains('rejected-candidate')) card.append(rejected);
    if (upper) card.append(upper);
    if (Array.isArray(item.blockers) && item.blockers.length && item.status!=='confirmed') {
      card.append(element('p','blockers','待补原因: '+item.blockers.join(', ')));
    }
    list.append(card);
  }
  panel.append(list);
  target.append(panel);
}
async function runReshoot(tool,savedID) {
  const photoIds=(state.board?.sources||[]).filter(s=>s.role==='photo').map(s=>s.id);
  let payload;
  if (savedID) payload={plan_reading:savedID,photos:photoIds};
  else payload={...(state.lastRun?.data||{}),photos:photoIds};
  if (tool==='capture-sweep' && payload.field===undefined) {
    // Let the backend adopt the plane field; explicit targets drive the bracket check.
  }
  state.tool=tool;
  $('tool').value=tool;
  setupForm();
  await executeRun(tool,payload);
}
function inspectOriginal(id) {
  if (!byID(id)) return;
  state.tool='pixel';
  $('tool').value='pixel';
  state.selection=id;
  state.latest=null;
  state.witnessView=null;
  setupForm();
  redrawSources();
  loadImage();
  switchPage('desk');
  message('Viewing the actual original used as bracket evidence.');
  request(boardPath('/active'),{method:'POST',data:{source:id}}).catch(()=>{});
}
async function executeRun(chosen,data) {
  const identity=state.activeBoardID;
  $('run').disabled=true;
  state.busy=true;
  message('Reading the original pixels…');
  try {
    const result=await request(boardPath('/run/'+chosen),{method:'POST',data});
    if (state.activeBoardID!==identity) return result;
    state.tool=chosen;
    state.lastRun={tool:chosen,data};
    state.latest=result;
    $('result').hidden=false;
    resultBody($('result'),result,boardPath('/preview/'+result.token+'/'));
    paint();
    switchPage('desk');
    message('');
    return result;
  } finally {
    $('run').disabled=!state.board?.sources.length;
    state.busy=false;
  }
}
async function adoptReading(reading) {
  state.board=await request(boardPath('/adopt'),{method:'POST',data:{token:reading.token}});
  message('Reading adopted on this board.');
  drawAdopted();
}
async function saveReading(reading) {
  const result=await request(boardPath('/readings'),{method:'POST',data:{token:reading.token}});
  const stored=await request(boardPath());
  state.board=stored;
  message('Saved '+result.name+'.');
  drawAdopted();
}
$('analysis-form').addEventListener('submit', action(async () => {
  if (state.busy||!state.board) return;
  const data={source:state.selection};
  for (const [key,input] of state.fieldInputs) {
    const value=readControl(input);
    if (value!==undefined) data[key]=value;
  }
  if (data.slot_count!==undefined) {
    data.view_count=data.slot_count;
    if (!Array.isArray(data.views)) data.views=data.slot_count;
    delete data.slot_count;
  }
  if (['interlace','staircase'].includes(state.tool)) data.view_count=data.view_count??data.views?.length;
  await executeRun(state.tool,data);
}));
function drawArchive() {
  const list=$('archive-list');
  const title=$('archive-note');
  const detail=$('archive-reading');
  list.replaceChildren();
  detail.replaceChildren();
  const rows=state.board?.readings || [];
  title.textContent=state.board?state.board.name:'Choose an inspection board.';
  $('export-archive').disabled=!rows.length;
  if (!rows.length) {
    list.append(element('p','muted','Run and save an image reading to retain its evidence.'));
    return;
  }
  for (const row of rows) {
    const line=element('div','archive-row');
    const checkbox=element('input');
    checkbox.type='checkbox';checkbox.checked=state.archives.has(row.id);
    checkbox.setAttribute('aria-label','Select '+row.name+' for export');
    checkbox.addEventListener('change',()=>checkbox.checked?state.archives.add(row.id):state.archives.delete(row.id));
    const select=button(row.name,'link-button',action(async()=>{
      state.saved=await request(boardPath('/readings/'+row.id));
      resultBody(detail,state.saved.body,boardPath('/readings/'+row.id+'/files/'),row.id);
    }));
    line.append(checkbox,select);
    list.append(line);
  }
  if (state.saved) resultBody(detail,state.saved.body,boardPath('/readings/'+state.saved.id+'/files/'),state.saved.id);
  else detail.append(element('p','muted','Choose a reading to review its original evidence.'));
}
function options() {
  $('tool').replaceChildren();
  for (const [label, group] of groups) {
    const field=element('optgroup');
    field.label=label;
    for (const [key, metadata] of Object.entries(group)) {
      const option=element('option','',metadata[0]);
      option.value=key;
      field.append(option);
    }
    $('tool').append(field);
  }
  $('tool').value=state.tool;
}
$('tool').addEventListener('change', () => chooseTool($('tool').value));
$('boards').addEventListener('change',action(async event=>{
  const value=event.target.value;
  openBoard(value?await request('/api/boards/'+value):null);
  message('');
}));
pageTabs.forEach(tab=>tab.addEventListener('click',()=>switchPage(tab.dataset.page)));
for (const id of ['new-board','welcome-new']) $(id).addEventListener('click',()=>$('board-dialog').showModal());
$('upload-open').addEventListener('click',()=>$('import-dialog').showModal());
document.querySelectorAll('[data-close]').forEach(control=>
  control.addEventListener('click',()=>control.closest('dialog').close()));
$('board-form').addEventListener('submit',action(async event=>{
  const data=Object.fromEntries(new FormData(event.target));
  const board=await request('/api/boards',{method:'POST',data});
  event.target.reset();
  $('board-dialog').close();
  await catalog(board.id);
  openBoard(board);
  message('Board created.');
}));
function importAngle() {
  const choice=$('import-form').elements.role.value==='photo';
  $('import-angle').hidden=!choice;
  $('import-form').elements.angle.required=choice;
}
$('import-form').elements.role.addEventListener('change', importAngle);
$('import-form').addEventListener('submit',action(async event=>{
  const data=new FormData(event.target);
  const source=await request(boardPath('/sources'),{method:'POST',data});
  state.board=await request(boardPath());
  $('import-dialog').close();
  event.target.reset();
  importAngle();
  selectOriginal(source.id);
  message('Original retained.');
}));
$('source-edit').addEventListener('click',()=>{
  const source=originalForForm();
  if (!source) return;
  const form=$('source-form');
  form.elements.name.value=source.name;
  form.elements.angle.value=source.angle??'';
  $('source-angle').hidden=source.role!=='photo';
  form.elements.angle.required=source.role==='photo';
  $('source-dialog').showModal();
});
$('source-form').addEventListener('submit',action(async event=>{
  const source=originalForForm();
  const data=Object.fromEntries(new FormData(event.target));
  if (source.role!=='photo') delete data.angle;
  await request(boardPath('/sources/'+source.id),{method:'PATCH',data});
  state.board=await request(boardPath());
  $('source-dialog').close();
  setupForm();
  redrawSources();
  loadImage();
  message('Original details saved.');
}));
$('export-archive').addEventListener('click',()=>{
  if (!state.archives.size) {message('Select at least one saved reading for the package.',true);return;}
  $('export-dialog').showModal();
});
$('export-form').addEventListener('submit',action(async event=>{
  const data={readings:[...state.archives],include_originals:event.target.elements.originals.checked};
  const response=await request(boardPath('/export'),{method:'POST',data,raw:true});
  const filename=response.headers.get('content-disposition')?.match(/filename="?([^";]+)/i)?.[1] || 'angleproof-evidence.zip';
  const object=URL.createObjectURL(await response.blob());
  const file=link('',object);
  file.download=filename;
  document.body.append(file);
  file.click();
  file.remove();
  setTimeout(()=>URL.revokeObjectURL(object),2000);
  $('export-dialog').close();
  message('Evidence package downloaded.');
}));
async function init() {
  options();
  const stored=localStorage.getItem('angleproof-board');
  await catalog(stored);
  if (stored&&state.catalog.boards.some(board=>board.id===stored)) openBoard(await request('/api/boards/'+stored));
  else switchPage('desk');
}
init().catch(error=>message(error.message,true));
