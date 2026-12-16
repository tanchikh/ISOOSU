'use strict';
/* Сайт курсовой (вариант 1): поля по снимку моделью FB-UNet. Вся логика интерфейса здесь, внешних библиотек нет. */

const $ = id => document.getElementById(id);
const PALETTE = ['#8fc9a9', '#f2c879', '#9ec1e6', '#e8a3a3', '#c2b0e0', '#a6d6d0', '#f0b48c', '#bfd98f'];
const SOURCE_TEXT = { geotiff: 'из GeoTIFF', manual: 'задан вручную', line: 'по отрезку', width: 'по ширине снимка', dataset: 'из описания набора', default: 'не подтверждён' };

const S = {
  defaults: {}, defaultGsd: 1, models: [], examples: [],
  file: null, example: null, mask: null, previewUrl: '', views: [], compare: false, cmpX: 0, ablation: null,
  gsd: 1, gsdSource: 'default',
  job: null, filename: '', img: { w: 0, h: 0 }, fields: [],
  excluded: new Set(), names: {}, notes: {},
  selected: null, hover: null,
  view: 'photo', unit: 'ga',
  labels: { num: true, area: true, perim: false, all: false }, labelSize: 100, opacity: 0,
  sort: { key: 'id', dir: 1 },
  zoom: { k: 1, x: 0, y: 0 }, fitK: 1, calib: null,
};

/* ---------- мелочи ---------- */
const sleep = ms => new Promise(r => setTimeout(r, ms));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const nf = (x, d = 2) => x.toLocaleString('ru-RU', { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtArea = m2 => S.unit === 'm2' ? nf(m2, 0) + ' м²' : nf(m2 / 1e4, m2 < 1000 ? 3 : 2) + ' га';
const fmtPerim = m => nf(m, 0) + ' м';
const vals = f => ({ a: f.area_px * S.gsd * S.gsd, p: f.perim_px * S.gsd });
const colorOf = f => PALETTE[(f.id - 1) % PALETTE.length];
const included = () => S.fields.filter(f => !S.excluded.has(f.id));

let toastTimer;
function toast(msg) {
  const t = $('toast');
  t.textContent = msg; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 4200);
}

async function api(url, opts) {
  const r = await fetch(url, opts);
  let data = null;
  try { data = await r.json(); } catch (e) { /* не JSON */ }
  if (!r.ok) throw new Error((data && (data.error || data.description)) || `Ошибка сервера (${r.status})`);
  return data;
}

/* ---------- тема ---------- */
const THEMES = ['auto', 'light', 'dark'];
const THEME_ICON = {
  auto: 'M12 3a9 9 0 1 0 0 18V3z M12 3a9 9 0 0 1 0 18',
  light: 'M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5L19 19M5 19l1.5-1.5M17.5 6.5L19 5',
  dark: 'M12 3a9 9 0 1 0 9 9c-5 0-9-4-9-9z',
};
function currentTheme() {
  const t = document.documentElement.dataset.theme;
  return THEMES.includes(t) ? t : 'auto';
}
function applyTheme(t) {
  const root = document.documentElement;
  if (t === 'auto') delete root.dataset.theme; else root.dataset.theme = t;
  $('theme-label').textContent = { auto: 'Авто', light: 'Светлая', dark: 'Тёмная' }[t];
  $('theme-icon').setAttribute('d', THEME_ICON[t]);
  try { if (t === 'auto') localStorage.removeItem('theme'); else localStorage.setItem('theme', t); } catch (e) { /* без сохранения */ }
}
$('theme').addEventListener('click', () => applyTheme(THEMES[(THEMES.indexOf(currentTheme()) + 1) % 3]));
applyTheme(currentTheme());

/* ---------- модели ---------- */
const f3 = v => v == null ? null : nf(v, 3);
async function loadModels() {
  const d = await api('/api/models');
  S.defaults = d.defaults; S.defaultGsd = d.default_gsd; S.models = d.models; S.ablation = d.ablation;
  if (S.gsdSource === 'default') { S.gsd = d.default_gsd; updateBadge(); }
  $('device').textContent = 'Расчёт: ' + d.device;
  const ready = d.models.filter(m => m.available);
  $('models-empty').hidden = ready.length > 0;
  $('models-empty').innerHTML = d.files && !d.torch
    ? 'Файлы моделей найдены, но не установлен PyTorch. Закрой сайт и запусти <b>start_site.bat</b> ещё раз — он доставит библиотеки (или выполни <code>pip install torch torchvision</code>).'
    : `Не найдено ни одной обученной модели. Положи файлы моделей <b>*.pt</b> в папку <code>${esc(d.models_dir)}</code> и обнови страницу.`;
  $('demo-banner').hidden = !d.demo;
  $('models').innerHTML = d.models.map(m => {
    const pm = v => f3(v);
    const metr = [m.iou != null ? `IoU ${pm(m.iou)}` : '', m.bf1 != null ? `BF1 ${pm(m.bf1)}` : ''].filter(Boolean).join(' · ');
    return `
    <label class="model${m.available ? '' : ' off'}${m.final ? ' final' : ''}">
      <input type="radio" name="model" value="${m.key}" ${m.key === d.defaults.model && m.available ? 'checked' : ''} ${m.available ? '' : 'disabled'}>
      <b><span class="mnum">${esc(m.num)}</span>${esc(m.title)}</b>
      <span class="tags">${m.final ? '<span class="chip final">итоговая модель</span>' : ''}${metr ? `<span title="Качество на тестовой выборке AI4Boundaries">${metr}</span>` : ''}
        ${m.available ? '' : `<span class="chip bad">${esc(m.note)}</span>`}</span>
      <span class="more">${esc(m.details)}</span>
    </label>`;
  }).join('');
  document.querySelectorAll('input[name=model]').forEach(i => i.addEventListener('change', () => { syncModel(); markDirty(); renderAblation(); }));
  syncModel();
  renderAblation();
}

async function loadExamples() {
  try {
    const { examples } = await api('/api/examples');
    S.examples = examples;
    if (!examples.length) return;
    $('examples-wrap').hidden = false;
    $('examples').innerHTML = examples.map((e, i) =>
      `<button type="button" data-ex="${esc(e.name)}" title="${esc(e.label)}" ${i >= 6 ? 'class="more-ex" hidden' : ''}><img src="/examples/${encodeURIComponent(e.name)}" alt="${esc(e.label)}" loading="lazy"><span>${esc(e.label)}</span></button>`).join('');
    if (examples.length > 6) {
      const b = $('ex-more');
      b.hidden = false;
      b.textContent = `Показать все (${examples.length})`;
      b.onclick = () => {
        const open = b.dataset.open !== '1';
        document.querySelectorAll('#examples .more-ex').forEach(x => { x.hidden = !open && !x.classList.contains('on'); });
        b.dataset.open = open ? '1' : '';
        b.textContent = open ? 'Свернуть' : `Показать все (${examples.length})`;
      };
    }
    $('examples').addEventListener('click', e => {
      const b = e.target.closest('[data-ex]');
      if (b) pickExample(b.dataset.ex);
    });
  } catch (e) { /* примеров может не быть */ }
}

/* ---------- выбор снимка ---------- */
function showPicked(name, info, thumb) {
  $('picked').hidden = false;
  $('picked-name').textContent = name;
  $('picked-info').textContent = info || '';
  $('thumb').src = thumb || '';
  $('thumb').style.visibility = thumb ? 'visible' : 'hidden';
  $('run').disabled = false;
}
function setFile(file) {
  if (!file) return;
  S.file = file; S.example = null; $('mask-pick').hidden = false;
  if (S.gsdSource === 'dataset') { S.gsd = S.defaultGsd; S.gsdSource = 'default'; updateBadge(); }
  document.querySelectorAll('#examples button').forEach(b => b.classList.remove('on'));
  const isTiff = /\.tiff?$/i.test(file.name);
  const url = isTiff ? '' : URL.createObjectURL(file);
  const mb = (file.size / 1048576).toFixed(1) + ' МБ';
  showPicked(file.name, mb, url);
  if (url) {
    const im = new Image();
    im.onload = () => { $('picked-info').textContent = `${im.naturalWidth} × ${im.naturalHeight} пикс., ${mb}`; };
    im.src = url;
  }
}
function pickExample(name) {
  S.example = name; S.file = null;
  setMask(null); $('mask').value = ''; $('mask-pick').hidden = true;
  const ex = S.examples.find(e => e.name === name) || {};
  document.querySelectorAll('#examples button').forEach(b => b.classList.toggle('on', b.dataset.ex === name));
  if (ex.gsd) { S.gsd = ex.gsd; S.gsdSource = 'dataset'; updateBadge(); }
  else if (S.gsdSource === 'dataset') { S.gsd = S.defaultGsd; S.gsdSource = 'default'; updateBadge(); }
  showPicked(ex.label || name, ex.gsd ? `пример из тестовой выборки, ${nf(ex.gsd, 1)} м/пикс.` : 'пример', '/examples/' + encodeURIComponent(name));
}
$('file').addEventListener('change', e => setFile(e.target.files[0]));
function setMask(f) {
  S.mask = f || null;
  $('mask-label').textContent = S.mask ? 'эталон: ' + S.mask.name + '  ✕' : '+ эталонная разметка (необязательно) — для подсчёта метрик';
  $('mask-pick').classList.toggle('has', !!S.mask);
}
$('mask').addEventListener('change', e => setMask(e.target.files[0]));
$('mask-pick').addEventListener('click', e => {
  if (S.mask) { e.preventDefault(); setMask(null); $('mask').value = ''; }
});
const drop = $('drop');
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));
drop.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } });
$('picked-clear').addEventListener('click', () => {
  S.file = null; S.example = null; $('picked').hidden = true; $('file').value = ''; $('run').disabled = true;
  document.querySelectorAll('#examples button').forEach(b => b.classList.remove('on'));
});

/* ---------- параметры ---------- */
const outs = [['f-simplify', 'o-simplify', v => v],
  ['p-overlap', 'o-overlap', v => Math.round(v * 100) + '%'], ['d-size', 'o-size', v => v + '%'], ['d-opacity', 'o-opacity', v => v + '%']];
outs.forEach(([i, o, f]) => $(i).addEventListener('input', () => { $(o).textContent = f($(i).value); }));

function syncModel() {
  const c = document.querySelector('input[name=model]:checked');
  const m = S.models.find(x => c && x.key === c.value);
  $('bthr-wrap').hidden = !!(m && !m.boundary);
  $('run-model').textContent = m ? `${m.num}. ${m.title}` : '';
}
function collectModelParams() {
  const c = document.querySelector('input[name=model]:checked');
  return {
    model: c ? c.value : null,
    thr_extent: $('p-ethr').value === '' ? null : +$('p-ethr').value,
    thr_boundary: $('p-bthr').value === '' ? null : +$('p-bthr').value,
    max_side: +$('p-maxside').value, overlap: +$('p-overlap').value,
  };
}
function collectFilters() {
  return {
    min_area: +$('f-min-area').value || 0, max_area: +$('f-max-area').value || 0, min_width: +$('f-min-width').value || 0,
    simplify: +$('f-simplify').value, order: $('f-order').value, drop_border: $('f-border').checked,
  };
}
function markDirty() {
  if (S.job) setStatus('Параметры обнаружения изменены. Нажми «Обработать снимок», чтобы применить.', null);
}
document.querySelectorAll('[data-model-param]').forEach(el => el.addEventListener('change', markDirty));

let refineTimer;
document.querySelectorAll('[data-filter]').forEach(el => {
  el.addEventListener('input', () => { clearTimeout(refineTimer); refineTimer = setTimeout(refine, 350); });
  el.addEventListener('change', () => { clearTimeout(refineTimer); refineTimer = setTimeout(refine, 100); });
});

/* ---------- масштаб ---------- */
function updateBadge() {
  const b = $('gsd-badge');
  b.textContent = SOURCE_TEXT[S.gsdSource] || 'не задан';
  b.className = 'badge ' + (S.gsdSource === 'default' ? 'warn' : 'ok');
  $('gsd').value = +S.gsd.toFixed(4);
}
function setGsd(v, src) {
  S.gsd = v; S.gsdSource = src; updateBadge();
  if (S.job) refine(); else renderAll();
}
$('gsd').addEventListener('change', () => {
  const v = parseFloat(String($('gsd').value).replace(',', '.'));
  if (v > 0) setGsd(v, 'manual'); else { toast('Масштаб должен быть больше нуля'); updateBadge(); }
});

const dlg = $('dlg');
function askNumber({ title, text, label, value }) {
  return new Promise(resolve => {
    $('dlg-title').textContent = title; $('dlg-text').textContent = text;
    $('dlg-label').textContent = label; $('dlg-input').value = value ?? '';
    $('dlg-form').onsubmit = e => {
      e.preventDefault();
      const v = parseFloat(String($('dlg-input').value).replace(',', '.'));
      if (v > 0) { dlg.close(); resolve(v); }
    };
    $('dlg-cancel').onclick = () => { dlg.close(); resolve(null); };
    dlg.oncancel = () => resolve(null);
    dlg.showModal();
    $('dlg-input').focus();
  });
}

$('btn-width').addEventListener('click', async () => {
  const L = await askNumber({ title: 'Масштаб по ширине снимка', text: 'Сколько метров на местности занимает весь снимок по горизонтали?',
    label: 'Ширина снимка, м' });
  if (L) setGsd(L / S.img.w, 'width');
});
$('btn-line').addEventListener('click', () => {
  if (S.calib) return cancelCalib();
  setView('photo');
  S.calib = { pts: [] };
  $('viewer').classList.add('calib');
  updateCalibHint();
  renderSvg();
});
function updateCalibHint() {
  const h = $('calib-hint');
  h.hidden = !S.calib;
  if (S.calib) h.textContent = `Отметь на снимке один конец известного отрезка (${S.calib.pts.length + 1} из 2). Esc — отмена`;
}
function cancelCalib() {
  S.calib = null; $('viewer').classList.remove('calib'); updateCalibHint(); renderSvg();
}
async function finishCalib() {
  const [a, b] = S.calib.pts;
  const px = Math.hypot(a.x - b.x, a.y - b.y);
  if (px < 5) { toast('Точки слишком близко'); S.calib.pts = []; updateCalibHint(); renderSvg(); return; }
  $('calib-hint').hidden = true;
  const L = await askNumber({ title: 'Длина отрезка', text: `Отрезок на снимке: ${nf(px, 0)} пикс. Какова его реальная длина?`, label: 'Длина, м' });
  cancelCalib();
  if (L) setGsd(L / px, 'line');
}
document.addEventListener('keydown', e => { if (e.key === 'Escape' && S.calib) cancelCalib(); });

/* ---------- запуск ---------- */
function setStatus(text, frac, err) {
  const s = $('status');
  s.hidden = !text; s.classList.toggle('error', !!err);
  $('status-text').textContent = text || '';
  $('bar').style.width = frac == null ? '0' : Math.round(frac * 100) + '%';
  s.querySelector('.bar').hidden = frac == null;
}

async function run() {
  if (!S.file && !S.example) { toast('Сначала выбери снимок'); return; }
  if (!document.querySelector('input[name=model]:checked')) { toast('Нет ни одной доступной модели: положи файлы *.pt в папку models'); return; }
  const fd = new FormData();
  if (S.file) { fd.append('file', S.file); if (S.mask) fd.append('mask', S.mask); } else fd.append('example', S.example);
  fd.append('params', JSON.stringify({ ...collectModelParams(), ...collectFilters() }));
  fd.append('gsd', S.gsdSource === 'default' ? '' : S.gsd);
  fd.append('gsd_source', S.gsdSource);
  const btn = $('run');
  btn.disabled = true; btn.classList.add('busy');
  setStatus('Отправляю снимок...', 0.01);
  try {
    const { job } = await api('/api/process', { method: 'POST', body: fd });
    for (;;) {
      const j = await api('/api/job/' + job);
      if (j.status === 'error') throw new Error(j.error);
      setStatus(j.message, j.progress);
      if (j.status === 'done') { applyResult(j.result); break; }
      await sleep(600);
    }
    setStatus('Готово', 1);
    setTimeout(() => { if ($('status-text').textContent === 'Готово') setStatus('', null); }, 1500);
  } catch (e) {
    setStatus(e.message, null, true);
  } finally {
    btn.disabled = false; btn.classList.remove('busy');
  }
}
$('run').addEventListener('click', run);
$('rerun-btn').addEventListener('click', run);

function applyResult(res) {
  S.job = res.job; S.filename = res.filename; S.img = res.image;
  S.gsd = res.gsd; S.gsdSource = res.gsd_source; S.fields = res.fields;
  S.excluded = new Set(); S.names = {}; S.notes = {}; S.selected = null; S.hover = null; S.calib = null;
  updateBadge();
  $('rerun-note').hidden = true;
  $('btn-line').disabled = $('btn-width').disabled = false;
  $('placeholder').hidden = true; $('output').hidden = false;
  $('notes').innerHTML = (res.notes || []).map(n => `<div class="note">${esc(n)}</div>`).join('') +
    `<div class="note ok">Модель «${esc(res.model.title)}», ${res.seconds} с, ${esc(res.device)}; модель работала на масштабе ${nf(res.work_gsd, 2)} м/пикс.</div>`;
  const stage = $('stage'), svg = $('svg');
  stage.style.width = res.image.w + 'px'; stage.style.height = res.image.h + 'px';
  svg.setAttribute('width', res.image.w); svg.setAttribute('height', res.image.h);
  svg.setAttribute('viewBox', `0 0 ${res.image.w} ${res.image.h}`);
  S.previewUrl = res.image.url + '?t=' + Date.now();
  S.views = res.views || [];
  document.querySelectorAll('#tabs button').forEach(b => {
    const v = b.dataset.view;
    b.hidden = !(['photo', 'scheme', 'orig'].includes(v) || S.views.includes(v));
  });
  renderMetrics(res);
  renderAblation();
  const photo = $('photo');
  photo.onload = () => { photo.onload = null; fit(); renderAll(); };
  S.view = 'photo';
  photo.src = S.previewUrl;
  setView('photo');
  setCompare(false);
}

/* быстрый пересчёт без повторного запуска модели */
async function refine() {
  if (!S.job) return;
  try {
    const d = await api('/api/refine', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job: S.job, gsd: S.gsd, params: collectFilters() }) });
    remapEdits(S.fields, d.fields);
    S.fields = d.fields; S.selected = null;
    renderAll();
    $('rerun-note').hidden = !d.rerun;
  } catch (e) { toast(e.message); }
}

/* Ручные правки (названия, примечания, исключения) переносятся на новые номера полей */
function inRing(pt, ring) {
  let c = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > pt[1]) !== (yj > pt[1]) && pt[0] < (xj - xi) * (pt[1] - yi) / (yj - yi) + xi) c = !c;
  }
  return c;
}
function remapEdits(oldF, newF) {
  if (!Object.keys(S.names).length && !Object.keys(S.notes).length && !S.excluded.size) return;
  const names = {}, notes = {}, excl = new Set();
  newF.forEach(nf_ => {
    const o = oldF.find(f => inRing(nf_.label, f.rings[0]));
    if (!o) return;
    if (S.names[o.id]) names[nf_.id] = S.names[o.id];
    if (S.notes[o.id]) notes[nf_.id] = S.notes[o.id];
    if (S.excluded.has(o.id)) excl.add(nf_.id);
  });
  S.names = names; S.notes = notes; S.excluded = excl;
}

/* ---------- просмотрщик: масштаб и сдвиг ---------- */
const viewer = $('viewer'), stage = $('stage');
function applyZoom() {
  const z = S.zoom;
  stage.style.transform = `translate(${z.x}px, ${z.y}px) scale(${z.k})`;
  updateCompare();
}
function fit() {
  const vw = viewer.clientWidth, vh = viewer.clientHeight, { w, h } = S.img;
  if (!w) return;
  const k = Math.min(vw / w, vh / h) * 0.98;
  S.fitK = k; S.zoom = { k, x: (vw - w * k) / 2, y: (vh - h * k) / 2 };
  applyZoom();
}
function zoomAt(mx, my, f) {
  const z = S.zoom, nk = clamp(z.k * f, S.fitK * 0.4, S.fitK * 80);
  f = nk / z.k;
  z.x = mx - (mx - z.x) * f; z.y = my - (my - z.y) * f; z.k = nk;
  applyZoom();
}
viewer.addEventListener('wheel', e => {
  e.preventDefault();
  const r = viewer.getBoundingClientRect();
  zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-e.deltaY * 0.0016));
}, { passive: false });
$('z-in').addEventListener('click', () => zoomAt(viewer.clientWidth / 2, viewer.clientHeight / 2, 1.4));
$('z-out').addEventListener('click', () => zoomAt(viewer.clientWidth / 2, viewer.clientHeight / 2, 1 / 1.4));
$('z-fit').addEventListener('click', fit);
window.addEventListener('resize', () => { if (S.job) fit(); });

function toImg(e) {
  const r = viewer.getBoundingClientRect(), z = S.zoom;
  return { x: (e.clientX - r.left - z.x) / z.k, y: (e.clientY - r.top - z.y) / z.k };
}
let drag = null;
viewer.addEventListener('pointerdown', e => {
  if (e.button !== 0 || !S.job) return;
  drag = { x: e.clientX, y: e.clientY, zx: S.zoom.x, zy: S.zoom.y, moved: false };
  viewer.setPointerCapture(e.pointerId);
});
viewer.addEventListener('pointermove', e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (!drag.moved && Math.hypot(dx, dy) > 4) { drag.moved = true; viewer.classList.add('dragging'); hideTip(); }
  if (drag.moved) { S.zoom.x = drag.zx + dx; S.zoom.y = drag.zy + dy; applyZoom(); }
});
viewer.addEventListener('pointerup', e => {
  if (!drag) return;
  const moved = drag.moved;
  drag = null; viewer.classList.remove('dragging');
  if (moved) return;
  if (S.calib) {
    S.calib.pts.push(toImg(e));
    updateCalibHint(); renderSvg();
    if (S.calib.pts.length === 2) finishCalib();
    return;
  }
  const el = document.elementFromPoint(e.clientX, e.clientY);
  const p = el && el.closest && el.closest('.fld');
  selectField(p ? +p.dataset.id : null);
});

/* ---------- схема (SVG) ---------- */
function pathD(f) {
  return f.rings.map(r => 'M' + r.map(p => p[0] + ' ' + p[1]).join('L') + 'Z').join('');
}
function labelFont() { return Math.max(S.img.w, S.img.h) / 70 * S.labelSize / 100; }
function labelLines(f, fs) {
  const v = vals(f), w = f.width_px, all = S.labels.all, L = [];
  if (S.labels.num && (all || w >= fs * 1.3)) L.push([`№${f.id}`, true]);
  if (S.labels.area && (all || w >= fs * 3.6)) L.push([fmtArea(v.a), false]);
  if (S.labels.perim && (all || w >= fs * 5)) L.push(['P ' + fmtPerim(v.p), false]);
  return L;
}
function niceLength(m) {
  const e = Math.pow(10, Math.floor(Math.log10(m)));
  for (const k of [5, 2, 1]) if (k * e <= m) return k * e;
  return e;
}

/* mode: ui — для экрана (цвета из темы), print — белая схема для файла, photo — контуры для фото-файла */
function svgInner(mode) {
  const W = S.img.w, H = S.img.h, ui = mode === 'ui';
  const P = ui ? { stroke: 'var(--stroke)', label: 'var(--label)', halo: 'var(--halo)' }
    : mode === 'print' ? { stroke: '#1c2420', label: '#1c2420', halo: '#ffffff' }
      : { stroke: '#ffe066', label: '#ffffff', halo: '#000000' };
  const schemeLike = mode === 'print' || (ui && S.view === 'scheme');
  const fillOp = schemeLike ? (ui ? 0.85 - 0.6 * S.opacity / 100 : 0.85) : 0.22;
  const sw = ui ? 1.6 : Math.max(1, Math.max(W, H) / 900);
  const nonScaling = ui ? ' vector-effect="non-scaling-stroke"' : '';
  const fs = labelFont();
  let out = mode === 'print' ? `<rect width="${W}" height="${H}" fill="#ffffff"/>` : '';

  for (const f of S.fields) {
    const off = S.excluded.has(f.id);
    if (off && !ui) continue;
    out += `<path class="fld${off ? ' ex' : ''}" data-id="${f.id}" d="${pathD(f)}" fill-rule="evenodd" ` +
      `fill="${colorOf(f)}" fill-opacity="${fillOp}" stroke="${P.stroke}" stroke-width="${sw}" stroke-linejoin="round"${nonScaling}/>`;
  }
  const txt = (x, y, lines) => {
    const y0 = y - (lines.length - 1) * 0.6 * fs + 0.35 * fs;
    return `<text x="${x}" y="${y0}" text-anchor="middle" font-size="${fs}" fill="${P.label}" stroke="${P.halo}" ` +
      `stroke-width="${fs * 0.3}" stroke-linejoin="round" paint-order="stroke" pointer-events="none">` +
      lines.map(([t, b], i) => `<tspan x="${x}" dy="${i ? fs * 1.2 : 0}"${b ? ' font-weight="700"' : ''}>${esc(t)}</tspan>`).join('') + '</text>';
  };
  for (const f of S.fields) {
    if (S.excluded.has(f.id)) continue;
    const lines = labelLines(f, fs);
    if (lines.length) out += txt(f.label[0], f.label[1], lines);
  }
  // масштабная линейка
  if (S.gsd > 0) {
    const m = niceLength(W * S.gsd * 0.2), len = m / S.gsd, x = W * 0.03, y = H - H * 0.04, t = fs * 0.35;
    out += `<g pointer-events="none" stroke="${P.stroke}" stroke-width="${Math.max(2, fs * 0.12)}" fill="none">` +
      `<path d="M${x} ${y}H${x + len}M${x} ${y - t}V${y + t}M${x + len} ${y - t}V${y + t}"/></g>` +
      `<text x="${x}" y="${y - fs * 0.55}" font-size="${fs}" fill="${P.label}" stroke="${P.halo}" stroke-width="${fs * 0.3}" ` +
      `paint-order="stroke" stroke-linejoin="round" pointer-events="none">${nf(m, 0)} м</text>`;
  }
  if (ui && S.calib && S.calib.pts.length) {
    const r = fs * 0.3, pts = S.calib.pts;
    out += '<g pointer-events="none" stroke="#e11d48" fill="#e11d48">' +
      (pts.length === 2 ? `<line x1="${pts[0].x}" y1="${pts[0].y}" x2="${pts[1].x}" y2="${pts[1].y}" stroke-width="${r * 0.7}"/>` : '') +
      pts.map(p => `<circle cx="${p.x}" cy="${p.y}" r="${r}"/>`).join('') + '</g>';
  }
  return out;
}
const RASTER = ['lines', 'boundary', 'gt', 'errors', 'orig'];
function renderSvg() {
  if (!S.job) return;
  const raster = RASTER.includes(S.view);
  $('svg').style.display = raster ? 'none' : '';
  if (!raster) $('svg').innerHTML = svgInner('ui');
  $('photo').style.opacity = S.view === 'scheme' ? S.opacity / 100 : 1;
  if (S.selected != null && !raster) markSel();
}

function setView(v) {
  S.view = v;
  document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.view === v));
  $('opacity-wrap').hidden = v !== 'scheme';
  const url = (v === 'orig' || !RASTER.includes(v)) ? S.previewUrl : `/api/view/${S.job}/${v}`;
  if (S.job && $('photo').getAttribute('src') !== url) $('photo').src = url;
  ['lines', 'boundary', 'gt', 'errors'].forEach(k => { $('legend-' + k).hidden = v !== k; });
  renderSvg();
}

/* шторка «до / после»: слева текущий вид, справа исходное фото */
function setCompare(on) {
  S.compare = !!on;
  $('compare').checked = S.compare;
  ['cmp', 'handle', 'corner-left', 'corner-right'].forEach(id => { $(id).hidden = !S.compare; });
  if (S.compare) {
    $('cmp').src = S.previewUrl;
    S.cmpX = viewer.clientWidth / 2;
    updateCompare();
  }
}
function updateCompare() {
  if (!S.compare) return;
  const z = S.zoom, px = clamp((S.cmpX - z.x) / z.k, 0, S.img.w);
  $('cmp').style.clipPath = `inset(0 0 0 ${px}px)`;
  $('handle').style.left = S.cmpX + 'px';
}
$('compare').addEventListener('change', e => setCompare(e.target.checked));
$('handle').addEventListener('pointerdown', e => {
  e.stopPropagation(); e.preventDefault();
  const h = $('handle');
  h.setPointerCapture(e.pointerId);
  const move = ev => {
    const r = viewer.getBoundingClientRect();
    S.cmpX = clamp(ev.clientX - r.left, 0, r.width);
    updateCompare();
  };
  const up = () => { h.removeEventListener('pointermove', move); h.removeEventListener('pointerup', up); };
  h.addEventListener('pointermove', move);
  h.addEventListener('pointerup', up);
});

/* метрики по эталону */
const METRICS = [
  ['iou', 'IoU (поле)', 'Пересечение найденных полей с эталонными, делённое на их объединение. 1 — идеально.', 3],
  ['dice', 'Dice', '2 × пересечение / сумма площадей. Похож на IoU, мягче штрафует ошибки.', 3],
  ['pixel_accuracy', 'Pixel Accuracy', 'Доля всех пикселей снимка, верно отнесённых к «поле» / «не поле».', 3],
  ['mean_pixel_accuracy', 'Mean Pixel Accuracy', 'Среднее из двух долей: верно найденные пиксели поля и верно найденные пиксели «не поля». Не обманывается, если поля на снимке много.', 3],
  ['precision', 'Точность (Precision)', 'Какая доля того, что модель назвала полем, действительно поле по эталону. Низкая — много лишнего.', 3],
  ['recall', 'Полнота (Recall)', 'Какая доля эталонных полей найдена моделью. Низкая — много пропущенного.', 3],
  ['bf1', 'Boundary F1', 'Насколько точно найдены границы отдельных полей, включая межи: граница засчитывается, если лежит не дальше допуска (2 пикс.) от эталонной.', 3],
  ['bf_precision', 'Точность границ', 'Доля найденных границ, которые совпали с эталонными (в пределах допуска).', 3],
  ['bf_recall', 'Полнота границ', 'Доля эталонных границ, которые модель нашла (в пределах допуска).', 3],
  ['hd_m', 'Хаусдорф, м', 'Самое большое отклонение найденной границы от эталонной (худшее место на снимке). Меньше — лучше.', 1],
  ['hd95_m', 'HD95, м', 'То же, но 95-й перцентиль: худшие 5 % точек отброшены. Меньше — лучше.', 1],
];
function renderMetrics(res) {
  const m = res.metrics;
  $('metrics-block').hidden = !m;
  $('no-metrics').hidden = !!m;
  if (!m) return;
  $('metrics-sub').textContent = m.fields_true != null ? `· полей найдено ${m.fields_pred}, в эталоне ${m.fields_true}` : '';
  $('metrics').innerHTML = METRICS.filter(([k]) => m[k] != null).map(([k, name, help, d]) =>
    `<div class="metric" title="${esc(help)}"><b>${nf(m[k], d)}</b><span>${esc(name)}</span></div>`).join('');
}

/* таблица сравнения моделей (results/ablation.json) */
const ABL_COLS = [
  ['iou', 'IoU', 1, 4], ['pixel_accuracy', 'Pixel Acc.', 1, 4], ['mean_pixel_accuracy', 'Mean PA', 1, 4],
  ['dice', 'Dice', 1, 4], ['precision', 'Точность', 1, 4], ['recall', 'Полнота', 1, 4],
  ['bf1', 'Boundary F1', 1, 4], ['bf_precision', 'Точность границ', 1, 4], ['bf_recall', 'Полнота границ', 1, 4],
  ['hd_m', 'Хаусдорф, м', -1, 2], ['hd95_m', 'HD95, м', -1, 2], ['ms_per_tile', 'Время, мс/фрагм.', -1, 0],
];
function renderAblation() {
  const a = S.ablation;
  $('ablation').hidden = !a || !a.rows.length;
  if (!a || !a.rows.length) return;
  $('ablation-sub').textContent = '';
  $('ablation-sub').hidden = true;
  const cols = ABL_COLS.filter(([k]) => a.rows.some(r => r[k] != null));
  const best = {};
  cols.forEach(([k, , dir]) => {
    const v = a.rows.map(r => r[k]).filter(x => x != null);
    best[k] = v.length ? (dir > 0 ? Math.max(...v) : Math.min(...v)) : null;
  });
  const cur = (document.querySelector('input[name=model]:checked') || {}).value;
  const multi = false;   // число запусков и разброс на сайте не показываются
  const head = `<thead><tr><th>Модель</th><th class="r">Параметров</th>${multi ? '<th class="r" title="Сколько раз модель обучалась с разными начальными значениями (seed)">Запусков</th>' : ''}${cols.map(([k, n, dir]) =>
    `<th class="r" title="${esc((METRICS.find(x => x[0] === k) || [, , ''])[2])}">${esc(n)} ${dir > 0 ? '↑' : '↓'}</th>`).join('')}</tr></thead>`;
  const body = a.rows.map(r => `<tr class="${r.variant === cur ? 'cur' : ''}"><td>${esc(r.title)}</td>
    <td class="r">${r.params ? nf(r.params, 0) : '—'}</td>${multi ? `<td class="r">${r.n_runs || 1}</td>` : ''}${cols.map(([k, , , d]) => {
      const sd = null;
      return `<td class="r ${r[k] != null && r[k] === best[k] ? 'best' : ''}">${r[k] == null ? '—' : nf(r[k], d)}${sd ? `<small class="sd">± ${nf(sd, d)}</small>` : ''}</td>`;
    }).join('')}</tr>`).join('');
  $('ablation-table').innerHTML = head + '<tbody>' + body + '</tbody>';
}
document.querySelectorAll('.tabs button').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
$('opacity-wrap').hidden = true;
$('d-opacity').addEventListener('input', e => { S.opacity = +e.target.value; renderSvg(); });

/* подписи и единицы */
[['d-num', 'num'], ['d-area', 'area'], ['d-perim', 'perim'], ['d-all', 'all']].forEach(([id, k]) =>
  $(id).addEventListener('change', e => { S.labels[k] = e.target.checked; renderSvg(); }));
$('d-size').addEventListener('input', e => { S.labelSize = +e.target.value; renderSvg(); });
$('d-unit').addEventListener('change', e => { S.unit = e.target.value; renderAll(); });

/* ---------- выбор и подсветка ---------- */
const tip = $('tip');
function hideTip() { tip.hidden = true; }
function markSel() {
  document.querySelectorAll('.fld.sel,#tbody tr.sel').forEach(e => e.classList.remove('sel'));
  if (S.selected == null) return;
  const p = document.querySelector(`.fld[data-id="${S.selected}"]`); if (p) p.classList.add('sel');
  const r = document.querySelector(`#tbody tr[data-id="${S.selected}"]`); if (r) { r.classList.add('sel'); r.scrollIntoView({ block: 'nearest' }); }
}
function selectField(id) { S.selected = id; markSel(); }
function setHover(id) {
  document.querySelectorAll('.fld.hover,#tbody tr.hover').forEach(e => e.classList.remove('hover'));
  S.hover = id;
  if (id == null) return;
  const p = document.querySelector(`.fld[data-id="${id}"]`); if (p) p.classList.add('hover');
  const r = document.querySelector(`#tbody tr[data-id="${id}"]`); if (r) r.classList.add('hover');
}
function tipFor(f) {
  const v = vals(f), name = S.names[f.id] || `Участок ${f.id}`;
  return `<b>№${f.id} · ${esc(name)}</b><br>Площадь: ${fmtArea(v.a)}<br>Периметр: ${fmtPerim(v.p)}` +
    (f.border ? '<br><i>обрезано краем кадра</i>' : '');
}
$('svg').addEventListener('mouseover', e => {
  const p = e.target.closest('.fld');
  if (!p || drag || S.calib) return;
  const f = S.fields.find(x => x.id === +p.dataset.id);
  setHover(+p.dataset.id);
  tip.innerHTML = tipFor(f); tip.hidden = false;
});
$('svg').addEventListener('mouseout', e => { if (e.target.closest('.fld')) { setHover(null); hideTip(); } });
viewer.addEventListener('mousemove', e => {
  if (tip.hidden) return;
  const r = viewer.getBoundingClientRect();
  tip.style.left = Math.min(e.clientX - r.left + 14, r.width - tip.offsetWidth - 6) + 'px';
  tip.style.top = Math.min(e.clientY - r.top + 14, r.height - tip.offsetHeight - 6) + 'px';
});
function zoomTo(id) {
  const f = S.fields.find(x => x.id === id); if (!f) return;
  const xs = f.rings[0].map(p => p[0]), ys = f.rings[0].map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const vw = viewer.clientWidth, vh = viewer.clientHeight;
  const k = clamp(Math.min(vw / (x1 - x0), vh / (y1 - y0)) * 0.7, S.fitK * 0.5, S.fitK * 80);
  S.zoom = { k, x: vw / 2 - (x0 + x1) / 2 * k, y: vh / 2 - (y0 + y1) / 2 * k };
  applyZoom();
}

/* ---------- сводка и таблица ---------- */
/* уверенность модели по снимку: средняя вероятность «поле» внутри участков, взвешенная по площади */
function kConf(use, v) {
  if (!use.length) return '';
  const total = v.reduce((s, x) => s + x.a, 0) || 1;
  const c = use.reduce((s, f, i) => s + f.score * v[i].a, 0) / total;
  const low = use.reduce((m, f) => (f.score < m.score ? f : m), use[0]);
  return `<div class="kpi" title="Средняя вероятность «поле», которую сеть выдала внутри найденных участков (с весом по площади). 1,00 — модель полностью уверена, 0,50 — сомневается. По каждому участку — столбец «Увер.» в таблице.">` +
    `<b>${nf(c, 2)}</b><span>уверенность модели</span><small>мин.: №${low.id} — ${nf(low.score, 2)}</small></div>`;
}
function renderKpis() {
  const use = included(), v = use.map(vals);
  const total = v.reduce((s, x) => s + x.a, 0), per = v.reduce((s, x) => s + x.p, 0);
  const mean = use.length ? total / use.length : 0;
  const mn = use.length ? Math.min(...v.map(x => x.a)) : 0, mx = use.length ? Math.max(...v.map(x => x.a)) : 0;
  const k = (b, label, small) => `<div class="kpi"><b>${b}</b><span>${label}</span>${small ? `<small>${small}</small>` : ''}</div>`;
  $('kpis').innerHTML =
    k(use.length, 'участков', S.excluded.size ? `исключено вручную: ${S.excluded.size}` : '') +
    k(fmtArea(total), 'общая площадь', S.unit === 'ga' ? nf(total, 0) + ' м²' : nf(total / 1e4, 2) + ' га') +
    k(fmtArea(mean), 'средняя площадь', use.length ? `от ${fmtArea(mn)} до ${fmtArea(mx)}` : '') +
    k(fmtPerim(per), 'суммарный периметр') +
    k(nf(S.gsd, 3) + ' м', 'размер пикселя', SOURCE_TEXT[S.gsdSource]) +
    kConf(use, v);
}

function sortedRows() {
  const key = S.sort.key, d = S.sort.dir;
  const total = included().reduce((s, f) => s + vals(f).a, 0) || 1;
  const rows = S.fields.map(f => { const v = vals(f); return { f, a: v.a, p: v.p, share: S.excluded.has(f.id) ? 0 : v.a / total * 100 }; });
  const get = { id: r => r.f.id, area: r => r.a, perim: r => r.p, share: r => r.share, score: r => r.f.score }[key];
  rows.sort((x, y) => (get(x) - get(y)) * d);
  return rows;
}
function renderTable() {
  $('tbody').innerHTML = sortedRows().map(({ f, a, p, share }) => {
    const off = S.excluded.has(f.id);
    return `<tr data-id="${f.id}" class="${off ? 'off' : ''}">
      <td class="c-ck"><input type="checkbox" data-ck ${off ? '' : 'checked'} aria-label="Включить участок ${f.id} в отчёт"></td>
      <td><span class="dot" style="background:${colorOf(f)}"></span>${f.id}${f.border ? '<span class="tag" title="Поле обрезано краем кадра: площадь неполная">край</span>' : ''}</td>
      <td><input type="text" data-name value="${esc(S.names[f.id] || '')}" placeholder="Участок ${f.id}" aria-label="Название участка ${f.id}"></td>
      <td class="r">${fmtArea(a)}</td><td class="r">${fmtPerim(p)}</td>
      <td class="r">${off ? '—' : nf(share, 1) + ' %'}</td><td class="r">${nf(f.score, 2)}</td>
      <td class="c-note"><input type="text" data-note value="${esc(S.notes[f.id] || '')}" placeholder="Примечание" aria-label="Примечание к участку ${f.id}"></td></tr>`;
  }).join('') || '<tr><td colspan="8" style="padding:18px;color:var(--muted)">Полей не найдено. Попробуй снизить порог уверенности, уменьшить минимальную площадь или выбрать другую модель.</td></tr>';
  const use = included(), v = use.map(vals);
  $('tfoot').innerHTML = `<tr><td></td><td colspan="2">Итого: ${use.length}</td><td class="r">${fmtArea(v.reduce((s, x) => s + x.a, 0))}</td>
    <td class="r">${fmtPerim(v.reduce((s, x) => s + x.p, 0))}</td><td class="r">${use.length ? '100 %' : ''}</td><td></td><td></td></tr>`;
  document.querySelectorAll('#table th[data-sort]').forEach(th => {
    const on = th.dataset.sort === S.sort.key;
    th.classList.toggle('sorted', on); th.classList.toggle('asc', on && S.sort.dir === 1);
  });
  markSel();
}
function renderAll() { if (!S.job) return; renderSvg(); renderKpis(); renderTable(); }

$('table').querySelector('thead').addEventListener('click', e => {
  const th = e.target.closest('th[data-sort]'); if (!th) return;
  S.sort = { key: th.dataset.sort, dir: S.sort.key === th.dataset.sort ? -S.sort.dir : (th.dataset.sort === 'id' ? 1 : -1) };
  renderTable();
});
const tbody = $('tbody');
tbody.addEventListener('change', e => {
  if (!e.target.matches('[data-ck]')) return;
  const id = +e.target.closest('tr').dataset.id;
  if (e.target.checked) S.excluded.delete(id); else S.excluded.add(id);
  renderAll();
});
tbody.addEventListener('input', e => {
  const id = +e.target.closest('tr').dataset.id, v = e.target.value;
  if (e.target.matches('[data-name]')) { if (v.trim()) S.names[id] = v; else delete S.names[id]; }
  if (e.target.matches('[data-note]')) { if (v.trim()) S.notes[id] = v; else delete S.notes[id]; }
});
tbody.addEventListener('click', e => {
  if (e.target.closest('input')) return;
  const tr = e.target.closest('tr'); if (tr && tr.dataset.id) selectField(+tr.dataset.id);
});
tbody.addEventListener('dblclick', e => { const tr = e.target.closest('tr'); if (tr && tr.dataset.id) zoomTo(+tr.dataset.id); });
tbody.addEventListener('mouseover', e => { const tr = e.target.closest('tr'); setHover(tr && tr.dataset.id ? +tr.dataset.id : null); });
tbody.addEventListener('mouseleave', () => setHover(null));
$('t-all').addEventListener('click', () => { S.excluded.clear(); renderAll(); });
$('t-none').addEventListener('click', () => { S.excluded = new Set(S.fields.map(f => f.id)); renderAll(); });

/* ---------- отчёты ---------- */
function reportState() {
  return {
    gsd: S.gsd, gsd_source: S.gsdSource, excluded: [...S.excluded], names: S.names, notes: S.notes,
    object_name: $('r-object').value, operator: $('r-operator').value, comment: $('r-comment').value,
    unit: S.unit, labels: { num: S.labels.num, area: S.labels.area, perim: S.labels.perim },
  };
}
function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
function nameFrom(cd, fallback) {
  if (!cd) return fallback;
  const m = /filename\*=UTF-8''([^;]+)/i.exec(cd) || /filename="?([^";]+)"?/i.exec(cd);
  try { return m ? decodeURIComponent(m[1]) : fallback; } catch (e) { return fallback; }
}
async function exportReport(fmt, btn) {
  btn.classList.add('busy'); btn.disabled = true;
  try {
    const r = await fetch('/api/report/' + fmt, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job: S.job, state: reportState() }) });
    if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error || `Ошибка сервера (${r.status})`); }
    download(await r.blob(), nameFrom(r.headers.get('Content-Disposition'), 'otchet.' + fmt));
  } catch (e) { toast(e.message); } finally { btn.classList.remove('busy'); btn.disabled = false; }
}
document.querySelectorAll('[data-export]').forEach(b => b.addEventListener('click', () => exportReport(b.dataset.export, b)));

const stem = () => (S.filename || 'snimok').replace(/\.[^.]+$/, '').replace(/[^\w\-а-яё]+/gi, '_').slice(0, 40);
function svgFile(mode) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${S.img.w} ${S.img.h}" width="${S.img.w}" height="${S.img.h}" ` +
    `font-family="Segoe UI, Arial, sans-serif">${svgInner(mode)}</svg>`;
}
$('x-svg').addEventListener('click', () => download(new Blob([svgFile('print')], { type: 'image/svg+xml' }), `shema_${stem()}.svg`));

function loadImage(src) {
  return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
}
async function exportPng(mode, name, btn) {
  btn.classList.add('busy'); btn.disabled = true;
  try {
    const sc = Math.min(2, 4096 / Math.max(S.img.w, S.img.h));
    const cv = document.createElement('canvas');
    cv.width = Math.round(S.img.w * sc); cv.height = Math.round(S.img.h * sc);
    const ctx = cv.getContext('2d');
    if (mode === 'photo') ctx.drawImage(await loadImage(S.previewUrl), 0, 0, cv.width, cv.height);
    const url = URL.createObjectURL(new Blob([svgFile(mode)], { type: 'image/svg+xml' }));
    ctx.drawImage(await loadImage(url), 0, 0, cv.width, cv.height);
    URL.revokeObjectURL(url);
    cv.toBlob(b => { download(b, name); btn.classList.remove('busy'); btn.disabled = false; }, 'image/png');
  } catch (e) { toast('Не удалось сохранить картинку'); btn.classList.remove('busy'); btn.disabled = false; }
}
$('x-png').addEventListener('click', e => exportPng('print', `shema_${stem()}.png`, e.currentTarget));
$('x-photo').addEventListener('click', e => exportPng('photo', `foto_s_konturami_${stem()}.png`, e.currentTarget));

/* ---------- старт ---------- */
updateBadge();
loadModels().catch(e => toast('Не удалось загрузить список моделей: ' + e.message));
loadExamples();
