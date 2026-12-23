// ======================== Navigation & Visuals ========================

let currentPage = 'login';

const PAGE_MOOD = {
  login: {
    tag: 'waifu',
    accent: '#ff6fb5',
    soft: 'rgba(67,217,255,0.2)',
    fallback: 'linear-gradient(135deg, rgba(255,111,181,0.24), rgba(67,217,255,0.16))',
  },
  basic: {
    tag: 'maid',
    accent: '#43d9ff',
    soft: 'rgba(88,230,185,0.18)',
    fallback: 'linear-gradient(135deg, rgba(67,217,255,0.24), rgba(88,230,185,0.16))',
  },
  persona: {
    tag: 'waifu',
    accent: '#ff7ac8',
    soft: 'rgba(124,92,255,0.18)',
    fallback: 'linear-gradient(135deg, rgba(255,122,200,0.24), rgba(124,92,255,0.16))',
  },
  advanced: {
    tag: 'uniform',
    accent: '#ffd166',
    soft: 'rgba(255,111,181,0.18)',
    fallback: 'linear-gradient(135deg, rgba(255,209,102,0.24), rgba(255,111,181,0.16))',
  },
  monitor: {
    tag: 'waifu',
    accent: '#58e6b9',
    soft: 'rgba(67,217,255,0.18)',
    fallback: 'linear-gradient(135deg, rgba(88,230,185,0.22), rgba(67,217,255,0.16))',
  },
  asr: {
    tag: 'waifu',
    accent: '#ff8d70',
    soft: 'rgba(255,209,102,0.16)',
    fallback: 'linear-gradient(135deg, rgba(255,141,112,0.22), rgba(255,209,102,0.16))',
  },
};

const LITE_MOTION_STORAGE_KEY = 'live_bot_lite_motion';
const animeImageCache = {};
const LOCAL_ANIME_IMAGES = {
  background: [
    '/static/anime_local/bg_local_1.jpg',
    '/static/anime_local/bg_local_2.jpg',
    '/static/anime_local/bg_local_3.jpg',
  ],
  hero: [
    '/static/anime_local/hero_local_1.jpg',
    '/static/anime_local/hero_local_2.jpg',
    '/static/anime_local/bg_local_1.jpg',
  ],
  portrait: [
    '/static/anime_local/portrait_local_1.jpg',
    '/static/logo/pipi.jpg',
  ],
};

function isLiteMotionEnabled() {
  return document.body.classList.contains('lite-motion');
}

function applyLiteMotion(enabled, persist = true) {
  const active = Boolean(enabled);
  document.body.classList.toggle('lite-motion', active);
  const btn = document.getElementById('btn-lite-motion');
  if (btn) {
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    const textEl = btn.querySelector('.lite-motion-text');
    if (textEl) textEl.textContent = active ? '精简动效 · 开' : '精简动效';
  }
  if (persist) {
    try {
      localStorage.setItem(LITE_MOTION_STORAGE_KEY, active ? '1' : '0');
    } catch (e) {
      // Ignore storage failures in restricted contexts.
    }
  }
}

function initLiteMotion() {
  let saved = null;
  try {
    saved = localStorage.getItem(LITE_MOTION_STORAGE_KEY);
  } catch (e) {
    saved = null;
  }
  if (saved === '1' || saved === '0') {
    applyLiteMotion(saved === '1', false);
    return;
  }
  const prefersReduced = typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  applyLiteMotion(prefersReduced, false);
}

function toggleLiteMotion() {
  const next = !isLiteMotionEnabled();
  applyLiteMotion(next, true);
  toast(next ? '已开启精简动效（降低挂机 GPU 占用）' : '已恢复完整二次元动效', 'info');
}

function toggleSiteFooter() {
  const details = document.getElementById('site-footer-details');
  const toggleBtn = document.getElementById('btn-footer-toggle');
  if (!details || !toggleBtn) return;
  const expanded = details.hasAttribute('hidden');
  if (expanded) details.removeAttribute('hidden');
  else details.setAttribute('hidden', '');
  toggleBtn.setAttribute('aria-expanded', expanded ? 'true' : 'false');
  toggleBtn.textContent = expanded ? '收起详情' : '展开详情';
}

function pickLocalAnime(role) {
  const pool = LOCAL_ANIME_IMAGES[role] || LOCAL_ANIME_IMAGES.hero;
  return pool[Math.floor(Math.random() * pool.length)];
}

function cssUrl(url) {
  return `url("${String(url).replace(/["\\]/g, '')}")`;
}

function normalizeImageUrl(url) {
  if (!url) return '';
  if (url.startsWith('//')) return 'https:' + url;
  return url;
}

function imageFromPayload(data) {
  if (!data) return '';
  if (typeof data === 'string') return normalizeImageUrl(data);
  const nested = data.data && typeof data.data === 'object' ? data.data : {};
  return normalizeImageUrl(
    data.data_url ||
    data.local_url ||
    data.imgurl ||
    data.url ||
    data.image ||
    nested.data_url ||
    nested.imgurl ||
    nested.url ||
    nested.image ||
    ''
  );
}

async function fetchJsonImage(url, sourceName) {
  const resp = await fetch(url, {
    headers: { Accept: 'application/json' },
    cache: 'no-store',
  });
  if (!resp.ok) throw new Error(`${sourceName} request failed`);
  return imageFromPayload(await resp.json());
}

async function fetchDomesticAnimeImage(role) {
  const layout = role === 'portrait' ? 'mobile' : 'pc';
  const zhuqiyType = role === 'portrait' ? 'mb' : 'pc';
  const tomysSize = role === 'portrait' ? 'small' : 'large';
  const providers = [
    async () => `https://rimg.zhuqiy.top/api/random?type=${zhuqiyType}&t=${Date.now()}`,
    () => fetchJsonImage(`https://api.tomys.top/api/acgimg?return=json&size=${tomysSize}`, 'api.tomys.top'),
    () => fetchJsonImage('https://api.mtyqx.cn/api/random.php?return=json', 'api.mtyqx.cn'),
    () => fetchJsonImage(`https://imgapi.cn/api.php?zd=${layout}&fl=dongman&gs=json`, 'imgapi.cn'),
  ];

  for (const provider of providers) {
    try {
      const imageUrl = await provider();
      if (imageUrl) return imageUrl;
    } catch (e) {
      // Try the next domestic source.
    }
  }
  return pickLocalAnime(role);
}

async function fetchAnimeImage(tag, options = {}) {
  const safeTag = tag || 'waifu';
  const role = options.role || 'hero';
  const nonce = `${Date.now()}-${Math.random().toString(16).slice(2)}`;

  try {
    const localResp = await fetch(`/api/anime/image?tag=${encodeURIComponent(safeTag)}&role=${encodeURIComponent(role)}&nonce=${nonce}`, {
      headers: { Accept: 'application/json' },
      cache: 'no-store',
    });
    if (localResp.ok) {
      const localData = await localResp.json();
      if (localData && localData.ok && (localData.data_url || localData.local_url || localData.url)) {
        return localData.data_url || localData.local_url || localData.url;
      }
    }
  } catch (e) {
    // Static previews do not have the FastAPI endpoint; fall through to local assets.
  }

  return pickLocalAnime(role);
}

function setAnimeVisual(imageUrl) {
  if (!imageUrl) return;
  document.documentElement.style.setProperty('--hero-image', cssUrl(imageUrl));

  document.querySelectorAll('.hero-portrait').forEach(frame => {
    const img = frame.querySelector('.hero-anime-img');
    if (!img) return;
    frame.classList.remove('loaded');
    img.onload = () => frame.classList.add('loaded');
    img.onerror = () => frame.classList.remove('loaded');
    img.src = imageUrl;
  });
}

async function hydrateBackgroundAnime() {
  const fallbackImage = pickLocalAnime('background');
  document.documentElement.style.setProperty('--app-bg-image', cssUrl(fallbackImage));
  document.body.classList.add('has-anime-bg');
  if (isLiteMotionEnabled()) return;

  try {
    const imageUrl = await fetchAnimeImage('waifu', { fresh: true, role: 'background' });
    if (!imageUrl) return;
    document.documentElement.style.setProperty('--app-bg-image', cssUrl(imageUrl));
    document.body.classList.add('has-anime-bg');
  } catch (e) {
    document.body.classList.remove('has-anime-bg');
  }
}

async function applyAnimeMood(page) {
  const mood = PAGE_MOOD[page] || PAGE_MOOD.login;
  document.documentElement.style.setProperty('--mood-accent', mood.accent);
  document.documentElement.style.setProperty('--mood-soft', mood.soft);
  document.documentElement.style.setProperty('--hero-image', mood.fallback);

  if (!animeImageCache[page]) {
    animeImageCache[page] = pickLocalAnime('hero');
  }
  setAnimeVisual(animeImageCache[page]);
}

async function hydrateSidebarAnime() {
  const img = document.getElementById('sidebar-anime-img');
  if (!img) return;
  img.onload = () => img.closest('.sidebar-art')?.classList.add('loaded');
  img.onerror = () => img.closest('.sidebar-art')?.classList.remove('loaded');
  img.src = pickLocalAnime('portrait');
  if (isLiteMotionEnabled()) return;

  try {
    const imageUrl = await fetchAnimeImage('waifu', { role: 'portrait' });
    if (!imageUrl) return;
    img.src = imageUrl;
  } catch (e) {
    // Keep local portrait already rendered.
  }
}

document.querySelectorAll('.nav-item').forEach(btn => {
  btn.addEventListener('click', () => switchPage(btn.dataset.page));
});

function switchPage(page) {
  const previousPage = currentPage;
  currentPage = page;
  if (previousPage === 'monitor' && page !== 'monitor') cancelMonitorReconnect();
  document.querySelectorAll('.nav-item').forEach(b => b.classList.remove('active'));
  document.querySelector(`.nav-item[data-page="${page}"]`)?.classList.add('active');
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.getElementById(`page-${page}`)?.classList.add('active');
  applyAnimeMood(page);

  if (page === 'basic' || page === 'persona' || page === 'advanced') {
    if (!configLoaded || !configDirty) loadConfig();
  }
  if (page === 'monitor') {
    updateMonitorButtons();
    connectMonitorWS();
    if (monitorSplitAsr) {
      connectAsrWS();
      syncMonitorSubtitlePane();
    }
  }
  if (page === 'asr') {
    updateAsrControls();
    connectAsrWS();
    if (!asrDiagChecked) fetchAsrDiagnostics();
  }
}


// ======================== Toast ========================

function toast(msg, level) {
  const el = document.createElement('div');
  el.className = `toast ${level || 'info'}`;
  el.textContent = msg;
  const container = document.getElementById('toast-container');
  container.appendChild(el);
  setTimeout(() => { el.remove(); }, 2600);
}


// ======================== QR Login ========================

let qrPollTimer = null;
let qrCodeInstance = null;

async function getQRCode() {
  const btn = document.getElementById('btn-get-qr');
  btn.disabled = true;
  btn.textContent = '正在生成...';

  if (qrPollTimer) { clearInterval(qrPollTimer); qrPollTimer = null; }

  const qrcodeEl = document.getElementById('qrcode');
  qrcodeEl.innerHTML = '';
  qrCodeInstance = null;

  try {
    const resp = await fetch('/api/qr/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
    });
    const data = await resp.json();

    if (!data.ok) {
      toast('生成二维码失败: ' + data.error, 'error');
      btn.disabled = false;
      btn.textContent = '获取登录二维码';
      return;
    }

    document.getElementById('qr-empty').style.display = 'none';
    document.getElementById('qr-active').style.display = 'flex';
    qrCodeInstance = new QRCode(qrcodeEl, {
      text: data.url, width: 200, height: 200,
      colorDark: '#000000', colorLight: '#ffffff',
    });

    const statusEl = document.getElementById('qr-status');
    statusEl.textContent = '等待扫码...';
    statusEl.className = 'qr-state waiting';

    btn.textContent = '刷新二维码';
    btn.disabled = false;

    qrPollTimer = setInterval(() => pollQRStatus(data.qrcode_key), 2000);

  } catch (e) {
    toast('网络错误: ' + e.message, 'error');
    btn.disabled = false;
    btn.textContent = '获取登录二维码';
  }
}

async function pollQRStatus(qrcodeKey) {
  try {
    const resp = await fetch('/api/qr/poll', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ qrcode_key: qrcodeKey }),
    });
    const data = await resp.json();

    if (!data.ok) { toast('轮询失败: ' + data.error, 'error'); stopQRPoll(); return; }

    const statusEl = document.getElementById('qr-status');

    if (data.status === 'success') {
      stopQRPoll();
      statusEl.textContent = '✓ 登录成功';
      statusEl.className = 'qr-state success';

      const cookieRaw = data.cookie_raw || '';
      document.getElementById('login-cookie').value = cookieRaw;
      document.getElementById('login-state').textContent = '已登录 ' + cookieRaw.slice(0, 30) + '…';

      const match = cookieRaw.match(/bili_jct=([^;]+)/);
      const biliJct = match ? match[1] : '';
      document.getElementById('cfg-cookie_raw').value = cookieRaw;
      document.getElementById('cfg-bili_jct').value = biliJct;
      setConfigDirty(true);

      toast('登录成功！Cookie 已自动填充', 'success');
      setTimeout(() => switchPage('basic'), 800);

    } else if (data.status === 'scanned') {
      statusEl.textContent = '已扫码 · 请在手机上确认';
      statusEl.className = 'qr-state scanned';
    } else if (data.status === 'expired') {
      stopQRPoll();
      statusEl.textContent = '二维码已过期';
      statusEl.className = 'qr-state expired';
      toast('二维码已过期，请重新获取', 'error');
    } else {
      statusEl.textContent = '等待扫码...';
      statusEl.className = 'qr-state waiting';
    }
  } catch (e) {
    console.error('Poll error:', e);
  }
}

function stopQRPoll() {
  if (qrPollTimer) { clearInterval(qrPollTimer); qrPollTimer = null; }
}


// ======================== Config & Custom Select ========================

const CONFIG_KEYS = [
  'deepseek_base_url', 'deepseek_model',
  'deepseek_thinking_enabled', 'deepseek_reasoning_effort',
  'deepseek_timeout_sec', 'deepseek_max_tokens',
  'persona_user_prompt', 'active_api_key_profile',
  'room_id', 'cookie_raw', 'bili_jct',
  'trigger_new_danmaku_count', 'use_latest_n_danmaku',
  'send_min_gap_sec', 'send_jitter_sec', 'max_backoff_sec',
  'memory_limit', 'enable_persistent_chat_memory',
  'chat_memory_dir', 'max_chat_memory_lines_for_prompt',
  'max_chat_memory_chars_for_prompt',
  'min_reply_chars', 'max_reply_chars',
  'bot_name', 'bot_mention_names', 'ignored_keywords',
  'enable_voice_mention_reply', 'voice_reply_min_gap_sec',
  'voice_trigger_aliases', 'voice_fuzzy_match',
  'asr_room_id', 'asr_language', 'asr_model', 'asr_compute_type',
  'asr_segmentation_mode', 'asr_audio_enhance', 'asr_initial_prompt',
  'asr_hotwords', 'asr_vad_silence_ms', 'asr_context_carry',
];

const ASR_FIELD_MAP = {
  asr_room_id: 'asr-room',
  asr_language: 'asr-language',
  asr_model: 'asr-model',
  asr_compute_type: 'asr-compute-type',
  asr_segmentation_mode: 'asr-segmentation-mode',
  asr_audio_enhance: 'asr-audio-enhance',
  asr_initial_prompt: 'asr-initial-prompt',
  asr_hotwords: 'asr-hotwords',
  asr_vad_silence_ms: 'asr-vad-silence-ms',
  asr_context_carry: 'asr-context-carry',
};

const INT_CONFIG_KEYS = new Set([
  'deepseek_timeout_sec',
  'deepseek_max_tokens',
  'trigger_new_danmaku_count',
  'use_latest_n_danmaku',
  'send_min_gap_sec',
  'send_jitter_sec',
  'max_backoff_sec',
  'memory_limit',
  'max_chat_memory_lines_for_prompt',
  'max_chat_memory_chars_for_prompt',
  'min_reply_chars',
  'max_reply_chars',
  'voice_reply_min_gap_sec',
  'asr_vad_silence_ms',
]);

let configLoaded = false;
let configDirty = false;
let isFillingForm = false;
let asrFormTouched = false;
let apiKeyProfiles = [];

function getConfigElement(key) {
  if (Object.prototype.hasOwnProperty.call(ASR_FIELD_MAP, key)) {
    return document.getElementById(ASR_FIELD_MAP[key]);
  }
  return document.getElementById('cfg-' + key);
}

function setConfigDirty(dirty) {
  configDirty = Boolean(dirty);
  document.querySelectorAll('[data-dirty-hint]').forEach(el => {
    if (configDirty) el.removeAttribute('hidden');
    else el.setAttribute('hidden', '');
  });
}

function clampVadSilenceMs(value) {
  const parsed = parseInt(String(value ?? ''), 10);
  if (!Number.isFinite(parsed)) return 600;
  return Math.min(2000, Math.max(250, parsed));
}

const ASR_MODEL_LABELS = {
  turbo: '极速模式',
  'large-v3': '超高准确',
  medium: '均衡模式',
  small: '轻量模式',
};

const ASR_COMPUTE_LABELS = {
  float16: '标准显存',
  int8_float16: '省显存',
  int8: '超省显存',
};

const ASR_PRESETS = {
  accurate: {
    label: '高准确推荐',
    model: 'large-v3',
    compute_type: 'int8_float16',
    segmentation_mode: 'vad',
    vad_silence_ms: 600,
    audio_enhance: true,
    context_carry: true,
  },
  fast: {
    label: '极速流畅',
    model: 'turbo',
    compute_type: 'float16',
    segmentation_mode: 'vad',
    vad_silence_ms: 600,
    audio_enhance: true,
    context_carry: true,
  },
  lite: {
    label: '轻量省显存',
    model: 'medium',
    compute_type: 'int8_float16',
    segmentation_mode: 'vad',
    vad_silence_ms: 600,
    audio_enhance: true,
    context_carry: true,
  },
};

function asrModelLabel(value) {
  const key = String(value || '').trim();
  return ASR_MODEL_LABELS[key] || key;
}

function asrComputeLabel(value) {
  const key = String(value || '').trim();
  return ASR_COMPUTE_LABELS[key] || key;
}

function syncAsrPresetHighlight() {
  const model = document.getElementById('asr-model')?.value || 'turbo';
  const compute = document.getElementById('asr-compute-type')?.value || 'float16';
  const seg = document.getElementById('asr-segmentation-mode')?.value || 'vad';
  const enhance = document.getElementById('asr-audio-enhance')?.checked !== false;
  const carry = document.getElementById('asr-context-carry')?.checked !== false;
  document.querySelectorAll('[data-asr-preset]').forEach(btn => {
    const preset = ASR_PRESETS[btn.dataset.asrPreset];
    const matched = Boolean(
      preset
      && preset.model === model
      && preset.compute_type === compute
      && preset.segmentation_mode === seg
      && preset.audio_enhance === enhance
      && preset.context_carry === carry
    );
    btn.classList.toggle('active', matched);
    btn.setAttribute('aria-pressed', matched ? 'true' : 'false');
  });
}

function applyAsrPreset(presetKey) {
  const preset = ASR_PRESETS[presetKey];
  if (!preset || asrRunning) return;
  const modelEl = document.getElementById('asr-model');
  const computeEl = document.getElementById('asr-compute-type');
  const segEl = document.getElementById('asr-segmentation-mode');
  const vadEl = document.getElementById('asr-vad-silence-ms');
  const enhanceEl = document.getElementById('asr-audio-enhance');
  const carryEl = document.getElementById('asr-context-carry');

  if (modelEl) modelEl.value = preset.model;
  if (computeEl) computeEl.value = preset.compute_type;
  if (segEl) segEl.value = preset.segmentation_mode;
  if (vadEl) vadEl.value = String(preset.vad_silence_ms);
  if (enhanceEl) enhanceEl.checked = preset.audio_enhance;
  if (carryEl) carryEl.checked = preset.context_carry;

  asrFormTouched = true;
  refreshAllCustomSelects();
  updateAsrTuningSummary();
  toast(`已切换为「${preset.label}」方案，点击“保存识别设置”可长期生效`, 'info');
}

function updateAsrTuningSummary() {
  const summaryEl = document.getElementById('asr-tuning-summary-meta');
  if (!summaryEl) return;
  const model = document.getElementById('asr-model')?.value || 'turbo';
  const compute = document.getElementById('asr-compute-type')?.value || 'float16';
  const seg = document.getElementById('asr-segmentation-mode')?.value === 'fixed' ? '固定6秒' : '自动断句';
  summaryEl.textContent = `${asrModelLabel(model)} · ${asrComputeLabel(compute)} · ${seg}`;
  syncAsrPresetHighlight();
}

function parseRoomIdValue(value) {
  const text = String(value || '').trim();
  const urlMatch = text.match(/live\.bilibili\.com\/(?:blanc\/)?(\d+)/i);
  if (urlMatch) return parseInt(urlMatch[1], 10) || 0;
  const digitMatch = text.match(/\d{3,}/);
  return digitMatch ? (parseInt(digitMatch[0], 10) || 0) : 0;
}

function normalizeRoomIdInput() {
  const el = document.getElementById('cfg-room_id');
  if (!el) return 0;
  const roomId = parseRoomIdValue(el.value);
  if (roomId) el.value = String(roomId);
  return roomId;
}

let customSelectsReady = false;

function closeCustomSelects(except) {
  document.querySelectorAll('.custom-select.open').forEach(wrapper => {
    if (wrapper !== except) {
      wrapper.classList.remove('open');
      wrapper.querySelector('.custom-select-trigger')?.setAttribute('aria-expanded', 'false');
    }
  });
}

function syncCustomSelectDisabled(select) {
  if (!select) return;
  const wrapper = select.nextElementSibling;
  if (!wrapper || !wrapper.classList.contains('custom-select')) return;
  const trigger = wrapper.querySelector('.custom-select-trigger');
  const isDisabled = Boolean(select.disabled);
  wrapper.classList.toggle('disabled', isDisabled);
  if (trigger) {
    trigger.disabled = isDisabled;
    trigger.setAttribute('aria-disabled', isDisabled ? 'true' : 'false');
  }
  if (isDisabled) {
    wrapper.classList.remove('open');
    trigger?.setAttribute('aria-expanded', 'false');
  }
}

function enhanceCustomSelect(select) {
  if (!select || select.dataset.customSelect === 'ready') return;
  select.dataset.customSelect = 'ready';
  select.classList.add('native-select-hidden');

  const wrapper = document.createElement('div');
  wrapper.className = 'custom-select';

  const trigger = document.createElement('button');
  trigger.type = 'button';
  trigger.className = 'custom-select-trigger';
  trigger.setAttribute('aria-haspopup', 'listbox');
  trigger.setAttribute('aria-expanded', 'false');
  trigger.innerHTML = '<span></span>';

  const menu = document.createElement('div');
  menu.className = 'custom-select-menu';
  menu.setAttribute('role', 'listbox');

  wrapper.appendChild(trigger);
  wrapper.appendChild(menu);
  select.insertAdjacentElement('afterend', wrapper);

  trigger.addEventListener('click', event => {
    event.stopPropagation();
    if (select.disabled || trigger.disabled) return;
    const willOpen = !wrapper.classList.contains('open');
    closeCustomSelects(wrapper);
    wrapper.classList.toggle('open', willOpen);
    trigger.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
  });

  select.addEventListener('change', () => refreshCustomSelect(select));
  refreshCustomSelect(select);
}

function refreshCustomSelect(select) {
  if (!select) return;
  if (select.dataset.customSelect !== 'ready') enhanceCustomSelect(select);
  const wrapper = select.nextElementSibling;
  if (!wrapper || !wrapper.classList.contains('custom-select')) return;

  const trigger = wrapper.querySelector('.custom-select-trigger');
  const triggerText = trigger?.querySelector('span');
  const menu = wrapper.querySelector('.custom-select-menu');
  const selectedOption = select.options[select.selectedIndex] || select.options[0];

  if (triggerText) triggerText.textContent = selectedOption ? selectedOption.textContent : '请选择';
  if (menu) {
    menu.innerHTML = '';
    Array.from(select.options).forEach(option => {
      const item = document.createElement('button');
      item.type = 'button';
      item.className = 'custom-select-option' + (option.value === select.value ? ' selected' : '');
      item.textContent = option.textContent;
      item.setAttribute('role', 'option');
      item.setAttribute('aria-selected', option.value === select.value ? 'true' : 'false');
      item.addEventListener('click', event => {
        event.stopPropagation();
        if (select.disabled) return;
        select.value = option.value;
        select.dispatchEvent(new Event('change', { bubbles: true }));
        wrapper.classList.remove('open');
        trigger?.setAttribute('aria-expanded', 'false');
        refreshCustomSelect(select);
      });
      menu.appendChild(item);
    });
  }

  syncCustomSelectDisabled(select);
}

function refreshAllCustomSelects() {
  document.querySelectorAll('select.input').forEach(select => refreshCustomSelect(select));
}

function initCustomSelects() {
  document.querySelectorAll('select.input').forEach(select => enhanceCustomSelect(select));
  if (customSelectsReady) return;
  customSelectsReady = true;
  document.addEventListener('click', () => closeCustomSelects());
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') closeCustomSelects();
  });
}

function normalizeApiKeyProfiles(value) {
  if (!Array.isArray(value)) return [];
  const seen = new Set();
  const out = [];
  value.forEach(item => {
    const name = String(item?.name || '').trim();
    if (!name || seen.has(name)) return;
    seen.add(name);
    out.push({ name, configured: item?.configured === true });
  });
  return out;
}

function getActiveApiKeyProfile() {
  const activeName = document.getElementById('cfg-active_api_key_profile')?.value || '';
  return apiKeyProfiles.find(item => item.name === activeName) || null;
}

function renderApiKeyProfiles(activeName) {
  const select = document.getElementById('cfg-active_api_key_profile');
  const list = document.getElementById('api-profile-list');
  if (!select) return;

  const selected = activeName || select.value || apiKeyProfiles[0]?.name || '';
  select.innerHTML = '';
  if (apiKeyProfiles.length === 0) {
    const opt = document.createElement('option');
    opt.value = '';
    opt.textContent = '未保存 Key';
    select.appendChild(opt);
  } else {
    apiKeyProfiles.forEach(item => {
      const opt = document.createElement('option');
      opt.value = item.name;
      opt.textContent = item.name;
      select.appendChild(opt);
    });
  }
  select.value = apiKeyProfiles.some(item => item.name === selected) ? selected : (apiKeyProfiles[0]?.name || '');
  syncApiKeyProfileForm(false);
  refreshCustomSelect(select);

  if (!list) return;
  list.innerHTML = '';
  apiKeyProfiles.forEach(item => {
    const row = document.createElement('button');
    row.type = 'button';
    row.className = 'api-profile-item' + (item.name === select.value ? ' active' : '');
    row.textContent = item.name + (item.configured ? ' · 已设置' : ' · 未设置');
    row.onclick = () => {
      select.value = item.name;
      syncApiKeyProfileForm();
      renderApiKeyProfiles(item.name);
      if (!isFillingForm) setConfigDirty(true);
    };
    list.appendChild(row);
  });
}

function syncApiKeyProfileForm(shouldRender) {
  const active = getActiveApiKeyProfile();
  const nameEl = document.getElementById('api-profile-name');
  const keyEl = document.getElementById('api-profile-key');
  if (nameEl) nameEl.value = active?.name || '';
  if (keyEl) {
    keyEl.value = '';
    keyEl.placeholder = active?.configured ? '已安全保存，输入新 Key 可替换' : 'sk-...';
  }
  if (shouldRender !== false) renderApiKeyProfiles(active?.name || '');
}

async function saveApiKeyProfile() {
  const name = String(document.getElementById('api-profile-name')?.value || '').trim();
  const key = String(document.getElementById('api-profile-key')?.value || '').trim();
  if (!name || !key) {
    toast('请填写 Key 名称和 API Key', 'error');
    return;
  }
  try {
    const resp = await fetch('/api/api-keys', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, key }),
    });
    const data = await resp.json();
    document.getElementById('api-profile-key').value = '';
    if (!data.ok) {
      toast('API Key 保存失败: ' + data.error, 'error');
      return;
    }
    apiKeyProfiles = normalizeApiKeyProfiles(data.config?.api_key_profiles);
    renderApiKeyProfiles(data.config?.active_api_key_profile || name);
    toast('API Key 已安全保存到 Windows 凭据管理器', 'success');
  } catch (e) {
    document.getElementById('api-profile-key').value = '';
    toast('API Key 保存失败: ' + e.message, 'error');
  }
}

async function deleteApiKeyProfile() {
  const select = document.getElementById('cfg-active_api_key_profile');
  const activeName = select?.value || '';
  if (!activeName) return;
  try {
    const resp = await fetch('/api/api-keys', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: activeName }),
    });
    const data = await resp.json();
    if (!data.ok) {
      toast('API Key 删除失败: ' + data.error, 'error');
      return;
    }
    apiKeyProfiles = normalizeApiKeyProfiles(data.config?.api_key_profiles);
    renderApiKeyProfiles(data.config?.active_api_key_profile || '');
    toast('API Key 已从 Windows 凭据管理器删除', 'info');
  } catch (e) {
    toast('API Key 删除失败: ' + e.message, 'error');
  }
}

function getFormConfig() {
  const cfg = {};
  for (const key of CONFIG_KEYS) {
    const el = getConfigElement(key);
    if (!el) continue;
    let val = el.value;
    if (el.type === 'checkbox') {
      cfg[key] = el.checked;
    } else if (key === 'room_id') {
      cfg[key] = parseRoomIdValue(val);
      if (cfg[key]) el.value = String(cfg[key]);
    } else if (key === 'asr_room_id') {
      cfg[key] = parseRoomIdValue(val);
    } else if (key === 'asr_vad_silence_ms') {
      const clamped = clampVadSilenceMs(val);
      cfg[key] = clamped;
      el.value = String(clamped);
    } else if (el.tagName === 'SELECT' && (val === 'true' || val === 'false')) {
      cfg[key] = val === 'true';
    } else if (INT_CONFIG_KEYS.has(key)) {
      cfg[key] = parseInt(val, 10) || 0;
    } else {
      cfg[key] = val;
    }
  }
  const active = getActiveApiKeyProfile();
  cfg.api_key_profiles = apiKeyProfiles.map(item => ({ name: item.name }));
  cfg.active_api_key_profile = active?.name || '';
  return cfg;
}

function fillForm(cfg, options) {
  if (!cfg || Object.keys(cfg).length === 0) return;
  const force = Boolean(options?.force);
  isFillingForm = true;
  try {
    apiKeyProfiles = normalizeApiKeyProfiles(cfg.api_key_profiles);
    for (const key of CONFIG_KEYS) {
      const isAsrField = Object.prototype.hasOwnProperty.call(ASR_FIELD_MAP, key);
      if (isAsrField && asrFormTouched && !force) continue;
      const el = getConfigElement(key);
      if (!el) continue;

      if (key === 'asr_room_id') {
        const asrRoom = parseRoomIdValue(cfg.asr_room_id);
        const fallbackRoom = parseRoomIdValue(cfg.room_id);
        if (asrRoom) {
          el.value = String(asrRoom);
        } else if (fallbackRoom && (force || !el.value.trim())) {
          el.value = String(fallbackRoom);
        }
        continue;
      }

      if (cfg[key] === undefined || cfg[key] === null) continue;
      if (el.type === 'checkbox') {
        el.checked = cfg[key] === true;
      } else {
        el.value = typeof cfg[key] === 'boolean' ? (cfg[key] ? 'true' : 'false') : String(cfg[key]);
      }
    }
    renderApiKeyProfiles(cfg.active_api_key_profile || apiKeyProfiles[0]?.name || '');
    normalizeRoomIdInput();
    updateAsrTuningSummary();
    refreshAllCustomSelects();
    configLoaded = true;
    setConfigDirty(false);
    // auto-extract bili_jct
    const cookieRaw = cfg.cookie_raw || '';
    if (cookieRaw && !cfg.bili_jct) {
      const match = cookieRaw.match(/bili_jct=([^;]+)/);
      if (match) document.getElementById('cfg-bili_jct').value = match[1];
    }
  } finally {
    isFillingForm = false;
  }
}

async function loadConfig(options) {
  const force = Boolean(options?.force);
  if (!force && configLoaded && configDirty) return;
  try {
    const resp = await fetch('/api/config');
    const data = await resp.json();
    if (data.ok) {
      if (force) asrFormTouched = false;
      fillForm(data.config, { force });
    }
  } catch (e) { console.error('Load config error:', e); }
}

async function saveConfig(options) {
  const opts = options || {};
  const cfg = getFormConfig();
  try {
    const resp = await fetch('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config: cfg }),
    });
    const data = await resp.json();
    if (data.ok) {
      configLoaded = true;
      setConfigDirty(false);
      if (!opts.silent) toast('配置已保存', 'success');
    } else if (!opts.silent) {
      toast('保存失败: ' + data.error, 'error');
    }
    return data;
  } catch (e) {
    if (!opts.silent) toast('网络错误: ' + e.message, 'error');
    return { ok: false, error: e.message };
  }
}

async function saveAsrSettings() {
  const result = await saveConfig({ silent: true });
  if (result.ok) {
    asrFormTouched = false;
    updateAsrTuningSummary();
    toast('识别参数已保存', 'success');
  } else {
    toast('识别参数保存失败: ' + (result.error || '未知错误'), 'error');
  }
  return result;
}

function syncAsrRoomFromBasic() {
  const basicEl = document.getElementById('cfg-room_id');
  const asrRoomEl = document.getElementById('asr-room');
  if (!asrRoomEl || asrRoomEl.disabled) return;
  const roomId = parseRoomIdValue(basicEl?.value);
  if (!roomId) {
    toast('请先在基本配置中填写有效的直播间 ID', 'error');
    return;
  }
  asrRoomEl.value = String(roomId);
  asrFormTouched = true;
  toast(`已同步直播间 ${roomId}`, 'info');
}


// ======================== Bot Control ========================

let wsMonitor = null;
let monitorReconnectTimer = null;
let monitorStableTimer = null;
let monitorReconnectAttempt = 0;
let monitorExplicitPageUnload = false;
const MONITOR_RECONNECT_DELAYS = [1000, 2000, 4000, 8000, 15000, 30000];
const MONITOR_STABLE_CONNECTION_MS = 10000;

function monitorReconnectDelay(attempt) {
  return MONITOR_RECONNECT_DELAYS[Math.min(attempt, MONITOR_RECONNECT_DELAYS.length - 1)];
}

function cancelMonitorReconnect() {
  if (!monitorReconnectTimer) return;
  clearTimeout(monitorReconnectTimer);
  monitorReconnectTimer = null;
}

function formatRoomDisplay(data) {
  const inputRoomId = data?.input_room_id ?? data?.room_id;
  const realRoomId = data?.real_room_id;
  if (!inputRoomId) return '';
  if (realRoomId && String(realRoomId) !== String(inputRoomId)) {
    return `${inputRoomId}（真实房间 ${realRoomId}）`;
  }
  return String(inputRoomId);
}

async function startBot() {
  const btn = document.getElementById('btn-start');
  btn.disabled = true;
  btn.textContent = '启动中...';

  try {
    let roomId = normalizeRoomIdInput();
    if (!configLoaded && !roomId) {
      await loadConfig();
      roomId = normalizeRoomIdInput();
    }
    if (!roomId) {
      throw new Error('请填写正确的直播间号或直播链接');
    }
    const saved = await saveConfig({ silent: true });
    if (!saved.ok) {
      throw new Error('保存配置失败: ' + (saved.error || '未知错误'));
    }

    const resp = await fetch('/api/bot/start', { method: 'POST' });
    const data = await resp.json();
    if (data.ok) {
      toast('机器人已启动 · 直播间 ' + formatRoomDisplay(data), 'success');
      updateMonitorButtons();
      connectMonitorWS();
    } else {
      toast('启动失败: ' + data.error, 'error');
      btn.disabled = false;
      btn.textContent = '启动机器人';
    }
  } catch (e) {
    toast('网络错误: ' + e.message, 'error');
    btn.disabled = false;
    btn.textContent = '启动机器人';
  }
}

async function stopBot() {
  const btn = document.getElementById('btn-stop');
  btn.disabled = true;
  btn.textContent = '停止中...';
  cancelMonitorReconnect();

  try {
    const resp = await fetch('/api/bot/stop', { method: 'POST' });
    const data = await resp.json();
    toast(data.ok ? '机器人已停止' : '停止失败: ' + data.error, data.ok ? 'info' : 'error');
  } catch (e) {
    toast('网络错误: ' + e.message, 'error');
  }

  cancelMonitorReconnect();
  updateMonitorButtons();
  if (wsMonitor) { wsMonitor.close(); wsMonitor = null; }
}

async function updateMonitorButtons() {
  try {
    const resp = await fetch('/api/bot/status');
    const data = await resp.json();

    const btnStart = document.getElementById('btn-start');
    const btnStop = document.getElementById('btn-stop');
    const badge = document.getElementById('monitor-status');
    const pulse = document.querySelector('#sidebar-status .status-pulse');
    const label = document.querySelector('#sidebar-status .status-label');

    if (data.running) {
      btnStart.style.display = 'none';
      btnStop.style.display = 'inline-flex';
      const roomText = formatRoomDisplay(data);
      badge.textContent = roomText ? ('运行中 · ' + roomText) : '运行中';
      badge.className = 'badge live';
      if (pulse) pulse.className = 'status-pulse live';
      if (label) label.textContent = roomText ? ('运行中 · ' + roomText) : '运行中';
    } else {
      btnStart.style.display = 'inline-flex';
      btnStop.style.display = 'none';
      btnStart.disabled = false;
      btnStart.textContent = '启动机器人';
      badge.textContent = '未启动';
      badge.className = 'badge';
      if (pulse) pulse.className = 'status-pulse';
      if (label) label.textContent = '未启动';
    }
  } catch (e) { console.error('Status error:', e); }
}


// ======================== WebSocket Monitor ========================

let logCount = 0;
let logUnreadCount = 0;
let monitorFilter = 'all';
let monitorHideIgnored = false;
let monitorSplitAsr = false;
let monitorSubtitleUnreadCount = 0;

const VOICE_DIALOGUE_STAGES = {
  detected: { prefix: '检测到语音点名' },
  collecting: { prefix: '正在收集后续语音' },
  queued: { prefix: '语音回复已排队' },
  queue_full: { prefix: '语音回复队列已满', level: 'warning' },
  room_mismatch: { prefix: '直播间不一致', level: 'warning' },
  cancelled: { prefix: '语音对话已取消', level: 'warning' },
  processing: { prefix: '正在生成语音回复' },
  cooldown: { prefix: '语音回复冷却中', level: 'warning' },
  expired: { prefix: '语音回复已过期', level: 'warning' },
  sent: { prefix: '语音回复已发送' },
  failed: { prefix: '语音回复失败', level: 'error' },
};

function isNearBottom(el, threshold = 48) {
  if (!el) return true;
  return (el.scrollHeight - el.scrollTop - el.clientHeight) <= threshold;
}

function updateScrollBottomButton(btnId, unreadCount, noun) {
  const btn = document.getElementById(btnId);
  if (!btn) return;
  if (unreadCount > 0) {
    btn.textContent = `↓ 有 ${unreadCount} 条新${noun}，回到底部`;
    btn.classList.add('visible');
  } else {
    btn.classList.remove('visible');
  }
}

function setMonitorFilter(filter) {
  monitorFilter = filter || 'all';
  const container = document.getElementById('log-container');
  if (container) container.dataset.filter = monitorFilter;
  document.querySelectorAll('#monitor-filter-group .filter-pill').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.filter === monitorFilter);
  });
}

function toggleHideIgnored() {
  monitorHideIgnored = !monitorHideIgnored;
  const container = document.getElementById('log-container');
  const btn = document.getElementById('btn-hide-ignored');
  if (container) container.dataset.hideIgnored = monitorHideIgnored ? 'true' : 'false';
  if (btn) btn.setAttribute('aria-pressed', monitorHideIgnored ? 'true' : 'false');
}

function clearMonitorLogs() {
  const container = document.getElementById('log-container');
  if (container) {
    container.querySelectorAll('.log-line').forEach(line => line.remove());
  }
  logCount = 0;
  logUnreadCount = 0;
  const counter = document.getElementById('log-count');
  if (counter) counter.textContent = '0 条消息';
  const emptyEl = document.getElementById('log-empty');
  if (emptyEl) emptyEl.style.display = 'flex';
  updateScrollBottomButton('btn-log-scroll-bottom', 0, '消息');
  fetch('/api/monitor/clear', { method: 'POST' }).catch(() => {});
}

function scrollMonitorToBottom() {
  const container = document.getElementById('log-container');
  if (container) container.scrollTop = container.scrollHeight;
  logUnreadCount = 0;
  updateScrollBottomButton('btn-log-scroll-bottom', 0, '消息');
}

function scrollMonitorSubtitleToBottom() {
  const container = document.getElementById('monitor-subtitle-container');
  if (container) container.scrollTop = container.scrollHeight;
  monitorSubtitleUnreadCount = 0;
  updateScrollBottomButton('btn-monitor-subtitle-scroll-bottom', 0, '字幕');
}

function connectMonitorWS() {
  if (monitorReconnectTimer) return;
  if (wsMonitor && [WebSocket.CONNECTING, WebSocket.OPEN].includes(wsMonitor.readyState)) return;
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const socket = new WebSocket(`${protocol}//${location.host}/ws/monitor`);
  let socketStableTimer = null;
  wsMonitor = socket;

  socket.onopen = () => {
    if (monitorStableTimer) clearTimeout(monitorStableTimer);
    socketStableTimer = setTimeout(() => {
      if (monitorStableTimer === socketStableTimer) monitorStableTimer = null;
      if (wsMonitor === socket) monitorReconnectAttempt = 0;
    }, MONITOR_STABLE_CONNECTION_MS);
    monitorStableTimer = socketStableTimer;
  };

  socket.onmessage = (event) => {
    if (wsMonitor !== socket) return;
    try {
      const msg = JSON.parse(event.data);
      handleWSMessage(msg);
    } catch (e) { console.error('WS parse:', e); }
  };

  socket.onclose = () => {
    if (socketStableTimer) clearTimeout(socketStableTimer);
    if (monitorStableTimer === socketStableTimer) {
      monitorStableTimer = null;
    }
    if (wsMonitor !== socket) return;
    wsMonitor = null;
    if (!monitorExplicitPageUnload && currentPage === 'monitor' && !monitorReconnectTimer) {
      const delay = monitorReconnectDelay(monitorReconnectAttempt);
      monitorReconnectAttempt += 1;
      monitorReconnectTimer = setTimeout(() => {
        monitorReconnectTimer = null;
        connectMonitorWS();
      }, delay);
    }
  };
}

function handleWSMessage(msg) {
  const container = document.getElementById('log-container');
  if (!container) return;
  const shouldStick = isNearBottom(container);
  const emptyEl = document.getElementById('log-empty');

  if (msg.type === 'system') {
    if (emptyEl) emptyEl.style.display = 'none';
    addLogLine('info', msg.data.msg, msg.data.level);
  } else if (msg.type === 'danmaku') {
    if (emptyEl) emptyEl.style.display = 'none';
    addLogLine(msg.data.kind, `${msg.data.user}: ${msg.data.text}`);
  } else if (msg.type === 'voice_dialogue') {
    const stage = VOICE_DIALOGUE_STAGES[msg.data?.stage];
    if (!stage) return;
    if (emptyEl) emptyEl.style.display = 'none';
    const text = msg.data.stage === 'sent'
      ? stage.prefix
      : `${stage.prefix} · ${String(msg.data.message || '')}`;
    addLogLine('voice', text, stage.level);
  } else if (msg.type === 'status') {
    updateMonitorButtons();
    return;
  } else {
    return;
  }

  logCount++;
  document.getElementById('log-count').textContent = logCount + ' 条消息';
  if (shouldStick) {
    container.scrollTop = container.scrollHeight;
    logUnreadCount = 0;
    updateScrollBottomButton('btn-log-scroll-bottom', 0, '消息');
  } else {
    logUnreadCount += 1;
    updateScrollBottomButton('btn-log-scroll-bottom', logUnreadCount, '消息');
  }
}

function addLogLine(kind, text, level) {
  const container = document.getElementById('log-container');
  const div = document.createElement('div');

  const now = new Date();
  const ts = now.toTimeString().slice(0, 8);

  // Map kind to CSS class
  let cls = 'log-line';
  if (kind === 'normal') cls += ' user';
  else if (kind === 'mention') cls += ' mention';
  else if (kind === 'bot_reply') cls += ' bot';
  else if (kind === 'bot_reply_failed') cls += ' fail';
  else if (kind === 'ignored' || kind === 'self') cls += ' muted';
  else if (kind === 'voice') {
    cls += ' voice';
    if (level === 'warning') cls += ' warn';
    else if (level === 'error') cls += ' err';
  }
  else if (kind === 'info') {
    cls += ' info';
    if (level === 'success' || level === 'ok') cls += ' ok';
    else if (level === 'warning' || level === 'warn') cls += ' warn';
    else if (level === 'error' || level === 'err') cls += ' err';
  }

  div.className = cls;
  div.dataset.kind = String(kind || '');
  div.innerHTML = `<span class="ts">${ts}</span><span>${esc(text)}</span>`;
  container.appendChild(div);

  // Keep DOM under 500 log lines without removing #log-empty
  const lines = container.querySelectorAll('.log-line');
  for (let i = 0; i < lines.length - 500; i++) {
    lines[i].remove();
  }
}

function esc(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}


// ======================== ASR Diagnostics ========================

let asrDiagChecked = false;
let asrDiagAbortController = null;

function hideAsrDiagnostics() {
  const bar = document.getElementById('asr-diag-bar');
  const pill = document.getElementById('asr-diag-pill');
  if (bar) bar.setAttribute('hidden', '');
  if (pill) pill.setAttribute('hidden', '');
}

function diagFlagAvailable(value) {
  if (value && typeof value === 'object') return value.available === true;
  return value === true;
}

function renderAsrDiagnostics(data) {
  const bar = document.getElementById('asr-diag-bar');
  const badgesEl = document.getElementById('asr-diag-badges');
  const errorsEl = document.getElementById('asr-diag-errors');
  const pill = document.getElementById('asr-diag-pill');
  if (!bar || !badgesEl || !errorsEl) return;

  badgesEl.textContent = '';
  errorsEl.textContent = '';

  const cudaObj = data?.cuda && typeof data.cuda === 'object' ? data.cuda : null;
  const gpuName = String(data?.gpu_name || cudaObj?.gpu_name || '').trim();
  const gpuMem = Number(data?.gpu_memory_mib ?? cudaObj?.gpu_memory_mib) || 0;
  const cudaOk = diagFlagAvailable(data?.cuda);
  const ffmpegOk = diagFlagAvailable(data?.ffmpeg);
  const fwOk = diagFlagAvailable(data?.faster_whisper);
  const ct2Ok = diagFlagAvailable(data?.ctranslate2);
  const errors = Array.isArray(data?.errors) ? data.errors.map(e => String(e || '').trim()).filter(Boolean) : [];

  const items = [];
  if (gpuName) {
    const memText = gpuMem > 0 ? ` (${(gpuMem / 1024).toFixed(1)} GB)` : '';
    items.push({ label: `显卡 · ${gpuName}${memText}`, ok: cudaOk });
  }
  items.push({ label: cudaOk ? '显卡加速 · CUDA 就绪' : '显卡加速 · CUDA 不可用', ok: cudaOk });
  items.push({ label: ffmpegOk ? '音频组件 · FFmpeg 就绪' : '音频组件 · FFmpeg 缺失', ok: ffmpegOk });
  items.push({ label: fwOk ? '语音引擎就绪' : '语音引擎缺失', ok: fwOk });
  if (data?.ctranslate2 !== undefined) {
    items.push({ label: ct2Ok ? '推理加速库就绪' : '推理加速库缺失', ok: ct2Ok });
  }

  items.forEach(item => {
    const span = document.createElement('span');
    span.className = `asr-diag-badge ${item.ok ? 'ok' : 'err'}`;
    span.textContent = `${item.ok ? '✓' : '✕'} ${item.label}`;
    badgesEl.appendChild(span);
  });

  if (errors.length > 0) {
    errorsEl.textContent = errors.join('；');
    errorsEl.removeAttribute('hidden');
  } else {
    errorsEl.setAttribute('hidden', '');
  }

  bar.removeAttribute('hidden');
  if (pill) {
    const allReady = data?.ok === true && cudaOk && ffmpegOk && fwOk;
    pill.className = `asr-diag-pill ${allReady ? 'ok' : (cudaOk ? 'warn' : 'err')}`;
    pill.textContent = allReady
      ? (gpuName ? `环境就绪 · ${gpuName}` : '环境就绪')
      : '环境待检查';
    pill.removeAttribute('hidden');
  }
}

async function fetchAsrDiagnostics(options) {
  asrDiagChecked = true;
  if (asrDiagAbortController) {
    try { asrDiagAbortController.abort(); } catch (e) {}
  }
  const controller = typeof AbortController === 'function' ? new AbortController() : null;
  asrDiagAbortController = controller;
  try {
    const resp = await fetch('/api/asr/diagnostics', {
      cache: 'no-store',
      signal: controller ? controller.signal : undefined,
    });
    if (!resp.ok) {
      hideAsrDiagnostics();
      return;
    }
    const data = await resp.json();
    if (!data || typeof data !== 'object') {
      hideAsrDiagnostics();
      return;
    }
    renderAsrDiagnostics(data);
    if (options?.manual) {
      toast(data.ok ? '语音识别运行环境就绪' : '检测到部分语音依赖异常，请展开查看', data.ok ? 'success' : 'info');
    }
  } catch (e) {
    if (e?.name !== 'AbortError') hideAsrDiagnostics();
  } finally {
    if (asrDiagAbortController === controller) asrDiagAbortController = null;
  }
}


// ======================== ASR Subtitles ========================

let wsAsr = null;
let asrSubtitleCount = 0;
let asrSubtitleUnreadCount = 0;
let asrSubtitleItems = [];
let asrTranscriptIds = new Set();
let asrReconnectTimer = null;
let asrStableTimer = null;
let asrReconnectAttempt = 0;
let asrExplicitPageUnload = false;
let asrRunning = false;
let asrSessionGeneration = null;
const ASR_RECONNECT_DELAYS = [1000, 2000, 4000, 8000, 15000, 30000];
const ASR_STABLE_CONNECTION_MS = 10000;

function normalizeAsrRoomId(value) {
  const text = String(value || '').trim();
  if (/^\d+$/.test(text)) return Number(text) || 0;
  const match = text.match(/^https?:\/\/(?:www\.)?live\.bilibili\.com\/(?:blanc\/)?(\d+)\/?(?:[?#].*)?$/i);
  return match ? Number(match[1]) || 0 : 0;
}

function asrLanguageLabel(value) {
  return ({ zh: '中文', ja: '日语', en: '英语', auto: '自动识别' })[value] || '中文';
}

function renderSidebarAsrStatus(state, room, lastError) {
  const pulse = document.getElementById('sidebar-asr-pulse');
  const label = document.getElementById('sidebar-asr-label');
  const miniBadge = document.getElementById('monitor-asr-badge');
  if (!pulse || !label) return;

  let pulseClass = 'status-pulse';
  let text = '语音未启动';
  let miniText = '未启动';
  let miniClass = 'monitor-mini-badge';

  if (state === 'running') {
    pulseClass = 'status-pulse live';
    text = room ? `语音监听中 · ${room}` : '语音监听中';
    miniText = room ? `监听中 · ${room}` : '监听中';
    miniClass = 'monitor-mini-badge live';
  } else if (state === 'starting' || state === 'loading_model' || state === 'connecting') {
    pulseClass = 'status-pulse warn';
    text = '语音启动中...';
    miniText = '启动中...';
    miniClass = 'monitor-mini-badge reconnecting';
  } else if (state === 'reconnecting') {
    pulseClass = 'status-pulse warn';
    text = '语音重连中...';
    miniText = '重连中...';
    miniClass = 'monitor-mini-badge reconnecting';
  } else if (state === 'stopping') {
    pulseClass = 'status-pulse warn';
    text = '语音停止中...';
    miniText = '停止中...';
  } else if (state === 'error' || (state === 'stopped' && lastError && !lastError.retryable)) {
    pulseClass = 'status-pulse err';
    text = '语音异常';
    miniText = '异常';
    miniClass = 'monitor-mini-badge error';
  }

  pulse.className = pulseClass;
  label.textContent = text;
  if (miniBadge) {
    miniBadge.textContent = miniText;
    miniBadge.className = miniClass;
  }
}

function renderAsrStatus(data) {
  const btnStart = document.getElementById('btn-asr-start');
  const btnStop = document.getElementById('btn-asr-stop');
  const badge = document.getElementById('asr-status');
  const roomInput = document.getElementById('asr-room');
  const languageSelect = document.getElementById('asr-language');
  const promptInput = document.getElementById('asr-initial-prompt');
  if (!btnStart || !btnStop || !badge || !roomInput || !languageSelect || !promptInput) return;

  const modelSelect = document.getElementById('asr-model');
  const computeTypeSelect = document.getElementById('asr-compute-type');
  const segModeSelect = document.getElementById('asr-segmentation-mode');
  const vadSilenceInput = document.getElementById('asr-vad-silence-ms');
  const hotwordsInput = document.getElementById('asr-hotwords');
  const audioEnhanceInput = document.getElementById('asr-audio-enhance');
  const contextCarryInput = document.getElementById('asr-context-carry');
  const syncRoomBtn = document.getElementById('btn-asr-sync-room');

  const state = String(data?.state || 'stopped');
  const room = formatRoomDisplay(data);
  const language = asrLanguageLabel(data?.language);
  const model = String(data?.model || '').trim();
  const lastError = data?.last_error && typeof data.last_error === 'object'
    ? data.last_error
    : null;
  const errorMessage = String(lastError?.message || '语音识别发生错误');
  asrRunning = data?.running === undefined
    ? !['stopped', 'error'].includes(state)
    : Boolean(data.running);

  const showStart = (disabled = false, text = '启动监听') => {
    btnStart.style.display = 'inline-flex';
    btnStart.disabled = disabled;
    btnStart.textContent = text;
    btnStop.style.display = 'none';
  };
  const showStop = (disabled = false, text = '停止监听') => {
    btnStart.style.display = 'none';
    btnStop.style.display = 'inline-flex';
    btnStop.disabled = disabled;
    btnStop.textContent = text;
  };
  const inputsDisabled = !['stopped', 'error'].includes(state);
  const allInputs = [
    roomInput, languageSelect, promptInput,
    modelSelect, computeTypeSelect, segModeSelect,
    vadSilenceInput, hotwordsInput, audioEnhanceInput,
    contextCarryInput, syncRoomBtn,
  ];
  for (const input of allInputs) {
    if (input) input.disabled = inputsDisabled;
  }
  document.querySelectorAll('[data-asr-preset]').forEach(btn => {
    btn.disabled = inputsDisabled;
  });
  for (const sel of [languageSelect, modelSelect, computeTypeSelect, segModeSelect]) {
    if (sel) syncCustomSelectDisabled(sel);
  }

  if (state === 'starting') {
    asrRunning = true;
    showStart(true, '启动中...');
    badge.textContent = '启动中...';
    badge.className = 'badge';
  } else if (state === 'loading_model') {
    showStop();
    badge.textContent = '加载模型...';
    badge.className = 'badge';
  } else if (state === 'connecting') {
    showStop();
    badge.textContent = '连接直播...';
    badge.className = 'badge';
  } else if (state === 'running') {
    showStop();
    badge.textContent = ['监听中', room, language, asrModelLabel(model)].filter(Boolean).join(' · ');
    badge.className = 'badge live';
  } else if (state === 'reconnecting') {
    showStop();
    badge.textContent = '重连中...';
    badge.className = 'badge reconnecting';
  } else if (state === 'stopping') {
    asrRunning = true;
    showStop(true, '停止中...');
    badge.textContent = '停止中...';
    badge.className = 'badge';
  } else if (
    state === 'error'
    || (state === 'stopped' && lastError && !lastError.retryable)
  ) {
    if (asrRunning) showStop();
    else showStart();
    badge.textContent = `错误 · ${errorMessage}`;
    badge.className = 'badge error';
  } else {
    showStart();
    badge.textContent = '未启动';
    badge.className = 'badge';
  }

  renderSidebarAsrStatus(state, room, lastError);
}

async function updateAsrControls() {
  try {
    const response = await fetch('/api/asr/status');
    if (!response.ok) throw new Error('读取监听状态失败');
    const data = await response.json();
    renderAsrStatus(data);
    if (data.running) connectAsrWS();
  } catch (error) {
    console.error('ASR status error:', error);
  }
}

async function startAsr() {
  const roomInput = document.getElementById('asr-room');
  const languageSelect = document.getElementById('asr-language');
  const promptInput = document.getElementById('asr-initial-prompt');
  const modelSelect = document.getElementById('asr-model');
  const computeTypeSelect = document.getElementById('asr-compute-type');
  const segModeSelect = document.getElementById('asr-segmentation-mode');
  const audioEnhanceInput = document.getElementById('asr-audio-enhance');
  const hotwordsInput = document.getElementById('asr-hotwords');
  const vadSilenceInput = document.getElementById('asr-vad-silence-ms');
  const contextCarryInput = document.getElementById('asr-context-carry');

  const roomId = normalizeAsrRoomId(roomInput?.value);
  if (!roomId) {
    toast('请填写正确的直播间号或直播链接', 'error');
    return;
  }
  const language = String(languageSelect?.value || 'zh').trim();
  const initialPrompt = String(promptInput?.value || '').trim().slice(0, 500);
  const model = String(modelSelect?.value || 'turbo').trim();
  const computeType = String(computeTypeSelect?.value || 'float16').trim();
  const segmentationMode = String(segModeSelect?.value || 'vad').trim();
  const audioEnhance = audioEnhanceInput ? audioEnhanceInput.checked : true;
  const hotwords = String(hotwordsInput?.value || '').trim();
  const vadSilenceMs = clampVadSilenceMs(vadSilenceInput?.value);
  const contextCarry = contextCarryInput ? contextCarryInput.checked : true;

  roomInput.value = String(roomId);
  promptInput.value = initialPrompt;
  if (vadSilenceInput) vadSilenceInput.value = String(vadSilenceMs);
  renderAsrStatus({ state: 'starting', running: true, language, model });

  try {
    const response = await fetch('/api/asr/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        room_id: roomId,
        language,
        initial_prompt: initialPrompt,
        model,
        compute_type: computeType,
        segmentation_mode: segmentationMode,
        audio_enhance: audioEnhance,
        hotwords,
        vad_silence_ms: vadSilenceMs,
        context_carry: contextCarry,
      }),
    });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.message || '启动监听失败');
    asrReconnectAttempt = 0;
    if (asrReconnectTimer) {
      clearTimeout(asrReconnectTimer);
      asrReconnectTimer = null;
    }
    renderAsrStatus(data);
    connectAsrWS();
  } catch (error) {
    toast(error.message || '启动监听失败', 'error');
    renderAsrStatus({ state: 'stopped', running: false });
  }
}

async function stopAsr() {
  const btn = document.getElementById('btn-asr-stop');
  btn.disabled = true;
  btn.textContent = '停止中...';
  try {
    const response = await fetch('/api/asr/stop', { method: 'POST' });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.message || '停止监听失败');
    renderAsrStatus(data);
  } catch (error) {
    toast(error.message || '停止监听失败', 'error');
    btn.disabled = false;
    btn.textContent = '停止监听';
  }
}

function connectAsrWS() {
  if (wsAsr && (wsAsr.readyState === WebSocket.OPEN || wsAsr.readyState === WebSocket.CONNECTING)) return;
  if (asrReconnectTimer) return;
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  wsAsr = new WebSocket(`${protocol}//${location.host}/ws/asr`);
  wsAsr.onopen = () => {
    if (asrStableTimer) clearTimeout(asrStableTimer);
    asrStableTimer = setTimeout(() => {
      asrStableTimer = null;
      asrReconnectAttempt = 0;
    }, ASR_STABLE_CONNECTION_MS);
  };
  wsAsr.onmessage = event => {
    try {
      handleAsrMessage(JSON.parse(event.data));
    } catch (error) {
      console.error('ASR WebSocket parse error:', error);
    }
  };
  wsAsr.onclose = () => {
    wsAsr = null;
    if (asrStableTimer) {
      clearTimeout(asrStableTimer);
      asrStableTimer = null;
    }
    if (!asrExplicitPageUnload && (currentPage === 'asr' || asrRunning || monitorSplitAsr) && !asrReconnectTimer) {
      const delay = asrReconnectDelay(asrReconnectAttempt);
      asrReconnectAttempt += 1;
      asrReconnectTimer = setTimeout(() => {
        asrReconnectTimer = null;
        connectAsrWS();
      }, delay);
    }
  };
}

function asrReconnectDelay(attempt) {
  const index = Math.max(0, Math.min(Number(attempt) || 0, ASR_RECONNECT_DELAYS.length - 1));
  return ASR_RECONNECT_DELAYS[index];
}

function observeAsrGeneration(value) {
  const generation = typeof value === 'string' ? value : '';
  if (!generation || generation === asrSessionGeneration) return;
  asrSessionGeneration = generation;
  clearSubtitles();
}

function handleAsrMessage(message) {
  if (message?.type === 'asr_reset') {
    observeAsrGeneration(message.data?.session_generation);
  } else if (message?.type === 'asr_status') {
    observeAsrGeneration(message.data?.session_generation);
    renderAsrStatus(message.data);
  } else if (message?.type === 'transcript') {
    observeAsrGeneration(message.data?.session_generation);
    appendSubtitle(message.data);
  } else if (message?.type === 'asr_system' && message.data?.message) {
    observeAsrGeneration(message.data?.session_generation);
    toast(message.data.message, message.data.retryable ? 'info' : 'error');
  }
}

function formatSubtitleTime(milliseconds) {
  const seconds = Math.max(0, Math.floor(Number(milliseconds) / 1000) || 0);
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
}

function subtitleLatency(createdAt) {
  const receivedAt = Date.parse(createdAt || '');
  if (!Number.isFinite(receivedAt)) return '实时';
  return `延迟 ${Math.max(0, (Date.now() - receivedAt) / 1000).toFixed(1)}s`;
}

function buildSubtitleNode(item, transcriptKey) {
  const line = document.createElement('div');
  line.className = 'subtitle-line';
  line.dataset.subtitleId = transcriptKey;
  line.title = '点击复制字幕文本';
  const timestamp = document.createElement('span');
  timestamp.className = 'subtitle-time';
  timestamp.textContent = `${formatSubtitleTime(item.start_ms)}–${formatSubtitleTime(item.end_ms)} · ${subtitleLatency(item.created_at)}`;
  const text = document.createElement('span');
  text.className = 'subtitle-text';
  text.textContent = item.text;
  line.append(timestamp, text);
  return line;
}

function appendSubtitle(data) {
  const container = document.getElementById('subtitle-container');
  const empty = document.getElementById('subtitle-empty');
  if (!container) return;
  const generation = String(data?.session_generation || '');
  const transcriptId = String(data?.id ?? '');
  const transcriptKey = generation && transcriptId ? `${generation}:${transcriptId}` : '';
  if (!transcriptKey || asrTranscriptIds.has(transcriptKey)) return;

  const shouldStick = isNearBottom(container);
  if (empty) empty.style.display = 'none';

  const item = {
    key: transcriptKey,
    start_ms: Math.max(0, Number(data?.start_ms) || 0),
    end_ms: Math.max(0, Number(data?.end_ms) || 0),
    text: String(data?.text || ''),
    created_at: String(data?.created_at || ''),
  };
  const line = buildSubtitleNode(item, transcriptKey);
  const query = String(document.getElementById('subtitle-search')?.value || '').trim().toLowerCase();
  if (query && !item.text.toLowerCase().includes(query)) {
    line.classList.add('filtered-out');
  }

  container.appendChild(line);
  asrTranscriptIds.add(transcriptKey);
  asrSubtitleItems.push(item);
  asrSubtitleCount += 1;
  while (asrSubtitleCount > 500) {
    const oldest = container.querySelector('.subtitle-line');
    if (!oldest) break;
    asrTranscriptIds.delete(oldest.dataset.subtitleId);
    oldest.remove();
    asrSubtitleCount -= 1;
    if (asrSubtitleItems.length > 500) asrSubtitleItems.shift();
  }
  document.getElementById('subtitle-count').textContent = `${asrSubtitleCount} 条字幕`;
  if (shouldStick) {
    container.scrollTop = container.scrollHeight;
    asrSubtitleUnreadCount = 0;
    updateScrollBottomButton('btn-subtitle-scroll-bottom', 0, '字幕');
  } else {
    asrSubtitleUnreadCount += 1;
    updateScrollBottomButton('btn-subtitle-scroll-bottom', asrSubtitleUnreadCount, '字幕');
  }

  if (monitorSplitAsr) {
    appendMonitorSubtitleMirror(item, transcriptKey);
  }
}

function clearSubtitles() {
  const container = document.getElementById('subtitle-container');
  if (!container) return;
  container.querySelectorAll('.subtitle-line').forEach(line => line.remove());
  asrSubtitleCount = 0;
  asrSubtitleUnreadCount = 0;
  asrSubtitleItems = [];
  asrTranscriptIds.clear();
  document.getElementById('subtitle-count').textContent = '0 条字幕';
  const empty = document.getElementById('subtitle-empty');
  if (empty) empty.style.display = 'flex';
  updateScrollBottomButton('btn-subtitle-scroll-bottom', 0, '字幕');

  const mirror = document.getElementById('monitor-subtitle-container');
  if (mirror) {
    mirror.querySelectorAll('.subtitle-line').forEach(line => line.remove());
  }
  monitorSubtitleUnreadCount = 0;
  const mirrorEmpty = document.getElementById('monitor-subtitle-empty');
  if (mirrorEmpty) mirrorEmpty.style.display = 'flex';
  updateScrollBottomButton('btn-monitor-subtitle-scroll-bottom', 0, '字幕');
}


// ======================== Subtitle Tools, Split Pane & Init ========================

function scrollSubtitleToBottom() {
  const container = document.getElementById('subtitle-container');
  if (container) container.scrollTop = container.scrollHeight;
  asrSubtitleUnreadCount = 0;
  updateScrollBottomButton('btn-subtitle-scroll-bottom', 0, '字幕');
}

function appendMonitorSubtitleMirror(item, transcriptKey) {
  const mirror = document.getElementById('monitor-subtitle-container');
  const mirrorEmpty = document.getElementById('monitor-subtitle-empty');
  if (!mirror) return;
  const shouldStick = isNearBottom(mirror);
  if (mirrorEmpty) mirrorEmpty.style.display = 'none';
  mirror.appendChild(buildSubtitleNode(item, transcriptKey));
  const lines = mirror.querySelectorAll('.subtitle-line');
  for (let i = 0; i < lines.length - 500; i++) {
    lines[i].remove();
  }
  if (shouldStick) {
    mirror.scrollTop = mirror.scrollHeight;
    monitorSubtitleUnreadCount = 0;
    updateScrollBottomButton('btn-monitor-subtitle-scroll-bottom', 0, '字幕');
  } else {
    monitorSubtitleUnreadCount += 1;
    updateScrollBottomButton('btn-monitor-subtitle-scroll-bottom', monitorSubtitleUnreadCount, '字幕');
  }
}

function syncMonitorSubtitlePane() {
  const mirror = document.getElementById('monitor-subtitle-container');
  const mirrorEmpty = document.getElementById('monitor-subtitle-empty');
  if (!mirror) return;
  mirror.querySelectorAll('.subtitle-line').forEach(line => line.remove());
  if (asrSubtitleItems.length === 0) {
    if (mirrorEmpty) mirrorEmpty.style.display = 'flex';
    return;
  }
  if (mirrorEmpty) mirrorEmpty.style.display = 'none';
  const fragment = document.createDocumentFragment();
  asrSubtitleItems.forEach(item => {
    fragment.appendChild(buildSubtitleNode(item, item.key));
  });
  mirror.appendChild(fragment);
  mirror.scrollTop = mirror.scrollHeight;
  monitorSubtitleUnreadCount = 0;
  updateScrollBottomButton('btn-monitor-subtitle-scroll-bottom', 0, '字幕');
}

function toggleMonitorSplitAsr() {
  monitorSplitAsr = !monitorSplitAsr;
  const workspace = document.getElementById('monitor-workspace');
  const pane = document.getElementById('monitor-asr-pane');
  const btn = document.getElementById('btn-monitor-split-asr');
  if (workspace) workspace.classList.toggle('split-asr', monitorSplitAsr);
  if (pane) {
    if (monitorSplitAsr) pane.removeAttribute('hidden');
    else pane.setAttribute('hidden', '');
  }
  if (btn) btn.setAttribute('aria-pressed', monitorSplitAsr ? 'true' : 'false');
  if (monitorSplitAsr) {
    syncMonitorSubtitlePane();
    updateAsrControls();
    connectAsrWS();
  }
}

function filterSubtitles() {
  const container = document.getElementById('subtitle-container');
  if (!container) return;
  const query = String(document.getElementById('subtitle-search')?.value || '').trim().toLowerCase();
  let visibleCount = 0;
  container.querySelectorAll('.subtitle-line').forEach(line => {
    const text = String(line.querySelector('.subtitle-text')?.textContent || '').toLowerCase();
    const matched = !query || text.includes(query);
    line.classList.toggle('filtered-out', !matched);
    if (matched) visibleCount += 1;
  });
  const counter = document.getElementById('subtitle-count');
  if (counter) {
    counter.textContent = query
      ? `${visibleCount} / ${asrSubtitleCount} 条字幕`
      : `${asrSubtitleCount} 条字幕`;
  }
}

function formatSrtTimestamp(milliseconds) {
  const totalMs = Math.max(0, Math.floor(Number(milliseconds) || 0));
  const hours = Math.floor(totalMs / 3600000);
  const minutes = Math.floor((totalMs % 3600000) / 60000);
  const seconds = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')},${String(ms).padStart(3, '0')}`;
}

function buildSubtitleExportContent(format) {
  if (format === 'srt') {
    return asrSubtitleItems.map((item, idx) => {
      const endMs = Math.max(item.end_ms, item.start_ms + 500);
      return `${idx + 1}\n${formatSrtTimestamp(item.start_ms)} --> ${formatSrtTimestamp(endMs)}\n${item.text}`;
    }).join('\n\n') + '\n';
  }
  return asrSubtitleItems.map(item => `[${formatSubtitleTime(item.start_ms)}–${formatSubtitleTime(item.end_ms)}] ${item.text}`).join('\n') + '\n';
}

function exportSubtitles(format) {
  if (asrSubtitleItems.length === 0) {
    toast('当前没有可导出的字幕', 'info');
    return;
  }
  const safeFormat = format === 'srt' ? 'srt' : 'txt';
  const content = buildSubtitleExportContent(safeFormat);
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  link.href = url;
  link.download = `subtitles-${stamp}.${safeFormat}`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast(`已导出 ${asrSubtitleItems.length} 条字幕（.${safeFormat}）`, 'success');
}

function copySubtitleText(text) {
  const content = String(text || '').trim();
  if (!content) return;
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    navigator.clipboard.writeText(content).then(
      () => toast('已复制字幕文本', 'success'),
      () => fallbackCopyText(content)
    );
    return;
  }
  fallbackCopyText(content);
}

function fallbackCopyText(content) {
  const textarea = document.createElement('textarea');
  textarea.value = content;
  textarea.style.position = 'fixed';
  textarea.style.opacity = '0';
  document.body.appendChild(textarea);
  textarea.select();
  try {
    document.execCommand('copy');
    toast('已复制字幕文本', 'success');
  } catch (e) {
    toast('复制失败，请手动选中复制', 'error');
  } finally {
    textarea.remove();
  }
}

function bindScrollAndInteractionListeners() {
  const logContainer = document.getElementById('log-container');
  if (logContainer) {
    logContainer.addEventListener('scroll', () => {
      if (isNearBottom(logContainer)) {
        logUnreadCount = 0;
        updateScrollBottomButton('btn-log-scroll-bottom', 0, '消息');
      }
    });
  }

  const subContainer = document.getElementById('subtitle-container');
  if (subContainer) {
    subContainer.addEventListener('scroll', () => {
      if (isNearBottom(subContainer)) {
        asrSubtitleUnreadCount = 0;
        updateScrollBottomButton('btn-subtitle-scroll-bottom', 0, '字幕');
      }
    });
    subContainer.addEventListener('click', event => {
      const line = event.target.closest?.('.subtitle-line');
      if (!line) return;
      copySubtitleText(line.querySelector('.subtitle-text')?.textContent);
    });
  }

  const mirrorContainer = document.getElementById('monitor-subtitle-container');
  if (mirrorContainer) {
    mirrorContainer.addEventListener('scroll', () => {
      if (isNearBottom(mirrorContainer)) {
        monitorSubtitleUnreadCount = 0;
        updateScrollBottomButton('btn-monitor-subtitle-scroll-bottom', 0, '字幕');
      }
    });
    mirrorContainer.addEventListener('click', event => {
      const line = event.target.closest?.('.subtitle-line');
      if (!line) return;
      copySubtitleText(line.querySelector('.subtitle-text')?.textContent);
    });
  }

  // Dirty-state detection on basic / persona / advanced config forms
  ['page-basic', 'page-persona', 'page-advanced'].forEach(pageId => {
    const pageEl = document.getElementById(pageId);
    if (!pageEl) return;
    const markDirty = event => {
      if (isFillingForm) return;
      const target = event.target;
      if (!target || !target.id) return;
      if (!target.id.startsWith('cfg-')) return;
      setConfigDirty(true);
    };
    pageEl.addEventListener('input', markDirty);
    pageEl.addEventListener('change', markDirty);
  });

  // Track user edits on ASR controls & keep tuning summary live
  const asrPage = document.getElementById('page-asr');
  if (asrPage) {
    const onAsrEdit = event => {
      if (isFillingForm) return;
      const target = event.target;
      if (!target || target.id === 'subtitle-search') return;
      asrFormTouched = true;
      updateAsrTuningSummary();
    };
    asrPage.addEventListener('input', onAsrEdit);
    asrPage.addEventListener('change', onAsrEdit);
  }
}

window.addEventListener('beforeunload', () => {
  monitorExplicitPageUnload = true;
  if (monitorReconnectTimer) clearTimeout(monitorReconnectTimer);
  if (monitorStableTimer) clearTimeout(monitorStableTimer);
  if (wsMonitor) wsMonitor.close();
  asrExplicitPageUnload = true;
  if (asrDiagAbortController) {
    try { asrDiagAbortController.abort(); } catch (e) {}
  }
  if (asrReconnectTimer) clearTimeout(asrReconnectTimer);
  if (asrStableTimer) clearTimeout(asrStableTimer);
  if (wsAsr) wsAsr.close();
});


// ======================== Init ========================

document.addEventListener('DOMContentLoaded', () => {
  initLiteMotion();
  hydrateBackgroundAnime();
  applyAnimeMood(currentPage);
  hydrateSidebarAnime();
  initCustomSelects();
  bindScrollAndInteractionListeners();
  updateAsrTuningSummary();
  loadConfig();
  updateMonitorButtons();
  updateAsrControls();

  // auto-extract bili_jct from cookie input
  const cookieEl = document.getElementById('cfg-cookie_raw');
  if (cookieEl) {
    cookieEl.addEventListener('input', () => {
      const match = cookieEl.value.match(/bili_jct=([^;]+)/);
      if (match) document.getElementById('cfg-bili_jct').value = match[1];
    });
  }
});
