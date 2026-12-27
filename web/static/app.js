/* Bardin Chat — desktop UI (vanilla JS, no build step) */
(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const S = {
    state: null,
    selectedNicheId: Number(localStorage.getItem('bardin.niche')) || null,
    tab: 'leads',
    statusFilter: '',
    search: '',
    leads: [],
    leadsTotal: 0,
    statusCounts: {},
    openLeadId: null,
    leadDetail: null,
    drawerBusy: false,
    modalTelegramOpen: false,
    login: { name: null, stage: null, error: '', busy: false },
    showAddAccount: false,
    eventsSig: '',
    pollBusy: false,
    searchTimer: null,
    initialLeadId: null,
    showAllSocials: false,
  };

  const STATUS_FALLBACK = [
    ['new', 'Новый клиент'], ['analyzed', 'Анализ проведён'], ['message_ready', 'Сообщение подготовлено'],
    ['first_touch', 'Первое касание'], ['follow_up', 'Повторное касание'], ['replied', 'Получен ответ'],
    ['qualified', 'Квалификация проведена'], ['call_agreed', 'Согласился на диагностический созвон'],
    ['sales_call', 'Продающий созвон'], ['contract', 'Заключение договора'], ['rejected', 'Отклонён'],
    ['dead', 'Мёртв (нет ответа после follow-up)'], ['unusable', 'Непригодный (нет контакта)'],
  ];
  const MODE_LABELS = { full: 'Полный цикл', search: 'Только поиск', outreach: 'Только рассылка' };
  const ROLE_LABELS = { searcher: 'Поиск и анализ экспертов', outreach: 'Подготовка и отправка', listener: 'Ответы и follow-up' };
  const ROLE_ORDER = { searcher: 0, outreach: 1, listener: 2 };

  // ------------------------------------------------------------------ utils
  function esc(v) {
    return String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function fmtNum(n) {
    if (n === null || n === undefined || n === '') return '—';
    const num = Number(n);
    if (!Number.isFinite(num)) return esc(n);
    return new Intl.NumberFormat('ru-RU').format(num);
  }
  function parseDate(iso) {
    if (!iso) return null;
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? null : d;
  }
  function fmtTime(iso, withSeconds = false) {
    const d = parseDate(iso);
    if (!d) return '—';
    const now = new Date();
    const sameDay = d.toDateString() === now.toDateString();
    const time = d.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit', ...(withSeconds ? { second: '2-digit' } : {}) });
    if (sameDay) return time;
    return `${d.toLocaleDateString('ru-RU', { day: '2-digit', month: '2-digit' })} ${time}`;
  }
  function fmtDateTime(iso) {
    const d = parseDate(iso);
    if (!d) return '—';
    return d.toLocaleString('ru-RU', { day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit' });
  }
  function timeAgo(iso) {
    const d = parseDate(iso);
    if (!d) return '—';
    const diff = Math.max(0, (Date.now() - d.getTime()) / 1000);
    if (diff < 10) return 'только что';
    if (diff < 60) return `${Math.floor(diff)} сек назад`;
    if (diff < 3600) return `${Math.floor(diff / 60)} мин назад`;
    if (diff < 86400) return `${Math.floor(diff / 3600)} ч назад`;
    return `${Math.floor(diff / 86400)} дн назад`;
  }
  function statusLabel(value) {
    const list = (S.state && S.state.statuses) || STATUS_FALLBACK.map(([v, l]) => ({ value: v, label: l }));
    const found = list.find((s) => s.value === value);
    return found ? found.label : (value || '—');
  }
  function badge(status) {
    return `<span class="badge" data-status="${esc(status)}"><i></i>${esc(statusLabel(status))}</span>`;
  }
  function toast(message, kind = '') {
    const el = $('#toast');
    el.textContent = message;
    el.className = `toast ${kind}`;
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add('hidden'), 4200);
  }
  async function api(path, options = {}) {
    const opts = { ...options, headers: { ...(options.headers || {}) } };
    if (opts.body !== undefined && typeof opts.body !== 'string') {
      opts.headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(opts.body);
    }
    let res;
    try {
      res = await fetch(path, opts);
    } catch (e) {
      throw new Error('Нет связи с локальным сервером приложения');
    }
    let data = null;
    try { data = await res.json(); } catch (e) { /* ignore */ }
    if (!res.ok) {
      let msg = (data && (data.detail || data.message)) || `Ошибка ${res.status}`;
      if (typeof msg !== 'string') msg = JSON.stringify(msg);
      throw new Error(msg);
    }
    return data;
  }
  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch (e) {
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); } catch (err) { /* ignore */ }
      ta.remove();
    }
    toast('Скопировано в буфер обмена', 'ok');
  }

  function selectedNiche() {
    if (!S.state || !S.selectedNicheId) return null;
    return S.state.niches.find((n) => n.id === S.selectedNicheId) || null;
  }
  function activeSessionForNiche(nicheId) {
    if (!S.state) return null;
    return (S.state.sessions || []).find((s) => s.niche_id === nicheId) || null;
  }

  // ------------------------------------------------------------------ sidebar
  function renderSidebar() {
    const st = S.state;
    if (!st) return;
    const runningNiches = new Set((st.sessions || []).map((s) => s.niche_id));
    const groups = [
      ['hard', 'Твёрдые ниши'],
      ['soft', 'Мягкие ниши'],
    ];
    let html = '';
    for (const [kind, title] of groups) {
      const items = st.niches.filter((n) => n.kind === kind);
      if (!items.length) continue;
      html += `<div class="niche-group">${title}</div>`;
      for (const n of items) {
        const running = runningNiches.has(n.id);
        const selected = n.id === S.selectedNicheId;
        const leads = n.stats ? n.stats.leads : 0;
        html += `
          <div class="niche-item ${selected ? 'selected' : ''} ${n.enabled ? '' : 'disabled'}" data-niche="${n.id}" title="${esc(n.name)}">
            <input type="checkbox" data-toggle-niche="${n.id}" ${n.enabled ? 'checked' : ''} title="Включить / отключить нишу">
            <div class="niche-name">${esc(n.name)}</div>
            <div class="niche-meta">
              ${running ? '<span class="run-dot" title="Агент работает"></span>' : ''}
              ${leads ? `<span title="Лидов в базе">${fmtNum(leads)}</span>` : ''}
            </div>
          </div>`;
      }
    }
    $('#niche-list').innerHTML = html;
  }

  function renderTopbar() {
    const niche = selectedNiche();
    const nameEl = $('#selected-niche-name');
    const kindEl = $('#selected-kind');
    const btnStart = $('#btn-start');
    const btnSearch = $('#btn-start-search');
    const btnOutreach = $('#btn-start-outreach');
    const btnStop = $('#btn-stop');
    if (!niche) {
      kindEl.classList.remove('running');
      kindEl.textContent = 'ВЫБЕРИТЕ НИШУ СЛЕВА';
      nameEl.textContent = 'Панель агента';
      [btnStart, btnSearch, btnOutreach].forEach((b) => { b.disabled = true; b.classList.remove('hidden'); });
      btnStop.classList.add('hidden');
      return;
    }
    const active = activeSessionForNiche(niche.id);
    kindEl.classList.toggle('running', !!active);
    kindEl.textContent = (niche.kind === 'hard' ? 'ТВЁРДАЯ НИША' : 'МЯГКАЯ НИША') + (active ? ' · АГЕНТ РАБОТАЕТ' : '');
    nameEl.textContent = niche.name;
    if (active) {
      [btnStart, btnSearch, btnOutreach].forEach((b) => { b.classList.add('hidden'); });
      btnStop.classList.remove('hidden');
      btnStop.dataset.sessionId = active.id;
    } else {
      [btnStart, btnSearch, btnOutreach].forEach((b) => { b.classList.remove('hidden'); });
      btnStop.classList.add('hidden');
      delete btnStop.dataset.sessionId;
      const disabled = !niche.enabled;
      [btnStart, btnSearch, btnOutreach].forEach((b) => { b.disabled = disabled; b.title = disabled ? 'Ниша отключена — включите её в списке слева' : ''; });
    }
  }

  function renderCounters() {
    const c = S.state.counters || {};
    const items = [
      { label: 'Найдено лидов', value: c.leads || 0, note: 'в базе агента', cls: 'accent' },
      { label: 'Подготовлено сообщений', value: c.prepared || 0, note: 'персонализированных', cls: 'blue' },
      { label: 'Отправлено сообщений', value: c.messages_sent || 0, note: 'первое касание + follow-up', cls: 'amber' },
      { label: 'Получено ответов', value: c.replied_leads || 0, note: `лидов ответили · входящих: ${fmtNum(c.replies || 0)}`, cls: '' },
    ];
    $('#counters').innerHTML = items.map((it) => `
      <div class="counter ${it.cls}">
        <div class="counter-label">${it.label}</div>
        <div class="counter-value">${fmtNum(it.value)}</div>
        <div class="counter-note">${it.note}</div>
      </div>`).join('');
  }

  function fmtWorkerStats(stats) {
    if (!stats) return 'запускается…';
    const labels = { found: 'найдено', analyzed: 'проанализировано', prepared: 'подготовлено', sent: 'отправлено', followups_sent: 'follow-up', dead_marked: 'мёртвых', actions: 'действий', errors: 'ошибок' };
    const parts = [];
    for (const [k, label] of Object.entries(labels)) {
      const v = Number(stats[k] || 0);
      if (v > 0) parts.push(`${label}: ${v}`);
    }
    return parts.length ? parts.join(' · ') : 'работает…';
  }

  function renderWorkers() {
    const st = S.state;
    const sessions = st.sessions || [];
    const note = $('#workers-note');
    const activeTokens = sessions.reduce((a, s) => a + Number(s.tokens_used || 0), 0);
    note.textContent = sessions.length
      ? `Активных агентов: ${sessions.length} из ${st.limits.max_concurrent_sessions} · воркеров: ${sessions.reduce((a, s) => a + (s.workers || []).length, 0)} · токенов: ${fmtNum(activeTokens)}`
      : `Лимит одновременных агентов: ${st.limits.max_concurrent_sessions}`;
    const grid = $('#workers-grid');
    if (!sessions.length) {
      const last = (st.recent_sessions || [])[0];
      const lastLine = last
        ? `<div style="margin-top:8px;color:var(--faint);font-size:11.5px">Последняя сессия #${last.id} (${esc(last.niche_name || '')}): ${esc(last.status === 'stopped' ? 'остановлена' : last.status === 'completed' ? 'завершена' : last.status)} · токенов: ${fmtNum(last.tokens_used || 0)} · сбросов контекста: ${last.resets_count || 0}</div>`
        : '';
      grid.innerHTML = `<div class="workers-empty">Агент сейчас не запущен. Выберите нишу слева и нажмите <strong>«Запустить агента»</strong> — приложение создаст воркеров: поиск и анализ экспертов, подготовку и отправку сообщений, обработку ответов и повторных касаний. Ниши можно запускать параллельно.${lastLine}</div>`;
      return;
    }
    grid.innerHTML = sessions.map((s) => {
      const niche = st.niches.find((n) => n.id === s.niche_id);
      const nicheName = (niche && niche.name) || s.niche_name || `Ниша #${s.niche_id}`;
      const tokenLimit = s.token_limit || st.limits.token_limit;
      const tokenPct = Math.min(100, Math.round((Number(s.tokens_used || 0) / Math.max(1, tokenLimit)) * 100));
      const workers = (s.workers || []).slice().sort((a, b) => (ROLE_ORDER[a.role] ?? 9) - (ROLE_ORDER[b.role] ?? 9));
      const workerRows = workers.map((w) => {
        const label = (st.roles && st.roles[w.role]) || ROLE_LABELS[w.role] || w.role;
        const stLabel = w.status === 'starting' ? 'запуск' : w.status === 'running' ? 'работает' : w.status === 'stopped' ? 'завершён' : w.status === 'error' ? 'ошибка' : w.status;
        return `
          <div class="worker-row">
            <div class="worker-role">
              <strong>${esc(label)}</strong>
              <small>${esc(fmtWorkerStats(w.stats))}${w.heartbeat_at ? ` · пульс ${esc(timeAgo(w.heartbeat_at))}` : ''}</small>
              ${w.last_error ? `<div class="worker-err">${esc(w.last_error)}</div>` : ''}
            </div>
            <span class="worker-state ${esc(w.status)}">${esc(stLabel)}</span>
          </div>`;
      }).join('');
      return `
        <div class="worker-card">
          <div class="worker-card-head">
            <div>
              <div class="worker-card-title">${esc(nicheName)}</div>
              <div class="worker-card-sub">Сессия #${s.id} · ${esc(MODE_LABELS[s.mode] || s.mode)} · ${s.status === 'stopping' ? 'останавливается…' : 'работает'} · старт ${esc(fmtTime(s.started_at))}</div>
            </div>
            <div class="worker-card-actions">
              <button class="btn small ghost" data-session-reset="${s.id}" title="Сохранить чекпоинт и очистить контекст LLM">Сброс контекста</button>
              <button class="btn small danger" data-session-stop="${s.id}">Стоп</button>
            </div>
          </div>
          <div class="worker-token-row">
            <span title="Израсходовано токенов за сессию (всеми воркерами) / порог сброса контекста">${fmtNum(s.tokens_used || 0)} / ${fmtNum(tokenLimit)} ток.</span>
            <div class="token-bar"><i style="width:${tokenPct}%"></i></div>
            <span title="Количество сбросов контекста">сбросов: ${s.resets_count || 0}</span>
          </div>
          <div class="worker-rows">${workerRows}</div>
        </div>`;
    }).join('');
  }

  function renderTelegramSidebar() {
    const tg = S.state.telegram || {};
    const connected = (tg.connected || []).length;
    const accounts = tg.accounts || [];
    const dot = $('#tg-dot');
    dot.classList.toggle('on', connected > 0);
    if (connected > 0) {
      $('#tg-title').textContent = `Telegram подключён (${connected})`;
      $('#tg-sub').textContent = `Аккаунт: ${(tg.connected || []).join(', ')} · слушаем ответы`;
    } else if (accounts.length) {
      $('#tg-title').textContent = 'Telegram не подключён';
      $('#tg-sub').textContent = 'Аккаунт есть — выполните вход по коду';
    } else {
      $('#tg-title').textContent = 'Telegram не подключён';
      $('#tg-sub').textContent = 'Нажмите, чтобы настроить вход';
    }
  }

  const MODEL_SHORT = {
    'nvidia/nemotron-3-ultra-550b-a55b': 'Nemotron 550B',
    'moonshotai/kimi-k3.1-pro': 'Kimi K3.1 Pro',
    'nvidia/nemotron-3.5-lightning-30b-a3b': 'Nemotron Lightning 30B',
  };
  function shortModel(id) {
    if (!id) return '';
    return MODEL_SHORT[id] || id;
  }

  function renderLlmLine() {
    const llm = S.state.llm || {};
    const sel = $('#model-select');
    const hint = $('#model-active');
    if (!sel || !hint) return;
    if (!llm.configured) {
      if (sel.dataset.sig !== 'no-key') {
        sel.innerHTML = '<option value="">LLM-ключ не задан</option>';
        sel.dataset.sig = 'no-key';
      }
      sel.disabled = true;
      hint.textContent = 'Работает базовый режим без LLM';
      return;
    }
    sel.disabled = false;
    const options = (llm.available_models && llm.available_models.length)
      ? llm.available_models
      : (llm.models || [llm.model]).map((id) => ({ id, label: shortModel(id) }));
    const sig = options.map((o) => o.id + '|' + o.label).join(',');
    if (sel.dataset.sig !== sig) {
      sel.innerHTML = options.map((o) => `<option value="${esc(o.id)}">${esc(o.label)}</option>`).join('');
      sel.dataset.sig = sig;
    }
    const selected = llm.selected_model || llm.configured_model || llm.model;
    if (document.activeElement !== sel || !sel.value) sel.value = selected;
    if (sel.value !== selected && options.some((o) => o.id === selected)) sel.value = selected;
    const active = shortModel(llm.model);
    const selectedLabel = shortModel(selected);
    if (llm.model_fallback_used && llm.model !== selected) {
      hint.textContent = `Сейчас отвечает: ${active}`;
      hint.title = `Выбрана «${selectedLabel}», но она недоступна или не отвечает — автоматически используется «${active}»`;
    } else {
      hint.textContent = `Активна: ${selectedLabel}`;
      hint.title = `Запасные модели: ${(llm.models || []).map(shortModel).filter(Boolean).join(' → ')}`;
    }
  }

  function renderTokens() {
    const t = S.state.tokens || {};
    const el = $('#token-line');
    if (!el) return;
    const used = Number(t.used || 0);
    const limit = Number(t.limit || (S.state.limits && S.state.limits.token_limit) || 500000);
    el.innerHTML = `<span class="dot" style="background:${used > 0 ? 'var(--accent)' : '#b8b2a6'}"></span><span title="Использовано токенов LLM за всё время / максимум контекста (сброс на 500 000)">Токены: <strong>${fmtNum(used)}</strong> / ${fmtNum(limit)}</span>`;
  }

  function renderStatusFilter() {
    const sel = $('#status-filter');
    const statuses = (S.state && S.state.statuses) || STATUS_FALLBACK.map(([v, l]) => ({ value: v, label: l }));
    const counts = S.statusCounts || {};
    sel.innerHTML = `<option value="">Все статусы</option>` + statuses.map((s) => {
      const count = counts[s.value] ? ` (${counts[s.value]})` : '';
      return `<option value="${esc(s.value)}">${esc(s.label)}${count}</option>`;
    }).join('');
    sel.value = S.statusFilter;
  }

  // ------------------------------------------------------------------ leads
  async function refreshLeads() {
    if (!S.state) return;
    const params = new URLSearchParams();
    if (S.selectedNicheId) params.set('niche_id', String(S.selectedNicheId));
    if (S.statusFilter) params.set('status', S.statusFilter);
    if (S.search.trim()) params.set('q', S.search.trim());
    params.set('limit', '300');
    try {
      const data = await api(`/api/leads?${params.toString()}`);
      S.leads = data.items || [];
      S.leadsTotal = data.total || 0;
      S.statusCounts = data.status_counts || {};
      renderStatusFilter();
      renderLeads();
    } catch (e) {
      console.error(e);
    }
  }

  function renderLeads() {
    if (S.tab !== 'leads') return;
    const view = $('#leads-view');
    const niche = selectedNiche();
    if (!S.leads.length) {
      let title = 'Пока нет лидов';
      let text = 'Нажмите «Запустить агента» — воркер поиска найдёт экспертов в выбранной нише, проверит каналы, соберёт карточки и проведёт анализ бизнеса.';
      if (!niche) { title = 'Выберите нишу'; text = 'Слева выберите нишу, чтобы увидеть её лидов или запустить агента.'; }
      else if (S.statusFilter || S.search.trim()) { title = 'Ничего не найдено'; text = 'Попробуйте изменить фильтр статуса или поисковый запрос.'; }
      else if (niche && !niche.enabled) { title = 'Ниша отключена'; text = 'Включите нишу галочкой слева, чтобы запустить по ней агента.'; }
      view.innerHTML = `<div class="empty-state"><strong>${esc(title)}</strong><p>${esc(text)}</p></div>`;
      return;
    }
    const rows = S.leads.map((lead) => {
      const contactHandle = lead.contact_username ? '@' + lead.contact_username : 'написать';
      const contactLabel = lead.contact_type === 'none' || !lead.contact_url
        ? '<span class="contact-tag none">нет</span> <span class="faint">непригодный</span>'
        : `<span class="contact-tag ${esc(lead.contact_type)}">${esc(lead.contact_type)}</span> ${esc(contactHandle)}`;
      const contact = lead.contact_url
        ? `<a class="lead-contact" href="${esc(lead.contact_url)}" target="_blank" rel="noopener" data-stop-row="1">${contactLabel} ↗</a>`
        : `<span class="lead-contact">${contactLabel}</span>`;
      return `
        <tr data-lead-id="${lead.id}">
          <td>
            <div class="lead-name">${esc(lead.name || 'Без имени')}</div>
            <div class="lead-activity" title="${esc(lead.activity || '')}">${esc(lead.niche_label || '')}${lead.activity ? ' · ' + esc(lead.activity) : ''}</div>
          </td>
          <td>${contact}</td>
          <td class="num">${lead.subscribers !== null && lead.subscribers !== undefined ? fmtNum(lead.subscribers) : '<span class="faint">—</span>'}</td>
          <td>${badge(lead.status)}</td>
          <td class="muted" title="${esc(fmtDateTime(lead.updated_at))}">${esc(timeAgo(lead.updated_at))}</td>
        </tr>`;
    }).join('');
    view.innerHTML = `
      <div class="table-wrap">
        <table class="leads">
          <thead><tr><th>Эксперт</th><th>Прямой контакт</th><th>Подписчики</th><th>Статус</th><th>Обновлён</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
  }

  function renderEvents() {
    if (S.tab !== 'events' || !S.state) return;
    const events = S.state.events || [];
    const view = $('#events-view');
    if (!events.length) {
      view.innerHTML = `<div class="empty-state"><strong>Событий пока нет</strong><p>Здесь появится журнал действий агента: найденные лиды, анализ, подготовка и отправка сообщений, ответы, сбросы контекста и ошибки.</p></div>`;
      return;
    }
    const sig = `${events.length}:${events[events.length - 1]?.id || 0}`;
    const changed = sig !== S.eventsSig;
    S.eventsSig = sig;
    view.innerHTML = `<div class="events-list" id="events-list">${events.map((e) => `
      <div class="event-row ${esc(e.level || 'info')}">
        <span class="event-time" title="${esc(fmtDateTime(e.created_at))}">${esc(fmtTime(e.created_at, true))}</span>
        <span class="event-dot"></span>
        <span class="event-msg">${esc(e.message)}</span>
      </div>`).join('')}</div>`;
    if (changed) {
      const list = $('#events-list');
      if (list) list.scrollTop = list.scrollHeight;
    }
  }

  // ------------------------------------------------------------------ lead drawer
  function setDrawerBusy(busy) {
    S.drawerBusy = busy;
    $$('#drawer-content button').forEach((b) => {
      if (b.dataset.action !== 'close-drawer') b.disabled = busy;
    });
  }

  async function openLead(id) {
    S.openLeadId = id;
    S.showAllSocials = false;
    $('#drawer-backdrop').classList.remove('hidden');
    $('#drawer-content').innerHTML = `<div class="empty-state"><strong>Загрузка карточки…</strong></div>`;
    try {
      S.leadDetail = await api(`/api/leads/${id}`);
      renderDrawer();
    } catch (e) {
      $('#drawer-content').innerHTML = `<div class="empty-state"><strong>Не удалось открыть карточку</strong><p>${esc(e.message)}</p></div>`;
    }
  }
  function closeDrawer() {
    S.openLeadId = null;
    S.leadDetail = null;
    $('#drawer-backdrop').classList.add('hidden');
  }
  async function reloadLead(id) {
    if (!id) return;
    try {
      S.leadDetail = await api(`/api/leads/${id}`);
      renderDrawer();
    } catch (e) { console.error(e); }
  }

  function renderList(items) {
    const arr = (items || []).filter((x) => x !== null && x !== undefined && String(x).trim() !== '');
    if (!arr.length) return '<div class="muted">данных нет</div>';
    return `<ul class="list-plain">${arr.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>`;
  }

  function renderAnalysis(lead) {
    const a = lead.analysis;
    if (!a) {
      return `<div class="muted">Анализ ещё не проводился. Нажмите «Провести анализ», чтобы агент изучил продукты, монетизацию и точки роста.</div>`;
    }
    const fallbackNote = a.meta && a.meta.fallback
      ? `<div class="tg-note" style="margin-bottom:8px">Базовый анализ без LLM${a.meta.reason ? ': ' + esc(a.meta.reason) : ''}. Подключите LLM-ключ и нажмите «Провести анализ» повторно для глубокого разбора.</div>`
      : '';
    const facts = (a.facts || []).map((f) => `<div class="claim-row">${esc(f.claim)}${f.source ? `<span class="claim-src">Источник: ${esc(f.source)}</span>` : ''}</div>`).join('');
    const hyps = (a.hypotheses || []).map((h) => `<div class="claim-row">${esc(h.claim)}${h.basis && h.basis !== '—' ? `<span class="claim-src">Основание: ${esc(h.basis)}</span>` : ''}</div>`).join('');
    const block = (title, items) => `<div class="analysis-block"><h5>${esc(title)}</h5>${renderList(items)}</div>`;
    return `
      ${fallbackNote}
      <div class="facts-box">
        <div class="box-label">Подтверждённые факты</div>
        ${facts || '<div class="muted">данных нет</div>'}
      </div>
      <div class="hyp-box" style="margin-top:10px">
        <div class="box-label">Маркетинговые гипотезы · не подтверждено</div>
        ${hyps || '<div class="muted">данных нет</div>'}
      </div>
      ${block('Как монетизируется', a.monetization)}
      ${block('Маркетинговые инструменты', a.marketing_tools)}
      ${block('Потенциальные точки роста', a.growth_points)}
      ${block('Какие услуги мы можем предложить', a.services_we_offer)}
      ${block('Чего не хватает для точных выводов', a.missing_data)}
    `;
  }

  function renderDrawer() {
    const lead = S.leadDetail;
    if (!lead) return;
    const allSocials = lead.socials || [];
    const visibleSocials = S.showAllSocials ? allSocials : allSocials.slice(0, 8);
    const socials = visibleSocials.map((s) => `
      <div class="contact-link-row">
        <span class="type">${esc(s.type || 'ссылка')}</span>
        <a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title || s.url)}</a>
        ${s.followers ? `<span class="followers">${fmtNum(s.followers)} подписчиков</span>` : ''}
      </div>`).join('') + (allSocials.length > 8
      ? `<button class="btn small ghost" data-action="toggle-socials" style="align-self:flex-start;margin-top:2px">${S.showAllSocials ? 'Свернуть' : `Показать все (${allSocials.length})`}</button>`
      : '');
    const products = (lead.products || []).length
      ? `<div class="products-list">${lead.products.map((p) => `
          <div class="product-row">
            <div><div class="product-name">${esc(p.name || 'данных нет')}</div>${p.source || p.evidence ? `<div class="product-evidence">${esc(p.source || p.evidence)}</div>` : ''}</div>
            <div class="product-price">${esc(p.price || 'цена не указана')}</div>
          </div>`).join('')}</div>`
      : '<div class="muted">данных нет</div>';
    const sources = (lead.sources || []).length
      ? `<div class="source-list">${lead.sources.map((s) => `
          <div class="source-row">
            <span class="source-type">${esc(s.type || '—')}</span>
            ${s.url ? `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title || s.url)}</a>` : `<span>${esc(s.title || '—')}</span>`}
          </div>`).join('')}</div>`
      : '<div class="muted">данных нет</div>';
    const statusOptions = (lead.statuses || STATUS_FALLBACK.map(([v, l]) => ({ value: v, label: l })))
      .map((s) => `<option value="${esc(s.value)}" ${s.value === lead.status ? 'selected' : ''}>${esc(s.label)}</option>`).join('');
    const contactCta = lead.contact_url
      ? `<a class="contact-cta" href="${esc(lead.contact_url)}" target="_blank" rel="noopener">Открыть диалог (${esc((lead.contact_type || 'ссылка').toUpperCase())}) →</a>`
      : '';
    const contactKv = `
      <div class="kv-grid">
        <div class="kv"><div class="k">Прямой контакт</div><div class="v">${lead.contact_url ? `<a href="${esc(lead.contact_url)}" target="_blank" rel="noopener">${esc(lead.contact_url)}</a>` : 'не найден'}</div></div>
        <div class="kv"><div class="k">Подписчики</div><div class="v">${lead.subscribers !== null && lead.subscribers !== undefined ? fmtNum(lead.subscribers) : 'данных нет'}</div></div>
        <div class="kv"><div class="k">Сайт</div><div class="v">${lead.website ? `<a href="${esc(lead.website)}" target="_blank" rel="noopener">${esc(lead.website)}</a>` : 'данных нет'}</div></div>
        <div class="kv"><div class="k">Telegram-канал</div><div class="v">${lead.tg_username ? `<a href="https://t.me/${esc(lead.tg_username)}" target="_blank" rel="noopener">@${esc(lead.tg_username)}</a>` : 'данных нет'}</div></div>
      </div>`;

    const msg = lead.message_first || '';
    const hasMessage = !!msg;
    const canSend = hasMessage && lead.status === 'message_ready' && lead.contact_type === 'telegram';
    const msgBlock = hasMessage ? `
      <div class="message-box" id="first-message-text">${esc(msg)}</div>
      <div class="message-meta"><span>${msg.length} символов · ${esc(lead.message_status || 'подготовлено')}</span><span>${lead.first_touch_at ? 'отправлено ' + esc(fmtDateTime(lead.first_touch_at)) : 'черновик'}</span></div>
      <div class="message-actions">
        <button class="btn small" data-action="copy-message">Скопировать</button>
        <button class="btn small" data-action="regen-message">Перегенерировать</button>
        ${canSend ? `<button class="btn small primary" data-action="send-message">Отправить в Telegram</button>` : ''}
        ${hasMessage && lead.status === 'message_ready' && lead.contact_type !== 'telegram' ? `<span class="faint" style="font-size:11px;align-self:center">Контакт не в Telegram — отправьте сообщение вручную по ссылке</span>` : ''}
      </div>` : `<div class="muted">Сообщение ещё не подготовлено.</div>`;

    const followup = lead.message_followup ? `
      <div class="drawer-section">
        <h4>Повторное касание (24–48ч)</h4>
        <div class="message-box" id="followup-message-text">${esc(lead.message_followup)}</div>
        <div class="message-meta"><span>${lead.message_followup.length} символов</span><span>${lead.followup_sent_at ? 'отправлено ' + esc(fmtDateTime(lead.followup_sent_at)) : (lead.followup_due_at ? 'запланировано на ' + esc(fmtDateTime(lead.followup_due_at)) : 'ожидает ответа')}</span></div>
        <div class="message-actions"><button class="btn small" data-action="copy-followup">Скопировать</button></div>
      </div>` : '';

    const messages = (lead.messages || []).map((m) => `
      <div class="msg-row ${m.direction === 'in' ? 'in' : ''}">
        <div class="msg-head"><span>${m.direction === 'in' ? 'Входящее' : (m.kind === 'follow_up' ? 'Follow-up' : 'Первое касание')} · ${esc(m.status)}${m.account ? ' · ' + esc(m.account) : ''}</span><span>${esc(fmtDateTime(m.sent_at || m.created_at))}</span></div>
        <div class="msg-text">${esc(m.text)}</div>
      </div>`).join('');
    const events = (lead.events || []).slice(-14).map((e) => `
      <div class="mini-event"><time>${esc(fmtTime(e.created_at))}</time><span>${esc(e.message)}</span></div>`).join('');

    const evidence = lead.evidence_summary || {};
    const evidenceLine = [];
    if (evidence.tme_kind) evidenceLine.push(`t.me: ${evidence.tme_kind}`);
    if (evidence.tme_posts) evidenceLine.push(`постов: ${evidence.tme_posts}`);
    if (evidence.search_results) evidenceLine.push(`результатов поиска: ${evidence.search_results}`);
    if (evidence.website_pages) evidenceLine.push(`страниц сайта: ${evidence.website_pages}`);
    if (evidence.prices && evidence.prices.length) evidenceLine.push(`цен на сайте: ${evidence.prices.length}`);

    $('#drawer-content').innerHTML = `
      <div class="drawer-top">
        <div>
          <div class="eyebrow">КАРТОЧКА ЭКСПЕРТА · #${lead.id}</div>
          <h2>${esc(lead.name || 'Без имени')}</h2>
          <div class="drawer-sub">${esc(lead.niche_label || '')}${lead.activity && lead.activity !== 'данных нет' ? ' · ' + esc(lead.activity) : ''}</div>
        </div>
        <button class="icon-btn" data-action="close-drawer" title="Закрыть">✕</button>
      </div>
      <div class="drawer-actions">
        <select id="lead-status-select" title="Статус взаимодействия">${statusOptions}</select>
        ${badge(lead.status)}
        <button class="btn small" data-action="analyze">${lead.analysis ? 'Переанализировать' : 'Провести анализ'}</button>
        ${lead.analysis ? `<button class="btn small" data-action="regen-message">${hasMessage ? 'Перегенерировать сообщение' : 'Подготовить сообщение'}</button>` : ''}
        ${contactCta}
      </div>
      ${lead.last_error ? `<div class="tg-note" style="color:var(--danger);margin-top:6px">Последняя ошибка: ${esc(lead.last_error)}</div>` : ''}

      <div class="drawer-section">
        <h4>Контакты и аудитория</h4>
        ${contactKv}
        <div style="margin-top:8px" class="contact-links">${socials || '<div class="muted">Социальные сети не найдены</div>'}</div>
      </div>

      <div class="drawer-section">
        <h4>Действующие продукты и стоимость</h4>
        ${products}
      </div>

      <div class="drawer-section">
        <h4>Анализ бизнеса эксперта</h4>
        ${renderAnalysis(lead)}
      </div>

      <div class="drawer-section">
        <h4>Первое сообщение</h4>
        ${msgBlock}
      </div>
      ${followup}

      <div class="drawer-section">
        <h4>Переписка</h4>
        ${messages ? `<div class="msg-history">${messages}</div>` : '<div class="muted">Сообщений пока нет.</div>'}
      </div>

      <div class="drawer-section">
        <h4>Источники информации</h4>
        ${sources}
        ${evidenceLine.length ? `<div class="faint" style="font-size:11px;margin-top:7px">Собрано свидетельств: ${esc(evidenceLine.join(' · '))}</div>` : ''}
      </div>

      <div class="drawer-section">
        <h4>Заметки</h4>
        <textarea class="notes-area" id="lead-notes" placeholder="Заметки по лиду…">${esc(lead.notes || '')}</textarea>
      </div>

      <div class="drawer-section">
        <h4>История лида</h4>
        <div class="mini-events">${events || '<div class="muted">Событий пока нет.</div>'}</div>
      </div>
    `;
  }

  async function drawerAction(action) {
    const lead = S.leadDetail;
    if (!lead || S.drawerBusy) return;
    if (action === 'close-drawer') { closeDrawer(); return; }
    if (action === 'toggle-socials') { S.showAllSocials = !S.showAllSocials; renderDrawer(); return; }
    if (action === 'copy-message') { copyText(lead.message_first || ''); return; }
    if (action === 'copy-followup') { copyText(lead.message_followup || ''); return; }
    const id = lead.id;
    setDrawerBusy(true);
    try {
      if (action === 'analyze') {
        toast('Анализируем бизнес эксперта…');
        S.leadDetail = await api(`/api/leads/${id}/analyze`, { method: 'POST' });
        toast('Анализ готов', 'ok');
      } else if (action === 'regen-message') {
        if (!lead.analysis) { toast('Сначала проведите анализ', 'error'); return; }
        toast('Готовим персонализированное сообщение…');
        S.leadDetail = await api(`/api/leads/${id}/generate-message`, { method: 'POST', body: { force: true } });
        toast('Сообщение готово', 'ok');
      } else if (action === 'send-message') {
        toast('Отправляем сообщение в Telegram…');
        const res = await api(`/api/leads/${id}/send`, { method: 'POST' });
        S.leadDetail = res.lead;
        toast('Сообщение отправлено', 'ok');
      }
      renderDrawer();
      await refreshState();
      await refreshLeads();
    } catch (e) {
      toast(e.message, 'error');
      await reloadLead(id);
    } finally {
      setDrawerBusy(false);
    }
  }

  // ------------------------------------------------------------------ telegram modal
  function tgAccountStatusLabel(acc) {
    if (acc.connected && acc.status !== 'stopped') return 'подключён';
    if (acc.status === 'stopped') return 'остановлен';
    if (acc.status === 'paused_24h') return 'пауза 24ч';
    if (acc.status === 'cooldown') return 'FloodWait-пауза';
    return 'нужен вход';
  }

  function telegramAddFormHtml() {
    return `
      <form id="tg-add-form" class="form" style="padding:0;gap:10px" autocomplete="off">
        <div class="tg-note">
          Введите номер телефона — остальное уже подставлено. Данные сохранятся локально в <code>data/accounts.json</code>
          (файл не попадает в Git и не отдаётся API).
          <br>Прокси не нужен: используется прямое подключение вашего ПК (если на ПК включён VPN, трафик идёт через него).
        </div>
        <label>Телефон
          <input id="tg-add-phone" type="tel" placeholder="+79990000000" required>
        </label>
        <label>api_id <span class="hint">публичный ключ Telegram Desktop уже подставлен</span>
          <input id="tg-add-api-id" type="number" inputmode="numeric" value="2040" placeholder="2040">
        </label>
        <label>api_hash <span class="hint">публичный ключ Telegram Desktop уже подставлен</span>
          <input id="tg-add-api-hash" type="text" value="b18441a1ff607e10a989891a5462e627" placeholder="api_hash" autocomplete="off">
        </label>
        <label>Имя аккаунта <span class="hint">необязательно; по умолчанию main</span>
          <input id="tg-add-name" type="text" placeholder="main" maxlength="32">
        </label>
        <div class="form-actions" style="justify-content:flex-start">
          <button type="submit" class="btn primary">Получить код в Telegram →</button>
        </div>
      </form>`;
  }

  function renderTelegramModal() {
    const tg = (S.state && S.state.telegram) || {};
    const accounts = tg.accounts || [];
    const body = $('#telegram-modal-body');
    const login = S.login;
    let html = '';
    if (!accounts.length) {
      html += telegramAddFormHtml();
    } else {
      html += `<div class="tg-note">${esc(tg.instructions || '')}</div>`;
      for (const acc of accounts) {
        const isLoginHere = login.name === acc.name && login.stage;
        let actions = '';
        if (isLoginHere && login.stage === 'code') {
          actions = `
            <div class="tg-login-form">
              <input type="text" inputmode="numeric" autocomplete="one-time-code" id="tg-code-input" placeholder="Код из Telegram или SMS" ${login.busy ? 'disabled' : ''}>
              <button class="btn small primary" data-tg-action="submit-code" data-name="${esc(acc.name)}" ${login.busy ? 'disabled' : ''}>Подтвердить</button>
              <button class="btn small ghost" data-tg-action="cancel-login" ${login.busy ? 'disabled' : ''}>Отмена</button>
            </div>
            ${login.error ? `<div class="worker-err" style="margin-top:6px">${esc(login.error)}</div>` : ''}`;
        } else if (isLoginHere && login.stage === 'password') {
          actions = `
            <div class="tg-login-form">
              <input type="password" id="tg-password-input" placeholder="Облачный пароль (2FA)" ${login.busy ? 'disabled' : ''}>
              <button class="btn small primary" data-tg-action="submit-password" data-name="${esc(acc.name)}" ${login.busy ? 'disabled' : ''}>Войти</button>
              <button class="btn small ghost" data-tg-action="cancel-login" ${login.busy ? 'disabled' : ''}>Отмена</button>
            </div>
            ${login.error ? `<div class="worker-err" style="margin-top:6px">${esc(login.error)}</div>` : ''}`;
        } else {
          if (!acc.connected) {
            actions += `<button class="btn small primary" data-tg-action="start-login" data-name="${esc(acc.name)}">Войти по коду</button>`;
          }
          if (acc.status === 'stopped' || acc.status === 'paused_24h' || acc.status === 'cooldown') {
            actions += `<button class="btn small" data-tg-action="resume" data-name="${esc(acc.name)}">Возобновить вручную</button>`;
          }
        }
        const pace = Number(acc.pace_multiplier || 1);
        html += `
          <div class="tg-account">
            <div class="tg-account-head">
              <div>
                <div class="tg-account-name">${esc(acc.name)} <span class="faint" style="font-weight:400">· ${esc(acc.phone_masked || '')}</span></div>
                <div class="tg-account-meta">
                  Статус: <strong>${esc(tgAccountStatusLabel(acc))}</strong>${acc.warmed ? ' · прогретый' : ' · новый'}${acc.has_proxy ? ' · через прокси' : ''}<br>
                  Холодных сегодня: ${fmtNum(acc.sent_today || 0)} / ${fmtNum(acc.daily_limit || 0)} · тёплых за час: ${fmtNum(acc.sent_hour || 0)} / ${fmtNum(acc.hour_limit || 0)} · FloodWait сегодня: ${fmtNum(acc.flood_count_today || 0)}${pace !== 1 ? ` · темп ×${pace.toFixed(2)}` : ''}
                  ${acc.cooldown_until ? `<br>Пауза до: ${esc(fmtDateTime(acc.cooldown_until))}` : ''}
                  ${acc.last_error ? `<br><span style="color:var(--danger)">Ошибка: ${esc(acc.last_error)}</span>` : ''}
                </div>
              </div>
            </div>
            ${actions ? `<div class="tg-account-actions" style="${isLoginHere ? 'display:block' : ''}">${actions}</div>` : ''}
          </div>`;
      }
      if (S.showAddAccount) {
        html += telegramAddFormHtml();
      } else {
        html += `<div><button class="btn small ghost" data-tg-action="toggle-add-account">+ Добавить / изменить аккаунт</button></div>`;
      }
      html += `<div class="tg-note">Лимиты: холодные DM — 45–120 сек между сообщениями, 40/день для нового аккаунта и 80–150 для прогретого, партии по 10 с паузой 2–5 мин. Тёплые DM — 15–30/час. FloodWait: ожидание +30%, второй раз за день — темп −20%, третий — стоп на 24 часа.</div>`;
    }
    body.innerHTML = html;
    const firstInput = body.querySelector('#tg-code-input, #tg-password-input, #tg-add-phone');
    if (firstInput && !login.busy) firstInput.focus();
  }

  function openTelegramModal() {
    S.modalTelegramOpen = true;
    S.showAddAccount = false;
    $('#modal-telegram').classList.remove('hidden');
    renderTelegramModal();
  }
  function closeTelegramModal() {
    S.modalTelegramOpen = false;
    S.showAddAccount = false;
    S.login = { name: null, stage: null, error: '', busy: false };
    $('#modal-telegram').classList.add('hidden');
  }

  async function submitTelegramAccount(ev) {
    ev.preventDefault();
    const name = ($('#tg-add-name')?.value || '').trim();
    const phone = ($('#tg-add-phone')?.value || '').trim();
    const apiIdRaw = ($('#tg-add-api-id')?.value || '').trim();
    const apiId = apiIdRaw ? Number(apiIdRaw) : null;
    const apiHash = ($('#tg-add-api-hash')?.value || '').trim();
    if (!phone) {
      toast('Укажите номер телефона', 'error');
      return;
    }
    if (apiIdRaw && (!Number.isFinite(apiId) || apiId <= 0)) {
      toast('api_id должен быть положительным числом', 'error');
      return;
    }
    const btn = ev.target.querySelector('button[type="submit"]');
    if (btn) btn.disabled = true;
    try {
      const res = await api('/api/telegram/accounts', {
        method: 'POST',
        body: { name: name || null, phone, api_id: apiId, api_hash: apiHash || null },
      });
      S.showAddAccount = false;
      toast(`Аккаунт «${res.name}» сохранён. Отправляю код в Telegram…`, 'ok');
      await refreshState();
      await telegramAction('start-login', res.name);
    } catch (e) {
      toast(e.message, 'error');
      if (btn) btn.disabled = false;
    }
  }

  async function telegramAction(action, name, button) {
    const login = S.login;
    try {
      if (action === 'start-login') {
        S.login = { name, stage: null, error: '', busy: true };
        renderTelegramModal();
        const res = await api('/api/telegram/login/start', { method: 'POST', body: { name } });
        if (res.status === 'already_authorized') {
          toast('Аккаунт уже авторизован', 'ok');
          S.login = { name: null, stage: null, error: '', busy: false };
          await refreshState();
        } else {
          S.login = { name, stage: 'code', error: '', busy: false };
          toast('Код подтверждения отправлен в Telegram', 'ok');
        }
        renderTelegramModal();
      } else if (action === 'submit-code') {
        const code = ($('#tg-code-input')?.value || '').trim();
        if (!code) { S.login.error = 'Введите код подтверждения'; renderTelegramModal(); return; }
        S.login.busy = true; S.login.error = '';
        renderTelegramModal();
        const res = await api('/api/telegram/login/code', { method: 'POST', body: { name, code } });
        if (res.status === 'password_needed') {
          S.login = { name, stage: 'password', error: '', busy: false };
          toast('Включена двухфакторная защита — введите облачный пароль');
        } else {
          S.login = { name: null, stage: null, error: '', busy: false };
          toast('Telegram-аккаунт подключён', 'ok');
          await refreshState();
        }
        renderTelegramModal();
      } else if (action === 'submit-password') {
        const password = ($('#tg-password-input')?.value || '');
        if (!password) { S.login.error = 'Введите пароль'; renderTelegramModal(); return; }
        S.login.busy = true; S.login.error = '';
        renderTelegramModal();
        await api('/api/telegram/login/password', { method: 'POST', body: { name, password } });
        S.login = { name: null, stage: null, error: '', busy: false };
        toast('Telegram-аккаунт подключён', 'ok');
        await refreshState();
        renderTelegramModal();
      } else if (action === 'cancel-login') {
        S.login = { name: null, stage: null, error: '', busy: false };
        renderTelegramModal();
      } else if (action === 'resume') {
        await api(`/api/telegram/accounts/${encodeURIComponent(name)}/resume`, { method: 'POST' });
        toast('Аккаунт возобновлён', 'ok');
        await refreshState();
        renderTelegramModal();
      } else if (action === 'toggle-add-account') {
        S.showAddAccount = !S.showAddAccount;
        renderTelegramModal();
      }
    } catch (e) {
      if (S.login.name === name && S.login.stage) {
        S.login.busy = false;
        S.login.error = e.message;
        renderTelegramModal();
      } else {
        S.login = { name: null, stage: null, error: '', busy: false };
        renderTelegramModal();
        toast(e.message, 'error');
      }
    }
  }

  // ------------------------------------------------------------------ actions
  async function startSession(mode) {
    const niche = selectedNiche();
    if (!niche) { toast('Сначала выберите нишу слева', 'error'); return; }
    try {
      const session = await api('/api/sessions', { method: 'POST', body: { niche_id: niche.id, mode } });
      toast(`Агент запущен: сессия #${session.id} (${MODE_LABELS[mode] || mode})`, 'ok');
      await refreshState();
    } catch (e) {
      toast(e.message, 'error');
    }
  }

  async function stopSelectedSession() {
    const niche = selectedNiche();
    if (!niche) return;
    const active = activeSessionForNiche(niche.id);
    if (!active) { toast('В выбранной нише нет активной сессии', 'error'); return; }
    try {
      await api(`/api/sessions/${active.id}/stop`, { method: 'POST' });
      toast('Останавливаем агента…', 'ok');
      await refreshState();
    } catch (e) { toast(e.message, 'error'); }
  }

  async function resetContext(sessionId = null) {
    try {
      const res = await api('/api/context/reset', { method: 'POST', body: sessionId ? { session_id: sessionId } : {} });
      if (res.reset > 0) toast(`Контекст сброшен (${res.reset}). Чекпоинт сохранён, инструкции перечитаны.`, 'ok');
      else toast('Активных контекстов нет — агент не запущен');
      await refreshState();
    } catch (e) { toast(e.message, 'error'); }
  }

  async function runAllNiches() {
    if (!S.state) return;
    const running = new Set((S.state.sessions || []).map((s) => s.niche_id));
    const limit = S.state.limits.max_concurrent_sessions || 3;
    const free = Math.max(0, limit - running.size);
    if (!free) { toast(`Уже работает максимум агентов (${limit})`, 'error'); return; }
    const candidates = S.state.niches.filter((n) => n.enabled && !running.has(n.id));
    if (!candidates.length) { toast('Нет включённых ниш без запущенного агента'); return; }
    let started = 0;
    for (const n of candidates.slice(0, free)) {
      try {
        await api('/api/sessions', { method: 'POST', body: { niche_id: n.id, mode: 'full' } });
        started += 1;
      } catch (e) { toast(e.message, 'error'); break; }
    }
    if (started) toast(`Запущено агентов: ${started}`, 'ok');
    await refreshState();
  }

  async function addNiche(event) {
    event.preventDefault();
    const form = event.target;
    const fd = new FormData(form);
    try {
      const niche = await api('/api/niches', {
        method: 'POST',
        body: { name: String(fd.get('name') || ''), kind: String(fd.get('kind') || 'soft'), keywords: String(fd.get('keywords') || '') },
      });
      form.reset();
      closeModal('modal-niche');
      S.selectedNicheId = niche.id;
      localStorage.setItem('bardin.niche', String(niche.id));
      toast(`Ниша «${niche.name}» добавлена`, 'ok');
      await refreshState();
    } catch (e) { toast(e.message, 'error'); }
  }

  function openModal(id) { $('#' + id).classList.remove('hidden'); }
  function closeModal(id) { $('#' + id).classList.add('hidden'); }

  // ------------------------------------------------------------------ refresh loop
  async function refreshState() {
    try {
      const st = await api('/api/state');
      S.state = st;
      if (!S.selectedNicheId || !st.niches.some((n) => n.id === S.selectedNicheId)) {
        // Prefer a niche that already has leads (or an active agent), otherwise the first enabled one.
        const withLeads = st.niches
          .filter((n) => n.stats && n.stats.leads > 0)
          .sort((a, b) => b.stats.leads - a.stats.leads)[0];
        const first = withLeads || st.niches.find((n) => n.enabled) || st.niches[0];
        S.selectedNicheId = first ? first.id : null;
        if (S.selectedNicheId) localStorage.setItem('bardin.niche', String(S.selectedNicheId));
      }
      renderSidebar();
      renderTopbar();
      renderCounters();
      renderWorkers();
      renderTelegramSidebar();
      renderLlmLine();
      renderTokens();
      if (S.tab === 'events') renderEvents();
      await refreshLeads();
      if (S.openLeadId && !S.drawerBusy) {
        try {
          const detail = await api(`/api/leads/${S.openLeadId}`);
          S.leadDetail = detail;
          renderDrawer();
        } catch (e) { /* drawer may be closed */ }
      }
    } catch (e) {
      console.error(e);
    }
  }

  function poll() {
    if (S.pollBusy) return;
    S.pollBusy = true;
    refreshState().finally(() => { S.pollBusy = false; });
  }

  // ------------------------------------------------------------------ event wiring
  function bind() {
    // sidebar niches
    $('#niche-list').addEventListener('click', async (ev) => {
      const toggle = ev.target.closest('[data-toggle-niche]');
      if (toggle) {
        ev.stopPropagation();
        const id = Number(toggle.dataset.toggleNiche);
        try {
          await api(`/api/niches/${id}`, { method: 'PATCH', body: { enabled: toggle.checked } });
          await refreshState();
        } catch (e) { toast(e.message, 'error'); }
        return;
      }
      const item = ev.target.closest('[data-niche]');
      if (item) {
        S.selectedNicheId = Number(item.dataset.niche);
        localStorage.setItem('bardin.niche', String(S.selectedNicheId));
        renderSidebar();
        renderTopbar();
        refreshLeads();
      }
    });

    $('#btn-add-niche').addEventListener('click', () => openModal('modal-niche'));
    $('#form-niche').addEventListener('submit', addNiche);
    $('#btn-run-all').addEventListener('click', runAllNiches);
    $('#btn-start').addEventListener('click', () => startSession('full'));
    $('#btn-start-search').addEventListener('click', () => startSession('search'));
    $('#btn-start-outreach').addEventListener('click', () => startSession('outreach'));
    $('#btn-stop').addEventListener('click', stopSelectedSession);
    $('#btn-reset-context').addEventListener('click', () => resetContext(null));
    $('#btn-telegram').addEventListener('click', openTelegramModal);
    $('#model-select').addEventListener('change', async (ev) => {
      const model = ev.target.value;
      if (!model) return;
      try {
        const res = await api('/api/settings/model', { method: 'POST', body: { model } });
        toast(`Выбрана модель: ${res.label || shortModel(model)}`, 'ok');
        await refreshState();
      } catch (e) {
        toast(e.message, 'error');
        await refreshState();
      }
    });

    // close buttons / backdrops
    document.addEventListener('click', (ev) => {
      const close = ev.target.closest('[data-close]');
      if (close) closeModal(close.dataset.close);
    });
    $$('.modal-backdrop').forEach((backdrop) => {
      backdrop.addEventListener('click', (ev) => {
        if (ev.target !== backdrop) return;
        if (backdrop.id === 'modal-telegram') closeTelegramModal();
        else backdrop.classList.add('hidden');
      });
    });

    // workers
    $('#workers-grid').addEventListener('click', async (ev) => {
      const stop = ev.target.closest('[data-session-stop]');
      if (stop) {
        try {
          await api(`/api/sessions/${stop.dataset.sessionStop}/stop`, { method: 'POST' });
          toast('Останавливаем агента…', 'ok');
          await refreshState();
        } catch (e) { toast(e.message, 'error'); }
        return;
      }
      const reset = ev.target.closest('[data-session-reset]');
      if (reset) { resetContext(Number(reset.dataset.sessionReset)); }
    });

    // tabs
    $$('.tab').forEach((tab) => {
      tab.addEventListener('click', () => {
        S.tab = tab.dataset.tab;
        $$('.tab').forEach((t) => t.classList.toggle('active', t === tab));
        $('#leads-view').classList.toggle('hidden', S.tab !== 'leads');
        $('#events-view').classList.toggle('hidden', S.tab !== 'events');
        $('#leads-filters').classList.toggle('hidden', S.tab !== 'leads');
        if (S.tab === 'leads') renderLeads(); else renderEvents();
      });
    });

    // filters
    $('#status-filter').addEventListener('change', (ev) => {
      S.statusFilter = ev.target.value;
      refreshLeads();
    });
    $('#lead-search').addEventListener('input', (ev) => {
      S.search = ev.target.value;
      clearTimeout(S.searchTimer);
      S.searchTimer = setTimeout(refreshLeads, 220);
    });

    // leads table
    $('#leads-view').addEventListener('click', (ev) => {
      if (ev.target.closest('[data-stop-row]')) return;
      const row = ev.target.closest('tr[data-lead-id]');
      if (row) openLead(Number(row.dataset.leadId));
    });

    // drawer
    $('#drawer-backdrop').addEventListener('click', (ev) => {
      if (ev.target === $('#drawer-backdrop')) closeDrawer();
    });
    $('#drawer-content').addEventListener('click', (ev) => {
      const btn = ev.target.closest('[data-action]');
      if (btn) drawerAction(btn.dataset.action);
    });
    $('#drawer-content').addEventListener('change', async (ev) => {
      if (ev.target.id === 'lead-status-select' && S.leadDetail) {
        const status = ev.target.value;
        try {
          S.leadDetail = await api(`/api/leads/${S.leadDetail.id}`, { method: 'PATCH', body: { status } });
          toast('Статус обновлён', 'ok');
          renderDrawer();
          await refreshState();
        } catch (e) { toast(e.message, 'error'); await reloadLead(S.leadDetail.id); }
      }
    });
    $('#drawer-content').addEventListener('focusout', async (ev) => {
      if (ev.target.id === 'lead-notes' && S.leadDetail) {
        const notes = ev.target.value;
        if (notes === (S.leadDetail.notes || '')) return;
        try {
          await api(`/api/leads/${S.leadDetail.id}`, { method: 'PATCH', body: { notes } });
          S.leadDetail.notes = notes;
          toast('Заметка сохранена', 'ok');
        } catch (e) { toast(e.message, 'error'); }
      }
    });

    // telegram modal
    $('#telegram-modal-body').addEventListener('click', (ev) => {
      const btn = ev.target.closest('[data-tg-action]');
      if (!btn) return;
      telegramAction(btn.dataset.tgAction, btn.dataset.name, btn);
    });
    $('#telegram-modal-body').addEventListener('submit', (ev) => {
      if (ev.target && ev.target.id === 'tg-add-form') submitTelegramAccount(ev);
    });
    $('#telegram-modal-body').addEventListener('keydown', (ev) => {
      if (ev.key !== 'Enter') return;
      if (ev.target.id === 'tg-code-input') {
        ev.preventDefault();
        const btn = $('[data-tg-action="submit-code"]');
        if (btn) telegramAction('submit-code', btn.dataset.name, btn);
      } else if (ev.target.id === 'tg-password-input') {
        ev.preventDefault();
        const btn = $('[data-tg-action="submit-password"]');
        if (btn) telegramAction('submit-password', btn.dataset.name, btn);
      }
    });

    // Esc
    document.addEventListener('keydown', (ev) => {
      if (ev.key !== 'Escape') return;
      if (!$('#modal-telegram').classList.contains('hidden')) closeTelegramModal();
      else if (!$('#modal-niche').classList.contains('hidden')) closeModal('modal-niche');
      else if (S.openLeadId) closeDrawer();
    });
  }

  // ------------------------------------------------------------------ boot
  function boot() {
    const params = new URLSearchParams(window.location.search);
    if (params.get('niche')) {
      const nid = Number(params.get('niche'));
      if (nid) { S.selectedNicheId = nid; localStorage.setItem('bardin.niche', String(nid)); }
    }
    if (params.get('lead')) S.initialLeadId = Number(params.get('lead')) || null;
    const openTelegramOnBoot = params.get('telegram') === '1';
    bind();
    refreshState().then(() => {
      if (S.initialLeadId) openLead(S.initialLeadId);
      if (openTelegramOnBoot) openTelegramModal();
    });
    setInterval(poll, 2500);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
