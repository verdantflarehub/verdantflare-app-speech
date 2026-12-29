// Bound to one Dashboard instance. The host resolves the project and every byte transfer.
function setupWriting(input, counter) {
  const hint = input.ownerDocument.createElement('small')
  hint.className = 'vf-writing-hint'
  hint.setAttribute('role', 'status')
  counter.parentElement.after(hint)
  input.classList.add('write-main')
  let saved = input.value, composing = false, rejected = false
  const count = () => Array.from(input.value).length
  const update = (limit = 5000) => {
    const size = count()
    const cap = Math.min(limit, 5000)
    if (!composing && size <= 5000 && saved !== input.value) {
      saved = input.value
      rejected = false
    }
    counter.textContent = size + '/5000'
    hint.textContent = rejected ? '本次输入超过 5000 字，已保留原文。' :
      size > cap ? '当前上限 ' + cap + ' 字，已超出 ' + (size - cap) + ' 字。' :
      cap < 5000 ? '当前模型最多提交 ' + cap + ' 字' : ''
    hint.classList.toggle('is-error', rejected || size > cap)
    return composing || size > cap
  }
  input.addEventListener('compositionstart', () => { composing = true })
  input.addEventListener('compositionend', () => {
    composing = false
    input.dispatchEvent(new Event('input', { bubbles: true }))
  })
  input.addEventListener('input', () => {
    if (composing) return
    rejected = count() > 5000
    if (rejected) input.value = saved
  }, true)
  update()
  return update
}
function createSpeechStudio(root, sdk) {
  const el = name => root.querySelector("#sc" + name);
  const checkWriting = setupWriting(el("Text"), el("Size"));
  // Keep drag state inside the mounted application; no document listeners.
  function setupSplit(desk, form) {
    desk.classList.add('vf-desk')
    form.classList.add('vf-form')
    const grip = desk.ownerDocument.createElement('div')
    grip.className = 'vf-split'
    grip.tabIndex = 0
    grip.setAttribute('role','separator')
    grip.setAttribute('aria-label','调整设置和预览宽度')
    grip.setAttribute('aria-orientation','vertical')
    grip.setAttribute('aria-valuemin','360')
    grip.title = '左右拖动或用方向键调宽，双击等分，Home 恢复，Esc 撤销'
    form.after(grip)
    let drag
    let preferred = 462
    const width = () => form.offsetWidth
    function size(n) {
      const max = Math.max(360, desk.clientWidth - 481)
      const value = Math.min(max, Math.max(360, Math.round(n)))
      desk.style.setProperty('--vf-width', value + 'px')
      grip.setAttribute('aria-valuemax', max)
      grip.setAttribute('aria-valuenow', value)
      return value
    }
    const restore = () => size(preferred)
    const observer = new ResizeObserver(() => {
      // Wujie shares the host viewport; the navigation rail is outside this grid.
      desk.classList.toggle('vf-stacked', desk.offsetWidth < 841)
      if (desk.clientWidth) restore()
    })
    observer.observe(desk)
    grip.onfocus = restore
    grip.onpointerdown=e=>{
      if(e.button!==0||drag)return;
      e.preventDefault();
      grip.focus({preventScroll:true});
      grip.setPointerCapture(e.pointerId);
      drag={id:e.pointerId,x:e.clientX,start:width()};
    };
    grip.onpointermove=e=>{
      if(drag?.id!==e.pointerId)return;
      if(Math.abs(e.clientX-drag.x)<4&&!drag.moved)return;
      drag.moved=true;
      desk.classList.add('vf-drag');
      size(drag.start+e.clientX-drag.x);
    };
    function finish(commit){
      if(!drag)return;
      if(commit&&drag.moved)preferred=width();
      const id=drag.id;
      drag=null;
      desk.classList.remove('vf-drag');
      if(grip.hasPointerCapture(id))grip.releasePointerCapture(id);
      restore();
    }
    grip.onpointerup=e=>{if(drag?.id===e.pointerId)finish(true)};
    grip.onlostpointercapture=grip.onpointercancel=()=>finish(false);
    grip.ondblclick=()=>{preferred=size((desk.clientWidth-1)/2)};
    grip.onkeydown=e=>{
      if(e.key==='Escape'&&drag){e.preventDefault();finish(false);return}
      const keys={ArrowLeft:width()-16,ArrowRight:width()+16,Home:462,Enter:(desk.clientWidth-1)/2};
      if(drag||!Object.hasOwn(keys,e.key))return;
      e.preventDefault();
      preferred=size(keys[e.key]);
    };
  }

  // Native popover: light dismissal, Escape, and no clipping by the scrolling form.
  function bindModels(trigger, popup, search, render) {
    popup.setAttribute('popover', 'auto')
    trigger.setAttribute('aria-expanded', 'false')
    const close = () => { if (popup.matches(':popover-open')) popup.hidePopover() }
    const start = () => {
      const rect = trigger.getBoundingClientRect()
      const viewport = trigger.ownerDocument.documentElement.clientHeight
      const above = rect.top > viewport - rect.bottom && viewport - rect.bottom < 295
      popup.style.left = rect.left + 'px'
      popup.style.width = rect.width + 'px'
      popup.style.top = above ? 'auto' : rect.bottom + 5 + 'px'
      popup.style.bottom = above ? viewport - rect.top + 5 + 'px' : 'auto'
      popup.style.maxHeight = Math.max(115, (above ? rect.top : viewport - rect.bottom) - 16) + 'px'
    }
    trigger.onclick = () => {
      if (popup.matches(':popover-open')) return close()
      search.value = ''
      render()
      popup.showPopover()
      start()
      search.focus({preventScroll:true})
    }
    popup.ontoggle = () => trigger.setAttribute('aria-expanded', String(popup.matches(':popover-open')))
    search.oninput = render
    search.onkeydown = e => {
      if (e.key === 'Enter' || e.key === 'ArrowDown') {
        e.preventDefault()
        popup.querySelector('button')?.focus()
      }
    }
    trigger.closest('.writing-stack').addEventListener('scroll', close)
    return close
  }
  const desk = el("Text").closest("#studio")
  const controls = desk.querySelector('.writing-stack')
  setupSplit(desk, controls.parentElement)
  const trigger = controls.querySelector('.vf-choice')
  const search = controls.querySelector('input[type=search]')
  const optionsBox = controls.querySelector('.vf-menu')
  const closeModels = bindModels(trigger, optionsBox, search, () => {
    const target = optionsBox.querySelector('div')
    target.replaceChildren()
    const term = search.value.trim().toLowerCase()
    for (const item of Array.from(el("Engine").options)) {
      const name = item.textContent
      if (!(name + ' 本地').toLowerCase().includes(term)) continue
      const button = desk.ownerDocument.createElement('button')
      button.type = 'button'
      button.setAttribute('aria-pressed', String(item.selected))
      button.append(trigger.firstElementChild.cloneNode(true), name, trigger.lastElementChild.cloneNode(true))
      button.onclick = () => {
        closeModels()
        trigger.focus({preventScroll:true})
        if (trigger.disabled || item.selected || !el("Engine").contains(item)) return
        el("Engine").value = item.value
        el("Engine").onchange()
      }
      target.append(button)
    }
    if (!target.children.length) target.textContent = '没有匹配的模型或渠道'
  })
  controls.querySelector('.vf-count button').onclick = () => {
    const input = el("Text")
    input.value = ''
    input.focus()
    sync()
  }
  let currentEngine, stale = true;
  const settings = new Map();
  const player = el("Audio");
  const modelNames = { indextts2: "IndexTTS 2", cosyvoice3: "CosyVoice 3" };
  const languages = { "zh-CN": "普通话", "yue-HK": "粤语", "en-US": "英语", "ja-JP": "日语", "ko-KR": "韩语" };
  let catalog = { engines: [], voices: [] };
  let visible = false, busy = false, epoch = 0, playback = 0, timer, selected, emotionId, pending = false;
  const call = (action, input = {}) => sdk.capabilities.call("speech.creation", { action, ...input });
  const model = () => catalog.engines.find(e => e.engine === el("Engine").value);
  const label = t => state.tasks.find(i => i.task_id === t.taskId)?.text || t.title || "个人配音";
  const time = n => [Math.floor(n / 60), Math.floor(n % 60)].map(x => String(x).padStart(2, "0")).join(":");
  const status = t => STATUS_TABS.find(x => x.key === t.status)?.label || "待核对";
  const message = (s, error = false) => {
    el("Message").textContent = s;
    el("Message").dataset.error = String(error);
  };
  const options = (select, items, previous = select.value) => {
    select.innerHTML = items.map(([value, name]) => `<option value="${esc(value)}">${esc(name)}</option>`).join("");
    if (items.some(([key]) => key === previous)) select.value = previous;
  };
  const manualLanguages = new Map();
  function syncLanguage(submitting = false) {
    const m = model();
    if (!m?.languages.length) return true;
    const lang = el("Lang");
    const note = el("Note");
    // Dialogue is content. Only an instruction in the separate performance field sets the language.
    const text = emotionId ? "" : note.value.normalize("NFKC").replace(/“[^”]*”|「[^」]*」|"[^"]*"/gu, " ");
    const requests = new Set();
    const aliases = { 国语: "普通话", 广东话: "粤语", 英文: "英语", 日文: "日语", 韩文: "韩语" };
    for (const part of text.split(/[,。;!?\n]/u)) {
      if (/不要|不用|避免|不能|禁止|或|口音|腔调|模仿/.test(part)) continue;
      const matches = part.matchAll(/(?:^|\s|用|以|使用|改成|切换到|语言[:为]?)\s*(普通话|国语|粤语|广东话|英文|英语|日语|日文|韩语|韩文)(?!歌|课|老师|单词)/gu);
      for (const [, name] of matches) {
        requests.add(aliases[name] || name);
      }
    }
    const wanted = requests.size === 1 ? [...requests][0] : undefined;
    const choice = wanted && m.languages.find(code => languages[code] === wanted);
    const manual = manualLanguages.get(m.engine);
    lang.value = m.languages.includes(manual) ? manual : choice || m.languages[0];
    if (!submitting || !wanted) return true;
    if (!choice) {
      note.setCustomValidity("表演提示要求" + wanted + "，当前模型支持" + m.languages.map(code => languages[code] || code).join("、") + "。");
      note.reportValidity();
      note.setCustomValidity("");
      return false;
    }
    return lang.value === choice ||
      confirm("表演提示要求" + wanted + "，已选" + languages[lang.value] + "。确定按手动选择生成？取消可返回修改。");
  }
  let quote, quoteEpoch = 0, quoting = false, retryQuote = false;
  function draft() {
    return {
      voiceId: el("Voice").value, engine: model()?.engine, text: el("Text").value, language: el("Lang").value,
      ...(emotionId ? { emotionId, alpha: Number(el("Alpha").value) } : { emotionText: el("Note").value })
    };
  }
  function discardQuote() {
    quoteEpoch++;
    quote = undefined;
    retryQuote = quoting = false;
    el("Cost").hidden = el("CancelQuote").hidden = true;
    el("Cost").textContent = "";
  }
  function editDraft() {
    discardQuote();
    sync();
  }
  function sync() {
    syncLanguage();
    const m = model();
    const limit = m?.limit || 300;

    const tooLong = checkWriting(limit);
    el("NoteSize").textContent = Array.from(el("Note").value).length + " / 200";
    el("Summary").textContent = (languages[el("Lang").value] || "本地") + " · 1 条";
    el("Generate").disabled = busy || stale || pending || !m || !el("Lang").value || !el("Voice").value || !el("Text").value.trim() || tooLong;
    if (quote && (pending || stale || quote.key !== JSON.stringify(draft()))) discardQuote();
    el("Generate").textContent = pending ? "等待回执" : quoting ? "正在查询…" :
      quote ? (quote.uncertain ? "接受未知费用并生成" : "确认生成") : retryQuote ? "重新查询" : "查看预计消耗";
    el("CancelQuote").disabled = busy && !quoting;
    el("Listen").disabled = busy || !el("Voice").value;
    el("Note").disabled = Boolean(emotionId);
    el("Emotion").disabled = busy || !m?.emotion || Boolean(el("Note").value.trim());
    el("Emotion").hidden = !m?.emotion;
    el("Emotion").querySelector("span").textContent = emotionId ? "已添加情绪参考 · 移除" : "↑　添加参考音频";
    el("AlphaRow").hidden = !emotionId;
    el("Upload").disabled = busy || !m;
    el("Add").disabled = busy || !m;
    el("Engine").disabled = busy || !m;
    trigger.disabled = el("Engine").disabled;
    trigger.querySelector('b').textContent = el("Engine").selectedOptions[0]?.textContent || '暂无模型';
    if (trigger.disabled) closeModels();
    el("Voice").disabled = busy || !el("Voice").value;
    el("Refresh").disabled = busy;
    el("Detail").disabled = !selected;
  }
  function fillVoice(id) {
    const m = model();
    options(el("Lang"), (m?.languages || []).map(l => [l, languages[l] || l]));
    const list = catalog.voices.filter(v => v.engine === m?.engine).map(v => [v.id, v.label]);
    options(el("Voice"), list.length ? list : [["", "添加第一条声线"]], id);
    el("Importer").hidden = !m || Boolean(list.length);
    sync();
  }
  async function refreshCatalog(id) {
    discardQuote();
    const current = epoch;
    stale = true;
    const response = await call("catalog");
    if (current !== epoch) return;
    catalog = response;
    options(el("Engine"), catalog.engines.map(m => [m.engine, modelNames[m.engine] || m.engine]));
    stale = false;
    currentEngine = model()?.engine;
    if (!model()?.emotion) emotionId = undefined;
    fillVoice(id);
    if (!model()) message("当前没有可用的本地模型，请先检查「模型」。", true);
  }
  function clock() {
    const duration = player.duration || 0;
    const pos = duration ? player.currentTime / duration : 0;
    el("Seek").value = pos;
    el("Cursor").style.left = (100 * pos) + "%";
    const bars = el("Bars").children;
    for (let i = 0; i < bars.length; i++) bars[i].classList.toggle("heard", i < pos * bars.length);
    el("Clock").textContent = time(player.currentTime) + " / " + time(duration);
  }
  player.ontimeupdate = clock;
  player.onloadedmetadata = () => {
    el("Ticks").innerHTML = [0, 1, 2, 3, 4].map(i => "<span>" + time(player.duration * i / 4) + "</span>").join("");
    el("Play").disabled = el("Seek").disabled = false;
    clock();
  };
  player.onplay = () => { el("Play").textContent = "Ⅱ"; el("Play").ariaLabel = "暂停"; };
  player.onpause = () => { el("Play").textContent = "▶"; el("Play").ariaLabel = "播放"; };
  player.volume = Number(el("Volume").value);
  el("Play").onclick = () => player.paused ? player.play().catch(() => message("请重新载入音频。", true)) : player.pause();
  el("Volume").oninput = e => { player.volume = Number(e.target.value); };
  el("Seek").oninput = e => { player.currentTime = Number(e.target.value) * player.duration; };
  function stop() {
    playback++;
    player.pause();
    player.removeAttribute("src");
    player.load();
    el("Play").disabled = el("Seek").disabled = true;
    el("Download").hidden = true;
    el("Download").removeAttribute("href");
    el("Versions").hidden = true;
    el("Bars").replaceChildren();
    el("Ticks").replaceChildren();
    clock();
  }
  async function waveform(url, ticket) {
    const context = new OfflineAudioContext(1, 1, 16000);
    const bytes = Uint8Array.from(atob(url.split(",")[1]), c => c.charCodeAt(0));
    const data = (await context.decodeAudioData(bytes.buffer)).getChannelData(0);
    if (ticket !== playback) return;
    const step = Math.ceil(data.length / 192);
    const peaks = [];
    for (let i = 0; i < data.length; i += step) {
      let peak = 0;
      for (let j = i; j < Math.min(i + step, data.length); j++) peak = Math.max(peak, Math.abs(data[j]));
      peaks.push(peak);
    }
    const scale = 90 / Math.max(...peaks, .01);
    el("Bars").innerHTML = peaks.map(x => `<b style="height:${Math.max(2, x * scale)}%"></b>`).join("");
    clock();
  }

  function selectTask(task) {
    selected = task;
    for (const row of el("Recent").querySelectorAll("button[data-take]")) {
      const active = row.dataset.taskId === task?.taskId;
      row.classList.toggle("active", active);
      row.setAttribute("aria-pressed", String(active));
    }
    el("Detail").disabled = !task;
  }
  async function listen(task, version = "original") {
    selectTask(task);
    stop();
    const ticket = playback;
    el("Title").textContent = task ? label(task) : el("Voice").selectedOptions[0].textContent;
    el("Caption").textContent = "正在读取音频…";
    const { url } = task ? await call("result", { taskId: task.taskId, version }) :
      await call("preview", { voiceId: el("Voice").value });
    if (ticket !== playback || !visible) return;
    player.src = url;
    const name = version === "original" ? "原始音频" : "剪辑版";
    const engine = task && (task.engine || state.tasks.find(t => t.task_id === task.taskId)?.engine)
    el("Caption").textContent = task ? [modelNames[engine] || engine,name].filter(Boolean).join(" · ") + " · " + new Date(task.createdAt).toLocaleString() : "声线参考 · 试听";
    if (task) {
      el("Download").href = url;
      el("Download").download = "speech-" + task.taskId.slice(-8) + "-" + version + ".wav";
      el("Download").hidden = el("Versions").hidden = false;
      el("Versions").querySelectorAll("button").forEach(b => b.classList.toggle("active", b.dataset.version === version));
    } else {
      player.play().catch(() => {});
    }
    await waveform(url, ticket).catch(() => {});
    sync();
  }

function schedule() {
    clearTimeout(timer);
    if (visible) timer = setTimeout(() => {
      if (busy) schedule();
      else run(() => history(false));
    }, 5000);
  }
  async function history(restore) {
    const ticket = epoch;
    if (restore || pending) {
      try {
        const recovered = await call("status");
        if (ticket !== epoch) return;
        pending = false;
        if (recovered) selected = recovered;
      } catch {
        pending = true;
        message("上次提交尚未核对，请刷新记录。不会自动重发。", true);
      }
    }
    const { tasks } = await call("history");
    if (ticket !== epoch) return;
    el("Recent").innerHTML = tasks.length ? tasks.map((t, index) =>
      `<button data-take="${index}"><span>${esc(label(t))}</span><small>${esc(status(t))} · ${esc(new Date(t.createdAt).toLocaleTimeString())}</small></button>`
    ).join("") : "<p>还没有配音作品。</p>";
    el("Recent").querySelectorAll("button").forEach(b => {
      const task = tasks[Number(b.dataset.take)];
      b.dataset.taskId = task.taskId;
      b.onclick = () => run(() => display(task));
    });
    const updated = tasks.find(t => t.taskId === selected?.taskId) || selected || (restore && tasks[0]);
    if (tasks.some(t => ["running", "pending"].includes(t.status))) schedule();
    if (updated && (restore || updated.status !== selected?.status || !selected)) await display(updated);
    else selectTask(selected);
    sync();
  }
  async function display(task) {
    if (task.status === "succeeded") {
      message("");
      await listen(task);
    } else {
      selectTask(task);
      stop();
      el("Title").textContent = label(task);
      const active = task.status === "pending" || task.status === "running";
      el("Caption").textContent = status(task) + (active ? " · 可离开页面，稍后在「我的作品」查看。" : " · 查看详情了解原因");
      if (active) schedule();
    }
    sync();
  }
  async function run(op, fallback = "读取失败，请刷新后重试。") {
    if (!visible || busy) return;
    const ticket = epoch;
    busy = true;
    sync();
    try { await op(); }
    catch (e) {
      if (ticket !== epoch) return;
      const code = e?.code || e?.message;
      if (code === "REQUEST_CANCELLED") message("");
      else if (code === "SESSION_EXPIRED" || code === "SESSION_REVOKED") message("应用会话已失效，请重新打开应用。", true);
      else message(code === "CAPABILITY_DENIED" ? "当前应用未获创作授权，请联系管理员检查应用配置。" : fallback, true);
      if (el("Caption").textContent === "正在读取音频…") el("Caption").textContent = "音频暂不可用，请刷新后重试。";
    } finally {
      if (ticket === epoch) { busy = false; sync(); notifyResize(); }
    }
  }
  function enableDrop(zone, receive) {
    zone.classList.add('vf-drop')
    zone.ondragover = event => {
      event.preventDefault()
      zone.classList.add('is-over')
    }
    zone.ondragleave = () => zone.classList.remove('is-over')
    zone.ondrop = event => {
      event.preventDefault()
      zone.classList.remove('is-over')
      // Studio captured the trusted drop; no path or bytes in the SDK request.
      receive((zone.dataset.dropTickets || '').split(',').filter(Boolean))
    }
  }

  function add(kind) {
    const voice = kind === "voice";
    if (!voice && emotionId) {
      emotionId = undefined;
      sync();
      return;
    }
    const name = el("Label").value.trim();
    if (voice && !name) {
      el("Label").focus();
      return message("请先填写声线名称。", true);
    }
    const ticket = epoch;
    const dialog = root.ownerDocument.createElement("dialog");
    dialog.className = "sc-import";
    dialog.innerHTML = `<strong></strong>
      <div class="vf-drop">
        <p>将已获授权的 WAV 拖到这里</p>
        <button type="button">选择文件</button>
        <small>单声道 PCM · 3–15 秒 · 不超过 2 MiB</small>
        <audio hidden controls></audio>
      </div>
      <p role="status"></p>
      <div class="sc-line"><button type="button">取消</button><button type="button" class="primary" disabled>确认导入</button></div>`;
    dialog.querySelector("strong").textContent = voice ? "添加声线" : "添加情绪参考";
    const [choose, cancel, done] = dialog.querySelectorAll("button");
    const audio = dialog.querySelector("audio");
    const status = dialog.querySelector("[role=status]");
    let selected;
    function release(item) {
      if (item) call("release", { handle: item.handle }).catch(() => {});
    }
    async function read(action, options) {
      if (choose.disabled) return;
      choose.disabled = done.disabled = true;
      try {
        const item = await call(action, options);
        if (!dialog.open || ticket !== epoch) { release(item); return; }
        release(selected);
        selected = item;
        audio.hidden = false;
        audio.src = item.url;
        status.textContent = "请试听，确认后才会导入。";
      } catch {
        status.textContent = "未添加，请检查 WAV 格式、时长和大小。";
      } finally { choose.disabled = false; done.disabled = !selected; }
    }
    choose.onclick = () => read("pick");
    enableDrop(dialog.querySelector(".vf-drop"), tickets => {
      if (tickets.length !== 1) { status.textContent = "请只拖入一段 WAV。"; return; }
      read("drop", { ticket: tickets[0] });
    });
    cancel.onclick = () => dialog.close();
    dialog.ondragover = dialog.ondrop = event => event.preventDefault();
    dialog.onclose = () => { audio.pause(); release(selected); dialog.remove(); };
    root.append(dialog);
    dialog.showModal();
    done.onclick = () => {
      if (!selected || ticket !== epoch || busy) return;
      const handle = selected.handle;
      selected = null;
      dialog.close();
      run(async () => {
        let result;
        try {
          result = await call("import", { kind, handle, engine: model().engine, ...(voice ? { label: name } : {}) });
        } finally { release({ handle }); }
        if (ticket !== epoch) return;
        if (voice) {
          await refreshCatalog(result.voiceId);
          if (el("Voice").value !== result.voiceId) throw new Error("VOICE_NOT_FOUND");
          el("Label").value = "";
        } else emotionId = result.emotionId;
        message(voice ? "声线已就绪，可以试听。" : "情绪参考已添加。");
      }, "导入未确认，请刷新声线并检查文件：单声道 PCM WAV，3–15 秒，不超过 2 MB。");
    };
  }
  el("Generate").onclick = () => {
    if (!syncLanguage(true)) return;
    const ticket = epoch;
    const input = draft();
    const key = JSON.stringify(input);
    if (!quote || quote.key !== key) {
      discardQuote();
      const check = quoteEpoch;
      quoting = true;
      el("CancelQuote").hidden = false;
      message("");
      return run(async () => {
        try {
          const answer = await call("quote", input);
          if (check !== quoteEpoch || ticket !== epoch || key !== JSON.stringify(draft())) return;
          if (typeof answer?.revision !== "string" || !answer.revision.trim() ||
              typeof answer.uncertain !== "boolean" || !Array.isArray(answer.lines) || !answer.lines.length ||
              answer.lines.some(line => typeof line !== "string" || !line.trim())) throw Error("INVALID_CREATION_QUOTE");
          el("Cost").textContent = answer.lines.join("\n");
          el("Cost").hidden = false;
          quote = { revision: answer.revision, uncertain: answer.uncertain, key };
        } catch (err) {
          if (check !== quoteEpoch || ticket !== epoch) return;
          retryQuote = true;
          el("CancelQuote").hidden = true;
          throw err;
        } finally {
          if (check === quoteEpoch) quoting = false;
        }
      }, "无法取得报价，已保留输入。请刷新核对声线或原任务后重查。");
    }
    const expectedRevision = quote.revision;
    discardQuote();
    run(async () => {
      pending = true;
      message("正在提交配音…");
      sync();
      const receipt = await call("submit", { ...input, expectedRevision });
      if (ticket !== epoch) return;
      pending = false;
      message("任务已接收，可以离开页面。");
      void refreshAll();
      await display(receipt);
      await history(false);
    }, "未能确认提交，请点「刷新」核对任务，不要重复提交。");
  };
  el("CancelQuote").onclick = editDraft;
  el("Voice").onchange = editDraft;
  el("Text").oninput = el("Note").oninput = el("Alpha").oninput = editDraft;
  el("Lang").onchange = () => {
    discardQuote();
    manualLanguages.set(currentEngine, el("Lang").value);
    sync();
  };
  el("Engine").onchange = () => {
    discardQuote();
    const next = model();
    if (emotionId && !next?.emotion && !confirm("新模型不支持情绪音频。暂存当前选择并切换？")) {
      el("Engine").value = currentEngine;
      return;
    }
    settings.set(currentEngine, {voice:el("Voice").value, emotionId, alpha:el("Alpha").value});
    currentEngine = next?.engine;
    const saved = settings.get(currentEngine);
    emotionId = next?.emotion && !el("Note").value.trim() ? saved?.emotionId : undefined;
    el("Alpha").value = saved?.alpha ?? "0.6";
    fillVoice(saved?.voice);
  };
  el("Add").onclick = () => { el("Importer").hidden = !el("Importer").hidden; if (!el("Importer").hidden) el("Label").focus(); };
  el("Upload").onclick = () => add("voice");
  el("Emotion").onclick = () => add("emotion");
  el("Listen").onclick = () => run(() => listen(null));
  el("Detail").onclick = () => { if (selected) applyRoute("/tasks/" + selected.taskId, true); };
  el("Help").onclick = () => {
    el("Guide").hidden = !el("Guide").hidden;
    el("Help").setAttribute("aria-expanded", String(!el("Guide").hidden));
  };
  el("Versions").querySelectorAll("button").forEach(b => {
    b.onclick = () => run(() => listen(selected, b.dataset.version));
  });
  function reload() {
    discardQuote();
    run(async () => {
      message("");
      await refreshCatalog(el("Voice").value);
      await history(true);
    }, "暂时无法读取声线或配音，请检查模型与 MCP 后刷新。");
  }
  el("Refresh").onclick = reload;
  return {
    start(trigger, open) {
      if (!(el("Text").value || el("Note").value || el("Label").value || emotionId || manualLanguages.size || settings.size)) return open()
      const dialog = trigger.ownerDocument.createElement('dialog')
      dialog.className = 'media-draft'
      dialog.setAttribute('aria-label', '创建音频')
      dialog.innerHTML = `<form method="dialog">
        <strong>创建音频</strong><button value="cancel" aria-label="关闭">×</button>
        <p>新建会替换当前草稿，已有作品会保留。</p>
        <footer><button value="new">确认新建</button><button value="resume" autofocus>继续草稿</button></footer>
      </form>`
      dialog.onclose = () => {
        dialog.remove()
        if (dialog.returnValue === 'new') {
          for (const field of ["Text", "Note", "Label"]) el(field).value = ""
          el("Alpha").value = "0.6"
          el("Engine").selectedIndex = 0
          el("Voice").selectedIndex = 0
          manualLanguages.clear()
          settings.clear()
          emotionId = undefined
          checkWriting()
        } else if (dialog.returnValue !== 'resume') return
        open()
      }
      trigger.after(dialog)
      dialog.showModal()
    },
    show() {
      if (visible) return;
      visible = true;
      reload();
    },
    hide() {
    discardQuote();
      if (!visible) return;
      epoch++;
      closeModels();
      visible = busy = false;
      clearTimeout(timer);
      stop();
    }
  };
}
