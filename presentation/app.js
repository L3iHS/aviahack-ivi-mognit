(() => {
  const slides = window.SLIDES
  const isPresenter = new URLSearchParams(location.search).has('presenter')
  const channel = 'BroadcastChannel' in window ? new BroadcastChannel('seans-deck') : null
  const $ = (s) => document.querySelector(s)

  const toSec = (t) => {
    if (!t) return 0
    const [m, s] = t.split(':').map(Number)
    return m * 60 + s
  }
  const fmt = (sec) => {
    const s = Math.max(0, Math.round(Math.abs(sec)))
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
  }

  const mainSlides = slides.filter((s) => s.main)
  const planTotal = mainSlides.reduce((a, s) => a + toSec(s.time), 0)

  const deck = $('#deck')
  deck.innerHTML = slides
    .map((s, i) => {
      const label = s.main ? `${i + 1} / ${mainSlides.length}` : 'Приложение'
      return `<section class="slide ${s.id === 'title' ? 'is-title' : ''}" data-i="${i}" id="s-${s.id}" aria-label="Слайд ${i + 1}">
        <div class="slide-inner">${s.html}</div>
        ${s.id === 'title' ? '' : `<footer class="slide-foot"><span class="mark" aria-hidden="true"></span><span>Сеанс · Кейс Иви</span><span class="pg">${label}</span></footer>`}
      </section>`
    })
    .join('')
  const nodes = [...deck.querySelectorAll('.slide')]

  let index = 0
  const clamp = (n) => Math.min(slides.length - 1, Math.max(0, n))

  function show(n, { broadcast = true } = {}) {
    index = clamp(n)
    nodes.forEach((el, i) => {
      el.classList.toggle('active', i === index)
      el.setAttribute('aria-hidden', i === index ? 'false' : 'true')
    })
    $('#counter').textContent = `${index + 1} / ${slides.length}`
    history.replaceState(null, '', `${location.search}#${index + 1}`)
    document.title = `${slides[index].nav} — Сеанс`
    document.querySelectorAll('#jump-list button').forEach((b, i) => b.classList.toggle('cur', i === index))
    if (isPresenter) renderPresenter()
    if (broadcast && channel) channel.postMessage({ i: index })
  }
  const next = () => show(index + 1)
  const prev = () => show(index - 1)

  if (channel) channel.onmessage = (e) => typeof e.data?.i === 'number' && show(e.data.i, { broadcast: false })

  /* ── список слайдов ── */
  const jump = $('#jump')
  $('#jump-list').innerHTML = slides
    .map((s, i) => `<li><button type="button" data-i="${i}"><span class="n">${i + 1}</span><span>${s.nav}</span><span class="t">${s.main ? s.time : 'прил.'}</span></button></li>`)
    .join('')
  $('#jump-list').addEventListener('click', (e) => {
    const b = e.target.closest('button')
    if (!b) return
    show(Number(b.dataset.i))
    jump.close()
  })
  const toggleJump = () => (jump.open ? jump.close() : jump.showModal())
  jump.addEventListener('click', (e) => e.target === jump && jump.close())

  /* ── полный экран ── */
  const toggleFs = () => {
    if (document.fullscreenElement) document.exitFullscreen()
    else document.documentElement.requestFullscreen?.()
  }

  /* ── режим докладчика ── */
  let timer = { running: false, elapsed: 0, last: 0 }
  let tick = null

  function openPresenter() {
    if (isPresenter) return
    const w = window.open(`${location.pathname}?presenter#${index + 1}`, 'seans-presenter', 'width=1280,height=800')
    if (!w) location.search = '?presenter'
  }

  function renderPresenter() {
    const s = slides[index]
    const nxt = slides[index + 1]
    $('#p-title').textContent = `${index + 1}. ${s.nav}`
    $('#p-notes').textContent = s.notes
    $('#p-next').textContent = nxt ? `Далее: ${nxt.nav}` : 'Конец'
    $('#p-slide-time').textContent = s.main ? `на слайд ${s.time}` : 'приложение'
    let acc = 0
    const planEnd = mainSlides.slice(0, mainSlides.indexOf(s) + 1).reduce((a, x) => a + toSec(x.time), 0)
    $('#p-plan').textContent = s.main ? `к концу слайда по плану ${fmt(planEnd)}` : ''
    $('#p-line').innerHTML = slides
      .map((x, i) => {
        if (x.main) acc += toSec(x.time)
        return `<li class="${i === index ? 'cur' : ''}${i < index ? ' done' : ''}"><button type="button" data-i="${i}"><b>${i + 1}</b> ${x.nav}<small>${x.main ? fmt(acc) : ''}</small></button></li>`
      })
      .join('')
    updateTimer()
  }

  function updateTimer() {
    if (!isPresenter) return
    const now = timer.running ? timer.elapsed + (Date.now() - timer.last) / 1000 : timer.elapsed
    const el = $('#p-clock')
    el.textContent = fmt(now)
    el.classList.toggle('over', now > planTotal)
    $('#p-total').textContent = `из ${fmt(planTotal)}`
  }

  function setupPresenter() {
    document.body.classList.add('presenter')
    const p = $('#presenter')
    p.hidden = false
    p.innerHTML = `
      <header class="p-top">
        <div class="p-clockbox"><span id="p-clock" class="p-clock">0:00</span><span id="p-total"></span></div>
        <div class="p-btns">
          <button type="button" id="p-start">Старт</button>
          <button type="button" id="p-reset">Сброс</button>
        </div>
        <p id="p-plan"></p>
      </header>
      <div class="p-main">
        <div class="p-stage" id="p-stage"></div>
        <div class="p-side">
          <h2 id="p-title"></h2>
          <p class="p-meta"><span id="p-slide-time"></span> · <span id="p-next"></span></p>
          <p id="p-notes" class="p-notes"></p>
          <p class="p-live">Живой показ: <a href="${window.DECK_META.liveUrl}" target="_blank" rel="noreferrer">${window.DECK_META.liveUrl}</a><br /><small>${window.DECK_META.build}</small></p>
        </div>
      </div>
      <ol id="p-line" class="p-line"></ol>`
    $('#p-stage').appendChild(deck)
    $('#p-line').addEventListener('click', (e) => {
      const b = e.target.closest('button')
      if (b) show(Number(b.dataset.i))
    })
    $('#p-start').addEventListener('click', () => {
      if (timer.running) {
        timer.elapsed += (Date.now() - timer.last) / 1000
        timer.running = false
      } else {
        timer.last = Date.now()
        timer.running = true
      }
      $('#p-start').textContent = timer.running ? 'Пауза' : 'Старт'
      updateTimer()
    })
    $('#p-reset').addEventListener('click', () => {
      timer = { running: false, elapsed: 0, last: 0 }
      $('#p-start').textContent = 'Старт'
      updateTimer()
    })
    tick = setInterval(updateTimer, 500)
    $('#notes-btn').hidden = true
  }

  /* ── управление ── */
  $('#next').addEventListener('click', next)
  $('#prev').addEventListener('click', prev)
  $('#goto').addEventListener('click', toggleJump)
  $('#fs').addEventListener('click', toggleFs)
  $('#notes-btn').addEventListener('click', openPresenter)

  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return
    if (jump.open && e.key !== 'Escape' && e.key.toLowerCase() !== 'g') return
    const k = e.key
    if (k === 'ArrowRight' || k === 'ArrowDown' || k === 'PageDown' || k === ' ' || k === 'Enter') {
      e.preventDefault()
      if (e.target.closest?.('button') && (k === ' ' || k === 'Enter')) e.target.blur()
      next()
    } else if (k === 'ArrowLeft' || k === 'ArrowUp' || k === 'PageUp' || k === 'Backspace') {
      e.preventDefault()
      prev()
    } else if (k === 'Home') show(0)
    else if (k === 'End') show(slides.length - 1)
    else if (/^[1-9]$/.test(k)) show(Number(k) - 1)
    else if (k.toLowerCase() === 'g') toggleJump()
    else if (k.toLowerCase() === 'f') toggleFs()
    else if (k.toLowerCase() === 'p') openPresenter()
  })

  /* касание: свайп */
  let x0 = null
  deck.addEventListener('touchstart', (e) => (x0 = e.touches[0].clientX), { passive: true })
  deck.addEventListener('touchend', (e) => {
    if (x0 === null) return
    const dx = e.changedTouches[0].clientX - x0
    if (Math.abs(dx) > 50) (dx < 0 ? next : prev)()
    x0 = null
  })

  /* скрытие кнопок на проекторе */
  let hideTimer
  const wake = () => {
    document.body.classList.remove('idle')
    clearTimeout(hideTimer)
    hideTimer = setTimeout(() => !jump.open && document.body.classList.add('idle'), 2500)
  }
  ;['mousemove', 'touchstart', 'keydown'].forEach((ev) => document.addEventListener(ev, wake, { passive: true }))
  wake()

  if (isPresenter) setupPresenter()
  const start = parseInt(location.hash.slice(1), 10)
  show(Number.isFinite(start) ? start - 1 : 0, { broadcast: false })
})()
