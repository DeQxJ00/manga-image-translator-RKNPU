(() => {
  const pages = [
    ['translation', '翻译服务'],
    ['models', '模型选择与设置'],
    ['guide', '模型对比'],
    ['api', 'Suwayomi API'],
    ['jobs', '异步任务'],
  ]
  const bar = document.createElement('header')
  bar.className = 'site-header'
  bar.innerHTML = `
    <a class="brand" href="/" aria-label="RKNPU 翻译首页">
      <svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden="true">
        <rect width="32" height="32" rx="9" fill="currentColor"/>
        <path d="M8 10h16M8 16h10M8 22h6M21 21h4m-2-2v4" stroke="white" stroke-width="2.5" stroke-linecap="round"/>
      </svg>RKNPU
    </a>
    <nav aria-label="设置导航"></nav>
    <a class="home-link" href="/">返回翻译首页</a>`
  const nav = bar.querySelector('nav')
  for (const [slug, label] of pages) {
    const link = document.createElement('a')
    link.href = '/settings/' + slug
    link.textContent = label
    if (link.pathname === location.pathname) {
      link.setAttribute('aria-current', 'page')
      document.title = label + ' · RKNPU'
    }
    nav.append(link)
  }
  document.currentScript.replaceWith(bar)
})()
