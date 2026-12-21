"""Site-agnostic adapter shell: full-page reading and a site map.

  * `read_page` returns the main content of the current page as text, including
    content below the fold, plus in-content links. It replaces repeated scrolling.
    Header, footer, and navigation are dropped; they are summarized once in the
    site map instead.
  * The site map lists header/footer/nav links of the start page. Every listed
    page is one a human reaches from that page; navigating to it by URL is
    equivalent to clicking the link.
"""

import json
import os
from pathlib import Path
from urllib.parse import urlparse

READ_PAGE_JS = r"""(maxChars) => {
  const root = (document.querySelector('main') || document.body).cloneNode(true);
  root.querySelectorAll('header, footer, nav, script, style, noscript, svg, [hidden], [aria-hidden="true"]')
      .forEach(e => e.remove());
  // keep the content of collapsed <details> readable
  const links = [];
  root.querySelectorAll('a[href]').forEach(a => {
    const t = (a.textContent || '').replace(/\s+/g, ' ').trim();
    const h = a.getAttribute('href');
    if (t && h && !h.startsWith('#') && !h.startsWith('javascript')) links.push(t + ' -> ' + h);
  });
  let text = (root.textContent || '').replace(/[ \t]+/g, ' ').replace(/\n\s*\n+/g, '\n').trim();
  const uniq = [...new Set(links)];
  let out = text;
  if (out.length > maxChars) out = out.slice(0, maxChars) + '\n... (page text truncated)';
  let linkBlock = uniq.slice(0, 120).join('\n');
  return JSON.stringify({title: document.title, url: location.pathname + location.search, text: out, links: linkBlock});
}"""

SITE_MAP_JS = r"""() => {
  const seen = new Set(); const out = [];
  document.querySelectorAll('header a[href], footer a[href], nav a[href]').forEach(a => {
    const t = (a.textContent || '').replace(/\s+/g, ' ').trim();
    const h = a.getAttribute('href');
    if (!t || !h || h.startsWith('#') || h.startsWith('javascript') || h.startsWith('http')) return;
    const k = t + h; if (seen.has(k)) return; seen.add(k); out.push(t + ' -> ' + h);
  });
  return JSON.stringify(out);
}"""


async def js(browser, code, *args):
    page = await browser.get_current_page()
    raw = await page.evaluate(code, *args)
    return json.loads(raw) if raw else None


async def read_page(browser, params, ctx):
    data = await js(browser, READ_PAGE_JS, int(params.get("max_chars", 9000)))
    return (f"PAGE {data['url']} — {data['title']}\n{data['text']}\n\nLINKS ON THIS PAGE (text -> path; use navigate with "
            f"START URL host + path):\n{data['links'] or '(none)'}")


def learned_guidance():
    """Agent-level guidance learned on the source-fold sites (guidance.py), when METAENV_GUIDE_FILE names a file.

    It is part of the shell, so it also reaches every adapter that extends this one. Unset: no change.
    """
    f = os.environ.get("METAENV_GUIDE_FILE")
    if not f:
        return ""
    return "GUIDANCE (learned from this agent's results on other websites):\n" + Path(f).read_text().strip() + "\n"


class Adapter:
    name = "generic"
    persist_results = True  # executor keeps earlier adapter results visible (see runner.build_messages)

    def __init__(self):
        self.actions = {"read_page": read_page}

    def prompt(self):
        return (
            "Additional actions (from the agent adapter):\n"
            '  read_page   {}   -> returns the full text of the current page (including parts not in the DOM view\n'
            '                     below, which only covers the visible viewport) and its links. Prefer this over\n'
            '                     repeated scrolling when you need to read or compare information on a page.\n'
            "The result of an adapter action is shown to you as LAST ACTION RESULT in the next turn, and stays\n"
            "available afterwards under INFORMATION COLLECTED BY EARLIER ADAPTER ACTIONS: do not repeat an action\n"
            "just to see its result again.\n"
            "Answer only with information you read on this site during this session. When the task asks you to check,\n"
            "compare, or look something up on particular pages, open those pages rather than inferring the answer.\n"
            "You may navigate directly to any path listed in the SITE MAP or in read_page links by joining it with the "
            "START URL host.\n" + learned_guidance())

    async def discover(self, browser, start_url):
        links = await js(browser, SITE_MAP_JS) or []
        host = urlparse(start_url)
        base = f"{host.scheme}://{host.netloc}"
        return "SITE MAP (links in the site header/footer; base " + base + "):\n" + "\n".join(f"  {l}" for l in links[:80])


ADAPTER = Adapter()
