"""Optimizer probes on a fresh site replica.

Smoke-test one adapter action:
    python probe.py --site amtrak --module auto.x --action search --params '{"a": 1}' --path /booking --replica 9
Explore a page (no adapter): open --path, optionally run a DOM snippet (e.g. fill and submit a form), then
print the resulting page (text, forms, links):
    python probe.py --site amtrak --explore --path /booking --js "() => {...}" --replica 9
--requests appends the HTTP requests the browser sent to the site during the probe (gray-box information,
read from the site's access log: what a human sees in the browser's network panel).
"""

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Own temp directory for this probe (browser profile, downloads, Chrome temp files), removed at the end. Set before
# browser_use is imported, which creates its directories under the temp directory.
TMP = tempfile.mkdtemp(prefix="metaenv-")
os.environ["TMPDIR"] = tempfile.tempdir = TMP
import adapters  # noqa: E402
import sites  # noqa: E402
from adapters.generic import READ_PAGE_JS, js  # noqa: E402
from browser_use import Browser  # noqa: E402

FORMS_JS = r"""() => {
  const out = [];
  const field = el => {
    const f = {tag: el.tagName.toLowerCase(), type: el.type || '', name: el.name || el.id || '',
               label: ((el.labels && el.labels[0] && el.labels[0].textContent) || el.placeholder || el.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim().slice(0, 60)};
    if (el.tagName === 'SELECT') f.options = [...el.options].slice(0, 8).map(o => o.value);
    if (el.value && el.type !== 'password') f.value = String(el.value).slice(0, 40);
    return f;
  };
  document.querySelectorAll('form').forEach((fm, i) => out.push({form: i, id: fm.id || '', method: (fm.method || 'get').toUpperCase(),
      action: fm.getAttribute('action') || '(same page)',
      fields: [...fm.querySelectorAll('input, select, textarea')].filter(e => e.type !== 'hidden' || e.name).slice(0, 25).map(field)}));
  const loose = [...document.querySelectorAll('input, select, textarea')].filter(e => !e.form && e.type !== 'hidden').slice(0, 15);
  if (loose.length) out.push({form: 'none (fields outside any form)', fields: loose.map(field)});
  return JSON.stringify(out);
}"""

REQ_RE = re.compile(r'"(GET|POST|PUT|PATCH|DELETE) (\S+) HTTP/[\d.]+" (\d{3})')


def requests_since(site, replica, offset):
    log = sites.PID_DIR / f"{site}_{replica}.log"
    text = log.read_text(errors="replace")[offset:] if log.exists() else ""
    reqs = [f"{m.group(1)} {m.group(2)} -> {m.group(3)}" for m in REQ_RE.finditer(text)
            if not m.group(2).startswith(("/static/", "/favicon"))]
    return "\n".join(reqs[:40]) or "(none)"


async def run(args):
    base = sites.url(args.site, args.replica)
    browser = Browser(headless=True)
    await browser.start()
    try:
        await browser.navigate_to(base.rstrip("/") + "/" + args.path.lstrip("/"))
        await asyncio.sleep(0.5)
        if args.explore:
            out = ""
            if args.js:
                try:
                    page = await browser.get_current_page()
                    r = await asyncio.wait_for(page.evaluate(args.js), 30)
                    out += f"snippet returned: {str(r)[:500]}\n"
                except Exception as e:
                    out += f"SNIPPET EXCEPTION: {type(e).__name__}: {str(e)[:800]}\n"
                await asyncio.sleep(1.5)
            data = await js(browser, READ_PAGE_JS, args.max_chars)
            forms = await js(browser, FORMS_JS)
            return (out + f"PAGE {data['url']} — {data['title']}\n{data['text']}\n\nFORMS:\n"
                    + (json.dumps(forms, indent=0)[:3000] if forms else "(none)")
                    + f"\n\nLINKS:\n{data['links'][:2500] or '(none)'}")
        adapter = adapters.load(args.module)
        if args.action not in adapter.actions:
            return f"ERROR: unknown action {args.action}; available: {sorted(adapter.actions)}"
        try:
            res = await asyncio.wait_for(adapter.actions[args.action](browser, json.loads(args.params or "{}"),
                                                                       {"base_url": base}), 60)
        except Exception as e:
            res = f"EXCEPTION: {type(e).__name__}: {str(e)[:1500]}"
        url = await browser.get_current_page_url()
        return f"final page: {url.replace(base.rstrip('/'), '')}\nresult:\n{res}"
    finally:
        await browser.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--module")
    ap.add_argument("--action")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--path", default="/")
    ap.add_argument("--replica", type=int, required=True)
    ap.add_argument("--explore", action="store_true")
    ap.add_argument("--js", default="", help="explore: JS arrow function run in the page after it loads")
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--requests", action="store_true", help="append the HTTP requests sent during the probe")
    args = ap.parse_args()
    sites.start(args.site, args.replica)
    log = sites.PID_DIR / f"{args.site}_{args.replica}.log"
    offset = len(log.read_text(errors="replace")) if log.exists() else 0
    try:
        out = asyncio.run(run(args))[:7000]
        if args.requests:
            out += "\n\nHTTP REQUESTS SENT DURING THIS PROBE:\n" + requests_since(args.site, args.replica, offset)
        print(out)
    finally:
        sites.stop(args.site, args.replica)
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
