"""Internet: open sites in the browser and answer questions from a web search.

Search, in order: the Brave Search API if BRAVE_API_KEY is set (reliable, ~1000 free queries a
month); otherwise the `ddgs` metasearch package (no key, scrapes Bing/Yandex/..., works most of the
time); then the Wikipedia API as a last resort. The text of the top pages is
handed to the LLM in a second round that has no tools, so a web page cannot make Jarvis act.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
import urllib.parse
import urllib.request
import webbrowser

log = logging.getLogger(__name__)

# Spoken site names -> addresses. Anything else: a domain as said, or the first search result.
SITES = {
    "ютуб": "https://www.youtube.com", "youtube": "https://www.youtube.com",
    "гугл": "https://www.google.com", "google": "https://www.google.com",
    "википедия": "https://ru.wikipedia.org", "википедию": "https://ru.wikipedia.org",
    "почта": "https://mail.google.com", "почту": "https://mail.google.com", "gmail": "https://mail.google.com",
    "яндекс": "https://ya.ru", "карты": "https://www.google.com/maps", "гугл карты": "https://www.google.com/maps",
    "переводчик": "https://translate.google.com", "гитхаб": "https://github.com", "github": "https://github.com",
    "чат gpt": "https://chatgpt.com", "клод": "https://claude.ai", "claude": "https://claude.ai",
    "новости": "https://news.google.com", "фейсбук": "https://www.facebook.com", "инстаграм": "https://www.instagram.com",
    "вотсап": "https://web.whatsapp.com", "ватсап": "https://web.whatsapp.com", "телеграм": "https://web.telegram.org",
}
DOMAIN = re.compile(r"^[\w.-]+\.[a-zа-я]{2,}(/\S*)?$", re.IGNORECASE)
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"
PAGE_CHARS = 1500  # page text per result given to the LLM (its context is 4096 tokens)


def _open(url: str) -> None:
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"not a web address: {url}")
    log.info("Opening %s", url)
    webbrowser.open(url)


def _get_json(url: str, headers: dict | None = None, timeout: float = 5.0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})  # headers may override
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _brave(query: str, max_results: int) -> list[dict]:
    key = os.environ.get("BRAVE_API_KEY", "")
    if not key:
        return []
    data = _get_json("https://api.search.brave.com/res/v1/web/search?count=%d&search_lang=ru&q=%s"
                     % (max_results, urllib.parse.quote(query)),
                     {"Accept": "application/json", "X-Subscription-Token": key})
    return [{"title": r.get("title", ""), "href": r.get("url", ""), "body": re.sub(r"<[^>]+>", "", r.get("description", ""))}
            for r in data.get("web", {}).get("results", [])[:max_results]]


def _ddgs(query: str, max_results: int) -> list[dict]:
    from ddgs import DDGS

    # "auto" picks engines itself; Bing and Yandex alone were the most reliable from Israel in a test.
    for backend in ("auto", "bing", "yandex"):
        try:
            results = DDGS().text(query, region="ru-ru", max_results=max_results, backend=backend)
            if results:
                return results
        except Exception as exc:  # noqa: BLE001 - ddgs raises on "no results" and on blocked engines
            log.info("ddgs %s failed for %r: %s", backend, query, exc)
    return []


def _wikipedia(query: str, max_results: int) -> list[dict]:
    # Wikimedia blocks browser-like agents from scripts; it asks for an honest one.
    data = _get_json("https://ru.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=%d&srsearch=%s"
                     % (max_results, urllib.parse.quote(query)),
                     {"User-Agent": "JarvisVoiceAssistant/0.1 (personal desktop assistant; python-urllib)"})
    return [{"title": r["title"],
             "href": "https://ru.wikipedia.org/wiki/" + urllib.parse.quote(r["title"].replace(" ", "_")),
             "body": re.sub(r"<[^>]+>", "", r.get("snippet", ""))}
            for r in data.get("query", {}).get("search", [])]


def _search(query: str, max_results: int = 4) -> list[dict]:
    for engine in (_brave, _ddgs, _wikipedia):
        try:
            results = engine(query, max_results)
        except Exception as exc:  # noqa: BLE001 - try the next engine
            log.warning("Search %s failed for %r: %s", engine.__name__, query, exc)
            continue
        if results:
            log.info("Search %r: %d result(s) from %s", query, len(results), engine.__name__.strip("_"))
            return results
    log.warning("Web search %r found nothing", query)
    return []


def open_website(site: str) -> str:
    name = site.strip().lower().removeprefix("сайт ").strip(" .")
    url = SITES.get(name)
    if url is None and DOMAIN.match(name.replace(" ", "")):
        url = "https://" + name.replace(" ", "")
    if url is None:
        results = _search(site, max_results=1)
        if not results:
            return "Не нашёл такой сайт."
        url = results[0]["href"]
    _open(url)
    return "Открываю."


def search_in_browser(query: str) -> str:
    _open("https://www.google.com/search?q=" + urllib.parse.quote_plus(query))
    return "Открываю поиск."


def page_text(url: str, limit: int = PAGE_CHARS, timeout: float = 4.0) -> str:
    """The readable paragraphs of a page, shortened."""
    from lxml import html

    url = urllib.parse.quote(url, safe=":/?&=%#+,;@~!$'()*[]")  # Cyrillic paths (Wikipedia)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "ru,en;q=0.8"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if "html" not in resp.headers.get("Content-Type", ""):
            return ""
        raw = resp.read(1_500_000)
    tree = html.fromstring(raw)
    for bad in tree.xpath("//script|//style|//nav|//header|//footer|//aside|//form|//noscript"):
        bad.drop_tree()
    parts = []
    for el in tree.xpath("//h1|//h2|//h3|//p|//li|//td"):
        text = " ".join(el.text_content().split())
        if len(text) >= 40 or (el.tag in ("td",) and re.search(r"\d", text)):
            parts.append(text)
    text = " ".join(dict.fromkeys(parts))
    return text[:limit]


def web_search(query: str) -> str:
    """Search results with page text, as data for the LLM to answer from."""
    results = _search(query)
    if not results:
        return "Поиск ничего не нашёл (или интернет недоступен)."
    top = results[:2]
    with concurrent.futures.ThreadPoolExecutor(len(top)) as pool:
        futures = {pool.submit(page_text, r["href"]): r for r in top}
        texts = {}
        try:
            for fut in concurrent.futures.as_completed(futures, timeout=8):
                try:
                    texts[futures[fut]["href"]] = fut.result()
                except Exception as exc:  # noqa: BLE001 - a slow or blocked site is skipped
                    log.info("Could not read %s: %s", futures[fut]["href"], exc)
        except concurrent.futures.TimeoutError:
            log.info("Pages were too slow, answering from snippets")
    lines = []
    for r in results:
        lines.append(f"{r['title']} ({urllib.parse.urlparse(r['href']).netloc}): {r['body']}")
        if texts.get(r["href"]):
            lines.append("Текст страницы: " + texts[r["href"]])
    log.info("Web search %r: %d result(s), %d page(s) read", query, len(results), sum(1 for t in texts.values() if t))
    return "Результаты поиска в интернете:\n" + "\n".join(lines)
