"""Turn one Wikipedia article (plus a few pages it links to) into a small BM25 index for the web demo."""

import hashlib
import json
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import Request, urlopen

from .data import build_index

USER_AGENT = "TrustRAG-demo/0.1 (research demo; https://www.mediawiki.org/wiki/API:Etiquette)"
SKIP_SECTIONS = frozenset(s.casefold() for s in (
    "See also", "References", "Notes", "External links", "Further reading", "Bibliography",
    "Sources", "Citations", "Footnotes", "Works cited", "Notes and references",
))
HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


class WikiError(RuntimeError):
    """A Wikipedia page could not be fetched or contained no usable text."""


def parse_page(page):
    """Accept a title or an https://<lang>.wikipedia.org/wiki/<Title> URL; return (lang, title)."""
    page = page.strip()
    if not page:
        raise WikiError("Enter a Wikipedia page title or URL.")
    if page.startswith(("http://", "https://")):
        parts = urlsplit(page)
        host = parts.hostname or ""
        if not host.endswith(".wikipedia.org") or not parts.path.startswith("/wiki/"):
            raise WikiError("Use a https://<lang>.wikipedia.org/wiki/<Title> link.")
        lang = host.split(".")[0]
        if lang in ("www", "m"):
            lang = "en"
        return lang, unquote(parts.path[len("/wiki/"):]).replace("_", " ")
    return "en", page.replace("_", " ")


def api(lang, params, timeout=20):
    if not re.fullmatch(r"[a-z][a-z-]{1,15}", lang):
        raise WikiError(f"Unsupported Wikipedia language code {lang!r}.")
    query = urlencode({"format": "json", "formatversion": 2, "redirects": 1, **params})
    request = Request(f"https://{lang}.wikipedia.org/w/api.php?{query}", headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except HTTPError as error:
        raise WikiError(f"Wikipedia returned HTTP {error.code}.") from error
    except (URLError, OSError, ValueError) as error:
        raise WikiError(f"Could not reach Wikipedia ({type(error).__name__}).") from error
    if "error" in data:
        raise WikiError(f"Wikipedia API error: {data['error'].get('info', data['error'])}")
    return data


def fetch_article(lang, title):
    """Return the plain-text article, its canonical title, URL and revision."""
    data = api(lang, {"action": "query", "prop": "extracts|info", "explaintext": 1,
                      "exsectionformat": "wiki", "inprop": "url", "titles": title})
    pages = data.get("query", {}).get("pages") or []
    if not pages or pages[0].get("missing") or pages[0].get("invalid"):
        raise WikiError(f"Wikipedia has no page titled {title!r}.")
    page = pages[0]
    text = page.get("extract") or ""
    if not text.strip():
        raise WikiError(f"The page {page['title']!r} has no article text.")
    return {"title": page["title"], "url": page.get("fullurl"), "revid": page.get("lastrevid"), "text": text}


def fetch_links(lang, title):
    """Article links in the order they first appear in the rendered page (lead and infobox first)."""
    data = api(lang, {"action": "parse", "page": title, "prop": "text", "disablelimitreport": 1,
                      "disableeditsection": 1, "disabletoc": 1})
    html = data.get("parse", {}).get("text") or ""
    # Drop the reference list and navigation boxes, which link to many unrelated pages.
    html = re.split(r'<h2 id="(?:References|Notes|See_also|External_links|Further_reading)"', html)[0]
    links = []
    for target in re.findall(r'href="/wiki/([^"#?]+)', html):
        name = unquote(target).replace("_", " ")
        if ":" not in name:
            links.append(name)
    return list(dict.fromkeys(links))


def rank_links(text, links, limit, own_title=""):
    """Keep linked pages the article text actually mentions, in order of first appearance."""
    folded = text.casefold()
    own = own_title.casefold()
    kept = []
    for title in dict.fromkeys(links):
        if title.startswith(("List of", "Lists of")) or title.endswith(("(disambiguation)", "(identifier)"))                 or re.fullmatch(r"[\d\s–-]+", title):
            continue
        name = re.sub(r"\s*\(.*\)$", "", title).casefold()
        # Variants of the article itself (films, units, charities named after it) mostly add noise.
        if len(name) < 3 or (own and (own in name or name in own)):
            continue
        if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", folded):
            kept.append(title)
        if len(kept) == limit:
            break
    return kept


def split_passages(title, text, max_words=100):
    """Split an explaintext extract into ~100-word passages, like the DPR Wikipedia corpus.

    Paragraphs are packed together within a section; long paragraphs are split at sentence
    boundaries. Reference-style sections are dropped.
    """
    passages, section, skip = [], "", False
    chunk, chunk_section = [], ""

    def flush():
        if chunk:
            passages.append({"title": title, "section": chunk_section, "text": " ".join(chunk)})
            chunk.clear()

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        heading = HEADING.match(line)
        if heading:
            flush()
            level, name = len(heading.group(1)), heading.group(2)
            if level == 2:
                skip = name.casefold() in SKIP_SECTIONS
            section = name
            continue
        if skip:
            continue
        for sentence in SENTENCE_END.split(line):
            words = sentence.split()
            while words:
                if chunk and (len(" ".join(chunk).split()) + len(words) > max_words or chunk_section != section):
                    flush()
                if not chunk:
                    chunk_section = section
                piece, words = words[:max_words], words[max_words:]
                chunk.append(" ".join(piece))
        # A paragraph boundary is a good place to cut once the chunk is reasonably full.
        if chunk and len(" ".join(chunk).split()) >= max_words * 0.6:
            flush()
    flush()
    for number, passage in enumerate(passages):
        passage["id"] = f"{title}#{number}"
    return passages


def build_corpus(page, linked_pages=5, max_words=100):
    """Fetch an article and up to `linked_pages` linked articles; return page metadata and passages."""
    lang, requested = parse_page(page)
    article = fetch_article(lang, requested)
    passages = split_passages(article["title"], article["text"], max_words)
    linked = []
    if linked_pages > 0:
        for title in rank_links(article["text"], fetch_links(lang, article["title"]), linked_pages, article["title"]):
            try:
                other = fetch_article(lang, title)
            except WikiError:
                continue
            if other["title"] == article["title"] or other["title"] in {item["title"] for item in linked}:
                continue
            linked.append({key: other[key] for key in ("title", "url", "revid")})
            passages += split_passages(other["title"], other["text"], max_words)
    if not passages:
        raise WikiError(f"No usable passages on {article['title']!r}.")
    return {"lang": lang, "title": article["title"], "url": article["url"], "revid": article["revid"],
            "linked_pages": linked, "passages": passages}


def corpus_key(lang, title, linked_pages, max_words=100):
    raw = json.dumps([lang, title.casefold(), linked_pages, max_words])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def load_corpus(page, cache_dir, linked_pages=5, max_words=100):
    """Return (corpus, index_path), reusing an earlier download of the same page and settings."""
    lang, title = parse_page(page)
    directory = Path(cache_dir) / corpus_key(lang, title, linked_pages, max_words)
    corpus_file, index_file = directory / "corpus.json", directory / "index.db"
    if corpus_file.is_file() and index_file.is_file():
        return json.loads(corpus_file.read_text(encoding="utf-8")), index_file
    corpus = build_corpus(page, linked_pages, max_words)
    return corpus, write_index(corpus, directory)


def write_index(corpus, directory):
    """Write corpus.json plus an index.db built with the same BM25 code as the experiments."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = directory / "passages.jsonl"
    with rows.open("w", encoding="utf-8", newline="\n") as stream:
        for passage in corpus["passages"]:
            stream.write(json.dumps({key: passage[key] for key in ("id", "title", "text")}, ensure_ascii=False) + "\n")
    index_file = directory / "index.db"
    if index_file.exists():
        index_file.unlink()
    build_index([rows], index_file)
    (directory / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    return index_file
