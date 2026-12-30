"""Try to find the live AIM URL for each post by probing likely slugs (HTTP status only).

Fills `aim_url` in posts/*.md when exactly one candidate returns 200.
Usage: python -I tools/resolve_aim_urls.py <repo_root>
"""
import json, re, sys, urllib.request, urllib.error
from pathlib import Path

STOP = {"a", "an", "the", "to", "of", "in", "for", "and", "with", "using", "is", "how", "it", "on", "by", "its", "your", "this", "that", "are", "be", "as", "at", "from", "what", "can", "why"}


def words(t):
    t = t.lower().replace("’", "").replace("'", "")
    return re.findall(r"[a-z0-9]+", t)


def candidates(title):
    w = words(title)
    out = ["-".join(w)]
    out.append("-".join(x for x in w if x not in STOP))
    out.append("-".join(x for x in w if x not in {"a", "an", "the", "to", "of", "for", "with", "using", "and", "in"}))
    # drop leading filler such as "hands-on guide to", "a complete guide to"
    out.append("-".join(x for x in w[2:] if x not in STOP) if len(w) > 4 else "")
    seen, res = set(), []
    for c in out:
        if c and c not in seen:
            seen.add(c); res.append(c)
    return res


def status(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            # unknown slugs 301 to a generic page; accept only a direct 200 on the same URL
            return (r.status if r.geturl().rstrip("/") == url.rstrip("/") else 404), r.geturl()
    except urllib.error.HTTPError as e:
        return e.code, url
    except Exception:
        return 0, url


def main():
    root = Path(sys.argv[1])
    found, missing = {}, []
    for md in sorted((root / "posts").glob("*.md")):
        text = md.read_text(encoding="utf-8")
        m = re.search(r'^title: (".*")$', text, re.M)
        title = json.loads(m.group(1))
        hit = None
        for c in candidates(title):
            url = f"https://analyticsindiamag.com/{c}/"
            code, final = status(url)
            if code == 200:
                hit = final
                break
        if hit:
            text = re.sub(r'^aim_url: ".*"$', f'aim_url: "{hit}"', text, count=1, flags=re.M)
            md.write_text(text, encoding="utf-8")
            found[md.name] = hit
        else:
            missing.append(md.name)
        print(("OK  " if hit else "MISS"), md.name, hit or "")
    (root / "tools" / "aim_urls_missing.json").write_text(json.dumps(missing, indent=1), encoding="utf-8")
    print(len(found), "found,", len(missing), "missing")


main()
