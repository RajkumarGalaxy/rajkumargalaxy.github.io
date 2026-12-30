"""Merge the old portfolio's blogs.html (titles, topics, AIM/Kaggle URLs) into the new site.

 * sets aim_url / category on posts/*.md by fuzzy title match
 * writes _data/kaggle_posts.json for notebooks that live on Kaggle (link-out only)
 * writes tools/old_blog_unmatched.json: old-page AIM entries with no local post
Usage: python -I tools/merge_old_blogs.py <old_blogs.html> <repo_root>
"""
import difflib, html, json, re, sys
from pathlib import Path

old, root = Path(sys.argv[1]), Path(sys.argv[2])
s = old.read_text(encoding="utf-8", errors="replace")
entries, topic = [], None
for m in re.finditer(r"<h2>(.*?)</h2>|<p><span class=\"[^\"]*\">([^<]+)</span>(.*?)<a href=\"([^\"]+)\">LINK</a>\s*</p>", s, re.S):
    if m.group(1):
        topic = re.sub(r"\s*\[\d+\]\s*$", "", html.unescape(m.group(1))).strip()
        continue
    kind = m.group(2).strip().title()
    title = re.sub(r"\s+", " ", html.unescape(re.sub(r"&#x1f517;|\U0001f517", "", m.group(3)))).strip()
    entries.append(dict(topic=topic, kind=kind, title=title, url=m.group(4)))


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


posts = {}
for md in (root / "posts").glob("*.md"):
    txt = md.read_text(encoding="utf-8")
    title = json.loads(re.search(r'^title: (".*")$', txt, re.M).group(1))
    posts[md] = (norm(title), txt)

# manual pairings the fuzzy matcher cannot see (old entry URL fragment -> post file)
FORCED = {
    "object-oriented-programming-python": "python-oops.md",
    "guide-to-ode2vae": "ode2vae-deep-generative-second-order-odes.md",
    "a-complete-learning-path-to-transformers": "comprehensive-guide-to-transformers.md",
}
kaggle, unmatched, used = [], [], set()
for e in entries:
    if "kaggle.com" in e["url"]:
        kaggle.append(e)
        continue
    best, score = None, 0
    for frag, name in FORCED.items():
        if frag in e["url"]:
            best, score = root / "posts" / name, 1.0
    for md, (nt, _) in ([] if best else posts.items()):
        if md in used:
            continue
        r = difflib.SequenceMatcher(None, nt, norm(e["title"])).ratio()
        # slug words in common with the url also count
        uw = set(norm(e["url"].rstrip("/").split("/")[-1].replace("-", " ")).split())
        tw = set(nt.split())
        r = max(r, 0.5 * r + 0.5 * len(uw & tw) / max(1, len(uw | tw)) * 1.3)
        if r > score:
            best, score = md, r
    e["score"] = round(score, 2)
    if best and score >= 0.55:
        used.add(best)
        txt = posts[best][1]
        txt = re.sub(r'^aim_url: ".*"$', f'aim_url: "{e["url"]}"', txt, count=1, flags=re.M)
        if "\ncategory:" not in txt:
            txt = txt.replace("\npublication:", f"\ncategory: {json.dumps(e['topic'])}\nkind: {json.dumps(e['kind'])}\npublication:", 1)
        best.write_text(txt, encoding="utf-8")
        e["post"] = best.name
    else:
        unmatched.append(e)

(root / "_data").mkdir(exist_ok=True)
(root / "_data" / "kaggle_posts.json").write_text(json.dumps(kaggle, indent=1, ensure_ascii=False), encoding="utf-8")
(root / "tools" / "old_blog_unmatched.json").write_text(json.dumps(unmatched, indent=1, ensure_ascii=False), encoding="utf-8")
left = [md.name for md in posts if md not in used]
print(f"old entries {len(entries)}: kaggle {len(kaggle)}, matched {len(used)}, old-only {len(unmatched)}; posts without old match: {len(left)}")
for e in unmatched: print(" old-only:", e["score"], e["title"], e["url"])
for n in left: print(" post w/o old entry:", n)
