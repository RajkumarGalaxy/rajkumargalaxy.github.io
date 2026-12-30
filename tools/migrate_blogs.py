"""Convert the AIM .docx articles into Eleventy Markdown posts.

Usage (run with an isolated interpreter):
    python -I tools/migrate_blogs.py <docx_dir> <aim_folders_dir> <repo_root>

Writes:
    posts/<slug>.md                  Markdown + front matter
    assets/blog/<slug>/*.webp|gif    optimised images
    tools/migration_report.json      per-post notes (missing url, no folder match, ...)

Docx conventions detected (from the AIM source files):
    * Title style           -> post title
    * Heading1..4           -> ## / ### / #### (relative to the levels used)
    * Courier New/Consolas  -> code (whole paragraph = fenced block, run = inline code)
    * w:hyperlink           -> Markdown link
    * w:drawing / v:imagedata -> image
"""
import difflib
import io
import json
import re
import sys
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
V = "urn:schemas-microsoft-com:vml"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"


def q(ns, tag):
    return f"{{{ns}}}{tag}"


CODE_FONTS = ("courier", "consolas", "menlo", "monaco", "source code")
MAX_W = 1200


def slugify(s):
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    if len(s) > 80:
        s = s[:80].rsplit("-", 1)[0]
    return s.strip("-")


class Doc:
    def __init__(self, path):
        self.z = zipfile.ZipFile(path)
        self.root = ET.fromstring(self.z.read("word/document.xml"))
        self.rels = {}
        rel_xml = ET.fromstring(self.z.read("word/_rels/document.xml.rels"))
        for r in rel_xml:
            self.rels[r.get("Id")] = (r.get("Target"), r.get("TargetMode"))
        self.numfmt = {}
        if "word/numbering.xml" in self.z.namelist():
            self._load_numbering()
        self.images = []  # (filename_in_zip)

    def _load_numbering(self):
        n = ET.fromstring(self.z.read("word/numbering.xml"))
        abstract = {}
        for a in n.findall(q(W, "abstractNum")):
            lv = {}
            for l in a.findall(q(W, "lvl")):
                f = l.find(q(W, "numFmt"))
                lv[l.get(q(W, "ilvl"))] = f.get(q(W, "val")) if f is not None else "bullet"
            abstract[a.get(q(W, "abstractNumId"))] = lv
        for nn in n.findall(q(W, "num")):
            aid = nn.find(q(W, "abstractNumId")).get(q(W, "val"))
            self.numfmt[nn.get(q(W, "numId"))] = abstract.get(aid, {})


def is_code_font(rpr):
    if rpr is None:
        return False
    f = rpr.find(q(W, "rFonts"))
    if f is None:
        return False
    name = (f.get(q(W, "ascii")) or f.get(q(W, "hAnsi")) or "").lower()
    return any(c in name for c in CODE_FONTS)


def run_text(run):
    out = []
    for ch in run:
        if ch.tag == q(W, "t"):
            out.append(ch.text or "")
        elif ch.tag == q(W, "tab"):
            out.append("    ")
        elif ch.tag in (q(W, "br"), q(W, "cr")):
            out.append("\n")
    return "".join(out)


def run_images(doc, run):
    ids = []
    for bl in run.iter(q(A, "blip")):
        rid = bl.get(q(R, "embed"))
        if rid:
            ids.append(rid)
    for im in run.iter(q(V, "imagedata")):
        rid = im.get(q(R, "id"))
        if rid:
            ids.append(rid)
    return ids


def para_style(p):
    ppr = p.find(q(W, "pPr"))
    if ppr is None:
        return ""
    s = ppr.find(q(W, "pStyle"))
    return s.get(q(W, "val")) if s is not None else ""


def para_mark_code(p):
    ppr = p.find(q(W, "pPr"))
    if ppr is None:
        return False
    return is_code_font(ppr.find(q(W, "rPr")))


def para_num(doc, p):
    ppr = p.find(q(W, "pPr"))
    if ppr is None:
        return None
    npr = ppr.find(q(W, "numPr"))
    if npr is None:
        return None
    nid = npr.find(q(W, "numId"))
    il = npr.find(q(W, "ilvl"))
    nid = nid.get(q(W, "val")) if nid is not None else None
    il = il.get(q(W, "val")) if il is not None else "0"
    if nid in (None, "0"):
        return None
    fmt = doc.numfmt.get(nid, {}).get(il, "bullet")
    return (int(il), fmt not in ("bullet", "none"))


def collect_segments(doc, p):
    """Return list of segments: dict(text, b, i, code, link) and image rids."""
    segs, imgs = [], []

    def handle_run(run, link):
        rpr = run.find(q(W, "rPr"))
        for rid in run_images(doc, run):
            imgs.append(rid)
        t = run_text(run)
        if not t:
            return
        b = rpr is not None and rpr.find(q(W, "b")) is not None and rpr.find(q(W, "b")).get(q(W, "val")) not in ("0", "false")
        i = rpr is not None and rpr.find(q(W, "i")) is not None and rpr.find(q(W, "i")).get(q(W, "val")) not in ("0", "false")
        segs.append(dict(text=t, b=b, i=i, code=is_code_font(rpr), link=link))

    for ch in p:
        if ch.tag == q(W, "r"):
            handle_run(ch, None)
        elif ch.tag == q(W, "hyperlink"):
            rid = ch.get(q(R, "id"))
            link = None
            if rid and rid in doc.rels:
                link = doc.rels[rid][0]
            elif ch.get(q(W, "anchor")):
                link = None
            for r in ch.findall(q(W, "r")):
                handle_run(r, link)
        elif ch.tag in (q(W, "ins"), q(W, "smartTag")):
            for r in ch.findall(q(W, "r")):
                handle_run(r, None)
    return segs, imgs


def esc(t):
    t = t.replace("\\", "\\\\")
    t = re.sub(r"([*_`\[\]])", r"\\\1", t)
    t = t.replace("<", "&lt;").replace(">", "&gt;")
    return t


def segs_to_md(segs):
    # merge neighbours with identical formatting
    merged = []
    for s in segs:
        if merged and all(merged[-1][k] == s[k] for k in ("b", "i", "code", "link")):
            merged[-1]["text"] += s["text"]
        else:
            merged.append(dict(s))
    out = []
    for s in merged:
        t = s["text"].replace("\n", " ")
        if not t.strip():
            out.append(t)
            continue
        lead = t[: len(t) - len(t.lstrip())]
        trail = t[len(t.rstrip()):]
        core = t.strip()
        if s["code"]:
            core = "`" + core.replace("`", "'") + "`"
        else:
            core = esc(core)
            if s["b"] and s["i"]:
                core = f"***{core}***"
            elif s["b"]:
                core = f"**{core}**"
            elif s["i"]:
                core = f"*{core}*"
        if s["link"]:
            core = f"[{core}]({s['link']})"
        out.append(lead + core + trail)
    text = "".join(out)
    return re.sub(r"[ \t]+", " ", text).strip()


BASH_START = re.compile(r"^(pip3?|conda|git|cd|ls|mkdir|sudo|apt(-get)?|npm|wget|curl|python3? -m|export|source|\$|docker|bash|sh|cmake|make|unzip|tar|chmod)\b")


def guess_lang(code):
    lines = [l for l in code.splitlines() if l.strip()]
    if not lines:
        return ""
    if all(BASH_START.match(l.strip()) or l.strip().startswith("#") for l in lines) and any(BASH_START.match(l.strip()) for l in lines):
        return "bash"
    if lines[0].lstrip().startswith(("{", "[")) and lines[-1].rstrip().endswith(("}", "]")) and '":' in code:
        return "json"
    return "python"


CODE_START = re.compile(
    r"^\s*(import \S+|from \S+ import |def \w+\(|class \w+|for .+ in .+:|while .+:|if .+:|elif .+:|else:|try:|except\b.*:|finally:|"
    r"with .+:|return\b|print\(|@\w+|%\w+|!\w+|pip3? install|plt\.|np\.|pd\.|tf\.|keras\.|model\.|sns\.|cv2\.|torch\.|nn\.|os\.|sys\.|"
    r"yield\b|lambda\b|assert\b|raise\b|del\b|global\b)")
ASSIGN = re.compile(r"^\s*[A-Za-z_][\w\.\[\]'\",\s\*]*\s*(=|\+=|-=|\*=)\s*\S")
CALL = re.compile(r"^\s*[A-Za-z_][\w\.]*\(.*\)?\s*[,\)]*$")


def looks_like_code(line, prev_code):
    t = line.rstrip()
    st = t.strip()
    if not st:
        return False
    words = st.split()
    prose = (st[-1:] in ".?!:" and len(words) > 8 and " = " not in st and "(" not in st) or (
        len(words) > 14 and "(" not in st and "=" not in st
    )
    if prose:
        return False
    if CODE_START.match(t):
        return True
    if st.startswith("#") and (prev_code or len(words) <= 12):
        return True
    if prev_code and (t.startswith(("  ", "\t")) or st[0] in ")]}'\"" or st.endswith((",", "(", "[", "{", "\\"))):
        return True
    if ASSIGN.match(t) and not re.match(r"^[A-Z][a-z]+ [a-z]+ [a-z]+", st):
        return True
    if CALL.match(t) and len(words) <= 6:
        return True
    return False


def para_plain(p):
    return "".join(run_text(r) for r in p.iter(q(W, "r")))


def table_md(doc, tbl):
    rows = []
    for tr in tbl.findall(q(W, "tr")):
        cells = []
        for tc in tr.findall(q(W, "tc")):
            parts = []
            for p in tc.findall(q(W, "p")):
                segs, _ = collect_segments(doc, p)
                parts.append(segs_to_md(segs))
            cells.append(" ".join(x for x in parts if x).replace("|", "\\|"))
        rows.append(cells)
    if not rows:
        return ""
    n = max(len(r) for r in rows)
    rows = [r + [""] * (n - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * n) + " |"]
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


TAG_KEYWORDS = {
    "tensorflow": ["tensorflow"],
    "keras": ["keras"],
    "pytorch": ["pytorch"],
    "opencv": ["opencv"],
    "nlp": ["nlp", "language model", "text generation", "sentiment", "bert", "natural language"],
    "transformers": ["transformer", "attention"],
    "computer-vision": ["image", "vision", "object detection", "segmentation", "video"],
    "generative-models": ["generative", "gan", "autoencoder", "diffusion"],
    "time-series": ["time series", "time-series", "forecast"],
    "statistics": ["anova", "likelihood", "hypothesis", "goodness of fit", "p-value", "chi-square"],
    "pandas": ["pandas", "dataframe"],
    "numpy": ["numpy"],
    "python": ["python"],
    "machine-learning": ["machine learning", "regression", "classification", "ensemble", "xgboost", "scikit"],
    "deep-learning": ["deep learning", "neural network", "cnn", "rnn", "lstm"],
    "reinforcement-learning": ["reinforcement"],
    "explainable-ai": ["shap", "interpret"],
    "graph-neural-networks": ["graph neural", "gnn", "knowledge graph"],
}


def pick_tags(title, body):
    blob = (title + " " + title + " " + body).lower()
    scored = []
    for tag, kws in TAG_KEYWORDS.items():
        c = sum(blob.count(k) for k in kws)
        if c >= 3 or any(k in title.lower() for k in kws):
            scored.append((c, tag))
    scored.sort(reverse=True)
    return [t for _, t in scored[:5]]


def convert(docx_path, out_assets_root, slug_hint=None):
    doc = Doc(docx_path)
    body = doc.root.find(q(W, "body"))
    title, blocks = None, []
    img_count = 0
    cover = None
    notes = []
    levels = set()
    for p in body.iter(q(W, "p")):
        st = para_style(p)
        if st.startswith("Heading"):
            levels.add(int(re.sub(r"\D", "", st) or 2))
    level_map = {lv: 2 + i for i, lv in enumerate(sorted(levels))}

    def save_image(rid):
        nonlocal img_count
        target = doc.rels.get(rid, (None,))[0]
        if not target or doc.rels[rid][1] == "External":
            return None
        name = "word/" + target.lstrip("/").replace("word/", "")
        try:
            data = doc.z.read(name)
        except KeyError:
            notes.append(f"missing media {target}")
            return None
        img_count += 1
        ext = Path(target).suffix.lower()
        if out_assets_root is None:
            return f"img{img_count}.webp"
        slug_dir = out_assets_root
        slug_dir.mkdir(parents=True, exist_ok=True)
        try:
            if ext == ".gif":
                if len(data) <= 1_000_000:
                    fn = f"img{img_count}.gif"
                    (slug_dir / fn).write_bytes(data)
                    return fn
                # large animated GIF -> smaller animated WebP
                from PIL import ImageSequence
                g = Image.open(io.BytesIO(data))
                w = min(g.width, 640)
                frames, durs = [], []
                for fr in ImageSequence.Iterator(g):
                    durs.append(fr.info.get("duration", 80))
                    f2 = fr.convert("RGB")
                    if w != g.width:
                        f2 = f2.resize((w, round(g.height * w / g.width)), Image.LANCZOS)
                    frames.append(f2)
                fn = f"img{img_count}.webp"
                frames[0].save(slug_dir / fn, "WEBP", save_all=True, append_images=frames[1:],
                               duration=durs, loop=0, quality=50, method=4)
                return fn
            im = Image.open(io.BytesIO(data))
            if im.width > MAX_W:
                im = im.resize((MAX_W, round(im.height * MAX_W / im.width)), Image.LANCZOS)
            has_alpha = im.mode in ("RGBA", "LA", "P")
            im = im.convert("RGBA" if has_alpha else "RGB")
            fn = f"img{img_count}.webp"
            im.save(slug_dir / fn, "WEBP", quality=82, method=4)
            return fn
        except Exception as e:  # unsupported format (emf/wmf...)
            notes.append(f"image {target} skipped: {e}")
            img_count -= 1
            return None

    styled_code = False
    for p in body.iter(q(W, "p")):
        sg, _ = collect_segments(doc, p)
        ns = [x for x in sg if x["text"].strip()]
        if ns and all(x["code"] for x in ns):
            styled_code = True
            break
    heuristic = not styled_code
    prev_code = False
    seen_text = False
    items = []  # ('para', kind, ...) sequence
    for el in body:
        if el.tag == q(W, "tbl"):
            items.append(("table", table_md(doc, el)))
            seen_text = True
            continue
        if el.tag != q(W, "p"):
            continue
        st = para_style(el)
        segs, imgs = collect_segments(doc, el)
        plain = "".join(s["text"] for s in segs)
        if st == "Title" and title is None:
            title = re.sub(r"\s+", " ", plain).strip()
            continue
        if title is None and plain.strip():
            # text before a Title style paragraph: treat as title
            title = re.sub(r"\s+", " ", plain).strip()
            continue
        nonspace = [s for s in segs if s["text"].strip()]
        all_code = bool(nonspace) and all(s["code"] for s in nonspace)
        empty = not plain.strip() and not imgs
        for rid in imgs:
            fn = save_image(rid)
            if fn:
                items.append(("image", fn, not seen_text))
        if imgs and not plain.strip():
            continue
        if empty:
            items.append(("codeblank" if (para_mark_code(el) or (heuristic and prev_code)) else "blank",))
            continue
        if re.match(r"^\s*[-\u2013\u2014]?\s*(by\s+)?rajkumar\s*$", plain, re.I) and not seen_text:
            continue
        if re.match(r"^\s*\d{1,2}/\d{1,2}/\d{4}", plain) and not seen_text:
            continue  # date stamp line from the Google-Doc template
        if re.match(r"^\s*(pic|picture|image|fig(ure)?)\s*\d*\s*(by\s+\w+)?\s*$", plain, re.I) or re.match(r"^\s*(pic|image)\s*\d*\s*by\s+rajkumar", plain, re.I):
            continue
        if heuristic and not all_code and not st.startswith("Heading") and not para_num(doc, el) and not any(x["link"] for x in segs):
            raw = "".join(x["text"] for x in segs)
            if looks_like_code(raw, prev_code):
                all_code = True
        prev_code = all_code or (prev_code and empty)
        if all_code:
            items.append(("code", "".join(s["text"] for s in segs).rstrip("\n")))
            seen_text = True
            continue
        if st.startswith("Heading"):
            lv = level_map[int(re.sub(r"\D", "", st) or 2)]
            items.append(("heading", lv, segs_to_md(segs).replace("**", "")))
            seen_text = True
            continue
        num = para_num(doc, el)
        md = segs_to_md(segs)
        if not md:
            continue
        seen_text = True
        if num:
            items.append(("li", num[0], num[1], md))
        else:
            items.append(("p", md))

    # assemble markdown
    out, i, ol_counter = [], 0, {}
    first_cover_taken = False
    while i < len(items):
        it = items[i]
        kind = it[0]
        if kind == "image":
            if it[2] and not first_cover_taken:
                cover = it[1]
                first_cover_taken = True
            else:
                out.append(f"![Figure {it[1].split('.')[0][3:]}](img/{it[1]})")
            i += 1
        elif kind in ("code", "codeblank"):
            j, buf = i, []
            while j < len(items) and items[j][0] in ("code", "codeblank"):
                buf.append(items[j][1] if items[j][0] == "code" else "")
                j += 1
            if heuristic:  # source puts a blank paragraph between every line; drop them
                buf = [b for b in buf if b.strip()]
            code = "\n".join(buf).strip("\n")
            code = re.sub(r"\n{3,}", "\n\n", code)
            if code.strip():
                out.append(f"```{guess_lang(code)}\n{code}\n```")
            i = j
        elif kind == "blank":
            i += 1
        elif kind == "heading":
            out.append("#" * it[1] + " " + it[2])
            i += 1
        elif kind == "li":
            j, buf = i, []
            while j < len(items) and (items[j][0] in ("li", "blank") ):
                if items[j][0] == "li":
                    _, lvl, ordered, md = items[j]
                    key = lvl
                    ol_counter[key] = ol_counter.get(key, 0) + 1
                    mark = f"{ol_counter[key]}." if ordered else "-"
                    buf.append("   " * lvl + f"{mark} {md}")
                j += 1
                # stop at blank followed by non-li
                if j < len(items) and items[j][0] != "li" and items[j][0] != "blank":
                    break
            ol_counter = {}
            out.append("\n".join(buf))
            i = j
        elif kind in ("table",):
            out.append(it[1])
            i += 1
        else:
            out.append(it[1])
            i += 1
    md = "\n\n".join(x for x in out if x.strip())
    return title or Path(docx_path).stem, md, cover, notes, img_count


def desc_from(md):
    for para in md.split("\n\n"):
        if para.startswith(("#", "```", "!", "|", "-", "1.")):
            continue
        t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", para)
        t = re.sub(r"[*`\\]", "", t).replace("&lt;", "<").replace("&gt;", ">")
        t = re.sub(r"\s+", " ", t).strip()
        if len(t) > 60:
            return (t[:197].rsplit(" ", 1)[0] + "...") if len(t) > 200 else t
    return ""


OVERRIDES = {  # docx filename (substring) -> AIM folder
    "Plotly": "03-01 Plotly JupyterDash",
    "CTRL_": "03-15 CTRL salesforce",
    "Maximum Likelihood": "04-16 MLE Python",
    "Object Detection Using TensorFlow": "05-17 Object Detection",
    "ODE2VAE": "03-05 ODE 2 VAE",
    "STAC": "05-05 Google STAC",
}


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def main():
    docx_dir, aim_dir, root = map(Path, sys.argv[1:4])
    folders = sorted(p.name for p in aim_dir.iterdir() if p.is_dir() and re.match(r"\d\d-\d\d ", p.name))
    posts_dir = root / "posts"
    posts_dir.mkdir(exist_ok=True)
    report = {}
    # pass 1: titles only (no image output) to match each docx to its dated AIM folder
    results = []
    for docx in sorted(docx_dir.glob("*.docx")):
        title = convert(docx, None)[0]
        keys = [norm(docx.stem), norm(title)]
        best, score = None, 0
        for f in folders:
            fn = norm(f[6:])
            for k in keys:
                r = difflib.SequenceMatcher(None, fn, k).ratio()
                if fn and (fn in k or k in fn):
                    r = max(r, 0.9)
                if r > score:
                    best, score = f, r
        results.append((docx, title, best, score))
    assigned = {}
    for docx, title, best, score in results:
        for key, f in OVERRIDES.items():
            if key in docx.name:
                assigned[f] = (docx, 1.0)
    for docx, title, best, score in sorted(results, key=lambda r: -r[3]):
        if any(d == docx for d, _ in assigned.values()):
            continue
        if best and best not in assigned and score >= 0.5:
            assigned[best] = (docx, score)
    fmap = {d: (f, sc) for f, (d, sc) in assigned.items()}
    for docx, title, _best, _score in results:
        folder, score = fmap.get(docx, (None, 0))
        slug = slugify(title) or slugify(docx.stem)
        title, md, cover, notes, nimg = convert(docx, root / "assets" / "blog" / slug)
        date = "2021-" + folder[:5] if folder else None
        entry = dict(source=docx.name, folder=folder, match_score=round(score, 2), notes=notes, images=nimg)
        if not folder:
            notes.append("no matching AIM folder: date missing")
        if date is None:
            date = "2021-05-30"
        tags = pick_tags(title, md)
        fm = ["---", f"title: {json.dumps(title, ensure_ascii=False)}", f"date: {date}",
              f"description: {json.dumps(desc_from(md), ensure_ascii=False)}",
              "tags: " + json.dumps(tags),
              "publication: Analytics India Magazine",
              'aim_url: ""']
        if cover:
            fm.append(f"cover: /assets/blog/{slug}/{cover}")
        fm += [f"source_docx: {json.dumps(docx.name)}", "---", ""]
        md = md.replace("](img/", f"](/assets/blog/{slug}/")
        (posts_dir / f"{slug}.md").write_text("\n".join(fm) + md + "\n", encoding="utf-8")
        report[slug] = entry
    # folders without a docx
    unmatched = [f for f in folders if f not in assigned]
    report["_folders_without_docx"] = unmatched
    (root / "tools" / "migration_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"posts: {len(results)}; folders without docx: {len(unmatched)}")
    for f in unmatched:
        print("  no docx:", f)


if __name__ == "__main__":
    main()
