# rajkumargalaxy.github.io

Personal portfolio (static HTML, iPortfolio template) plus a blog built with [Eleventy](https://www.11ty.dev/).

## Layout
- `index.html` + `assets/` - landing page, copied as-is to the site root
- `posts/*.md` - one Markdown file per blog post (front matter: title, date, description, tags, category, aim_url, cover)
- `assets/blog/<slug>/` - optimised images for each post
- `_includes/`, `blog/index.njk`, `assets/css/blog.css` - blog layouts
- `_data/kaggle_posts.json` - Kaggle notebooks listed on the blog page (link-out only)
- `tools/` - one-off migration scripts (docx -> Markdown, URL merge)

## Add a post
Create `posts/my-title.md`:

```
---
title: "My title"
date: 2026-01-31
description: "One-line summary"
tags: ["python", "nlp"]
publication: "Analytics India Magazine"   # or "rajkumargalaxy.github.io"
aim_url: ""                              # link to the original, if published elsewhere
cover: /assets/blog/my-title/cover.webp   # optional
---
Markdown body. Use fenced code blocks with a language, e.g. ```python
```
Put images in `assets/blog/my-title/`.

## Build locally
`npm install && npm start` (serves on http://localhost:8080). Deployment: GitHub Action `.github/workflows/pages.yml`
(set Settings -> Pages -> Source to **GitHub Actions**).
