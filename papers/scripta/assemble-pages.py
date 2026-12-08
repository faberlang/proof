#!/usr/bin/env python3
"""Assemble built PDFs from papers/ into a static site directory for GitHub Pages."""

from __future__ import annotations

import argparse
import html
import re
import shutil
import sys
from pathlib import Path


def series_sort_key(path: Path) -> tuple[int, int, int, str]:
    """Order numbered papers cleanly so `06-...` precedes `06-01-...`, `06-02-...`, etc."""
    name = path.name
    m = re.match(r"^(\d+)(?:-(\d+))?(?:-|$)", name)
    if m:
        major = int(m.group(1))
        if m.group(2) is None:
            return (major, 0, 0, name)
        return (major, 1, int(m.group(2)), name)
    return (sys.maxsize, 1, sys.maxsize, name)


def extract_title(readme_path: Path, fallback: str) -> str:
    if readme_path.is_file():
        for line in readme_path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^#\s+(.+)$", line.strip())
            if m:
                return m.group(1).strip()
    return fallback


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent.parent)
    parser.add_argument("--out", type=Path, required=True, help="Output directory for static Pages site")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    out_dir = args.out.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "papers").mkdir(parents=True, exist_ok=True)

    series_entries: list[tuple[str, str, str]] = []
    papers_root = repo_root / "papers"
    paper_dirs = sorted(
        (
            p
            for p in papers_root.iterdir()
            if p.is_dir() and not p.name.startswith(".") and p.name != "scripta" and (p / "scripta" / "build").is_file()
        ),
        key=series_sort_key,
    )
    for paper_dir in paper_dirs:
        slug = paper_dir.name
        pdf_src = paper_dir / f"{slug}.pdf"
        if not pdf_src.is_file():
            print(f"error: expected built PDF missing: {pdf_src}", file=sys.stderr)
            return 1
        pdf_dst = out_dir / "papers" / f"{slug}.pdf"
        shutil.copy2(pdf_src, pdf_dst)
        title = extract_title(paper_dir / "README.md", slug)
        series_entries.append((slug, title, f"papers/{slug}.pdf"))

    if not series_entries:
        print("error: no numbered papers were assembled from papers/", file=sys.stderr)
        return 1

    items_html = "\n".join(
        f'      <li><a href="{html.escape(href)}">{html.escape(title)}</a> '
        f'<code>{html.escape(slug)}.pdf</code></li>'
        for slug, title, href in series_entries
    )

    index_html = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Faber Technical Papers</title>
    <style>
      body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        max-width: 720px;
        margin: 3rem auto;
        padding: 0 1.25rem;
        color: #1b1f23;
        line-height: 1.6;
      }}
      h1, h2 {{ font-weight: 600; }}
      a {{ color: #1f4e79; text-decoration: none; }}
      a:hover {{ text-decoration: underline; }}
      code {{ background: #f3f4f6; padding: 0.15rem 0.35rem; border-radius: 4px; font-size: 0.9em; }}
      .meta {{ color: #57606a; font-size: 0.95rem; }}
    </style>
  </head>
  <body>
    <h1>Faber Technical Papers</h1>
    <p class="meta">
      Built directly from LaTeX sources in
      <a href="https://github.com/faberlang/proof">faberlang/proof</a>.
      Click any title to view the PDF in your browser.
    </p>
    <h2>Numbered Paper Series</h2>
    <ul>
{items_html}
    </ul>
  </body>
</html>
"""
    (out_dir / "index.html").write_text(index_html, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Assembled {len(series_entries)} series paper(s) into {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
