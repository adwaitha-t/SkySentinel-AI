"""Turn docs/REPORT.md (or another doc) into a print-ready PDF using headless Chrome.

    pip install markdown
    python docs/make_pdf.py                 # -> docs/REPORT.pdf
    python docs/make_pdf.py docs/TESTING_REPORT.md

Fill in the ✍️ notes in REPORT.md first; the script warns if any are left.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import markdown

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "chromium-browser", "chrome",
]

CSS = """
@page { size: A4; margin: 16mm 15mm; }
body { font-family: -apple-system, Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1d232b; }
h1 { font-size: 20pt; margin: 0 0 4pt; } h2 { font-size: 14pt; margin: 18pt 0 6pt; border-bottom: 1px solid #dde3ea; padding-bottom: 3pt; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #dde3ea; padding: 4pt 6pt; text-align: left; vertical-align: top; }
th { background: #f3f6f9; }
code { font-family: Menlo, monospace; font-size: 8.6pt; background: #f3f6f9; padding: 0 2pt; border-radius: 3px; }
pre { background: #f3f6f9; padding: 6pt 8pt; border-radius: 6px; white-space: pre-wrap; font-size: 8.4pt; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 100%; page-break-inside: avoid; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; background: #fff7e0; border-left: 4px solid #d28e05; }
a { color: #1f6fc5; text-decoration: none; }
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        path = c if Path(c).exists() else shutil.which(c)
        if path:
            return path
    sys.exit("Chrome/Chromium not found. Open the .html file in a browser and print to PDF instead.")


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("REPORT.md")).resolve()
    text = src.read_text(encoding="utf-8")
    if "✍️" in text:
        print(f"warning: {src.name} still has ✍️ notes to fill in", file=sys.stderr)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    html_path = src.with_suffix(".html")
    html_path.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{src.stem}</title>"
                         f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    pdf_path = src.with_suffix(".pdf")
    subprocess.run([find_chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()],
                   check=True, capture_output=True)
    print(f"wrote {pdf_path}")


if __name__ == "__main__":
    main()
