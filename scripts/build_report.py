"""Render REPORT.md to report.pdf (Markdown -> HTML -> headless Chrome).

uv run --with markdown python scripts/build_report.py
"""
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: Letter; margin: 0.7in 0.75in; }
body { font-family: "Times New Roman", Times, serif; font-size: 10.5pt; line-height: 1.32; color: #111; }
h1 { font-size: 16pt; margin: 0 0 4pt; line-height: 1.2; }
h1 + p { margin-top: 0; color: #333; }
h2 { font-size: 12pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 6pt; text-align: justify; }
ul, ol { margin: 0 0 6pt; padding-left: 18pt; }
li { margin: 1pt 0; }
table { border-collapse: collapse; margin: 4pt 0 8pt; font-size: 9.5pt; break-inside: avoid; }
th, td { border-bottom: 0.5pt solid #bbb; padding: 2pt 7pt; text-align: left; }
th { border-bottom: 1pt solid #333; }
img { display: block; margin: 6pt auto 2pt; max-width: 86%; break-inside: avoid; }
img[alt="Model comparison"], img[alt="Few-shot"] { max-width: 62%; }
img[alt="Demo timeline"] { max-width: 60%; }
img[alt="Demo Grad-CAM"] { max-width: 56%; }
p:has(> img) { break-inside: avoid; break-after: avoid; margin-bottom: 0; text-align: center; }
p:has(> img) + p { font-size: 9pt; color: #333; margin: 0 0 9pt; text-align: center; }
code { font-family: Menlo, monospace; font-size: 8.5pt; }
a { color: #1a4fa0; text-decoration: none; }
"""

def tidy(md: str) -> str:
    """Python-Markdown needs a blank line before a list and between an image and its caption."""
    out, prev = [], ""
    for line in md.splitlines():
        is_item = bool(re.match(r"(\d+\.|-) ", line))
        prev_item = bool(re.match(r"(\d+\.|-) |\s{2,}\S", prev))
        if (is_item and prev.strip() and not prev_item) or (line.startswith("*Figure") and prev.startswith("![")):
            out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


md = tidy((ROOT / "REPORT.md").read_text())
body = markdown.markdown(md, extensions=["tables", "sane_lists"])
html = f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>'
out_html = ROOT / "report.html"
out_html.write_text(html)
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={ROOT / 'report.pdf'}", out_html.as_uri()],
               check=True, capture_output=True)
out_html.unlink()
print("wrote", ROOT / "report.pdf")
