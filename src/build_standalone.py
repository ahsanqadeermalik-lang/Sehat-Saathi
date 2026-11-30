"""Build ONE self-contained HTML file (engine + model inlined) that opens offline on any phone or PC,
and a ready-to-upload 'phone_web' folder (drag it onto https://app.netlify.com/drop for a free https link)."""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "app/static"
html = (S / "index.html").read_text(encoding="utf-8")
engine = (S / "engine.js").read_text(encoding="utf-8")
model = (S / "model.json").read_text(encoding="utf-8")
html = html.replace('<script src="engine.js"></script>', f"<script>{engine}</script>\n<script>window.__MODEL__={model};</script>")
for tag in ('<link rel="manifest" href="manifest.webmanifest">',):
    html = html.replace(tag, "")
import base64
for f in (S / "fonts").glob("*.woff2"):
    html = html.replace(f"url(fonts/{f.name})", "url(data:font/woff2;base64," + base64.b64encode(f.read_bytes()).decode() + ")")
(ROOT / "Sehat_Saathi_standalone.html").write_text(html, encoding="utf-8")
dist = ROOT / "phone_web"
if dist.exists(): shutil.rmtree(dist)
shutil.copytree(S, dist)
(dist / "netlify.toml").write_text('[[headers]]\n  for = "/sw.js"\n  [headers.values]\n    Cache-Control = "no-cache"\n', encoding="utf-8")
print("standalone", round((ROOT / "Sehat_Saathi_standalone.html").stat().st_size / 1e6, 2), "MB | phone_web files:", sorted(p.name for p in dist.iterdir()))
