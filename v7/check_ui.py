"""Optional dashboard smoke test using Chromium and Playwright."""

from playwright.sync_api import sync_playwright
from pathlib import Path

with sync_playwright() as w:
    b = w.chromium.launch(executable_path="/usr/bin/chromium", args=["--no-sandbox"])
    p = b.new_page()
    p.set_content(Path("comparison.html").read_text())
    for width in [1100, 390]:
        p.set_viewport_size({"width": width, "height": 850})
        for k in ["test", "holdout"]:
            p.select_option("#split", k)
            assert p.locator("tbody tr").count() == 6
            for i in range(9):
                p.locator("#level").fill(str(i))
                assert p.locator("#chart .hi").count() == 1
            assert p.evaluate("document.documentElement.scrollWidth") <= width
            assert p.evaluate("[...document.images].every(x=>x.naturalWidth===96)")
    print("Dashboard passed")
    b.close()
