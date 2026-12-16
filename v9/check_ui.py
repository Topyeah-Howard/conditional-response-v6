"""Optional browser smoke test for the self-contained dashboard."""

from playwright.sync_api import sync_playwright
from pathlib import Path

with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/chromium", args=["--no-sandbox"])
    page = b.new_page()
    errs = []
    page.on("pageerror", lambda e: errs.append(str(e)))
    page.set_content(Path("comparison.html").read_text())
    for width in (1100, 390):
        page.set_viewport_size(dict(width=width, height=920))
        for k in ("replication", "previous", "test", "holdout", "new"):
            page.select_option("#group", k)
            assert page.locator("#body tr").count() == 12
        for k in ("miss", "change", "ok", "any"):
            page.select_option("#filter", k)
            page.click("#next")
            page.click("#prev")
            assert page.evaluate("document.documentElement.scrollWidth") == width
            assert page.evaluate("list.length>0")
            page.wait_for_function(
                "document.querySelector('#hidden').getContext('2d').getImageData(10,10,1,1).data[3]>0"
            )
    assert not errs, errs
    b.close()
print("Browser checks passed")
