"""Optional local Chromium checks. Playwright is only required for this script."""

from playwright.sync_api import sync_playwright
from pathlib import Path

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path="/usr/bin/chromium", args=["--no-sandbox"]
    )
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_content(Path("comparison.html").read_text())
    for width in [1280, 390]:
        page.set_viewport_size(dict(width=width, height=920))
        for g, n in [
            ("unseen", 11),
            ("replication", 4),
            ("previous", 4),
            ("economy", 3),
        ]:
            page.select_option("#group", g)
            assert page.locator("#body tr").count() == n
            assert page.locator("#parts tr").count() == 7
        for c in range(3):
            page.select_option("#condition", str(c))
            for k in range(4):
                page.select_option("#method", str(k))
                for f in ("all", "hit", "miss", "gain"):
                    page.select_option("#filter", f)
                    page.evaluate("render(idx+1);render(idx-1)")
                    assert (
                        page.evaluate("document.documentElement.scrollWidth") == width
                    )
            page.select_option("#filter", "all")
            assert page.evaluate("list.length") == 576
            page.wait_for_function(
                "document.getElementById('hidden').getContext('2d').getImageData(10,10,1,1).data[3]>0"
            )
    assert not errors, errors
    browser.close()
print("Browser checks passed")
