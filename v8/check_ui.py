from playwright.sync_api import sync_playwright
from pathlib import Path

with sync_playwright() as driver:
    browser = driver.chromium.launch(
        executable_path="/usr/bin/chromium", args=["--no-sandbox"]
    )
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(error))
    page.set_content(Path("comparison.html").read_text())
    for width in (1100, 390):
        page.set_viewport_size({"width": width, "height": 920})
        for split in ("pooled", "new", "holdout", "test"):
            page.select_option("#split", split)
            for mode in ("adaptive", "fast"):
                page.select_option("#mode", mode)
                for toggle in ("detail", "any", "win", "loss", "change", "skip"):
                    page.select_option("#filter", toggle)
                    assert page.locator("#body tr").count() == 10
                    page.evaluate("step(1);step(-1)")
                    assert (
                        page.evaluate("document.documentElement.scrollWidth") == width
                    )
    assert not errors, errors
    browser.close()
print("Dashboard checks passed")
