from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path="/usr/bin/chromium", args=["--no-sandbox"]
    )
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_content(Path("attention.html").read_text())
    for w in (1280, 390):
        page.set_viewport_size(dict(width=w, height=920))
        for s in range(8):
            page.select_option("#scene", str(s))
            page.locator("#back").click()
            assert "Frame 5" in page.inner_text("#info")
            page.locator("#next").click()
            assert "Arrival" in page.inner_text("#info")
            page.locator("#multi").click()
            page.wait_for_function(
                "Array.from(document.images).every(i=>i.complete && i.naturalWidth===224)"
            )
        for name in ["vehicle", "diverse", "unseen", "texture", "photo_composite"]:
            page.select_option("#test", name)
            assert page.locator("#results tr").count() == (
                6 if name in ["texture", "photo_composite"] else 5
            )
            assert page.evaluate("document.documentElement.scrollWidth") == w
    assert not errors, errors
    browser.close()
print("Browser checks passed")
