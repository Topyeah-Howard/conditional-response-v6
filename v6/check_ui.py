from playwright.sync_api import sync_playwright
from pathlib import Path

with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/chromium", args=["--no-sandbox"])
    page = b.new_page(viewport={"width": 1080, "height": 1080})
    errs = []
    page.on("pageerror", lambda e: errs.append(e))
    page.set_content(Path("comparison.html").read_text())
    page.screenshot(path="../compare6.png")
    for i in range(3):
        page.locator("button").nth(i).click()
        assert page.locator("#body tr").count() == 7
        for j in range(9):
            page.select_option("select", str(j))
            assert page.locator("canvas").count() == 4
    page.set_viewport_size({"width": 390, "height": 840})
    assert page.evaluate("document.documentElement.scrollWidth") == 390
    assert not errs, errs
    b.close()
