from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path="/usr/bin/chromium", args=["--no-sandbox"]
    )
    page = browser.new_page()
    failures = []
    page.on("pageerror", lambda err: failures.append(str(err)))
    page.set_content(Path("space.html").read_text())
    for w in (1300, 390):
        page.set_viewport_size({"width": w, "height": 940})
        for scene in range(3):
            page.select_option("#scene", str(scene))
            for group in range(4):
                page.select_option("#group", str(group))
                for i in (0, 4, 8):
                    page.locator("#frame").fill(str(i))
                    page.wait_for_function(
                        "Number(document.getElementById('rgb').dataset.ready)===draw"
                    )
                    assert page.evaluate("document.documentElement.scrollWidth") <= w
                    assert ("Held out" in page.inner_text("#time")) == (i == 8)
        before = page.inner_text("#metrics")
        page.check("#scale")
        assert before != page.inner_text("#metrics")
        page.uncheck("#scale")
        page.locator("#yaw").fill("-32")
        assert "-32" in page.inner_text("#angle")
    assert not failures, failures
    browser.close()
print("Desktop and mobile checks passed.")
