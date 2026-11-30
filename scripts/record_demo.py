"""Re-record assets/screenshot.png and assets/demo.gif from the running Streamlit app.

Steps (from the repo root):
    pip install playwright pillow
    streamlit run app.py --server.port 8599      # in a second terminal
    python scripts/record_demo.py
"""

import asyncio
import io

from PIL import Image
from playwright.async_api import async_playwright

URL = "http://localhost:8599"
OUT = "assets"
TOPIC = "retrieval-augmented generation"


async def main() -> None:
    frames, durations = [], []
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")  # uses your installed Chrome
        page = await browser.new_page(viewport={"width": 1400, "height": 860})

        async def snap(ms: int) -> None:
            frames.append(Image.open(io.BytesIO(await page.screenshot())).convert("RGB"))
            durations.append(ms)

        await page.goto(URL)
        await page.wait_for_selector("text=AI Research Agent", timeout=30000)
        await page.wait_for_timeout(2500)
        await snap(1200)

        box = page.get_by_label("Research topic")
        await box.fill("")
        for i in range(0, len(TOPIC), 4):
            await box.type(TOPIC[i : i + 4])
            await snap(120)
        await box.press("Tab")
        await page.wait_for_timeout(500)

        await page.get_by_role("button", name="Research").click()
        # Real LLMs take longer than demo mode, so allow up to 3 minutes.
        await page.wait_for_selector("text=Saved report to memory", timeout=180000)
        await page.wait_for_timeout(1500)
        await snap(2500)
        await page.screenshot(path=f"{OUT}/screenshot.png")

        for _ in range(3):
            await page.mouse.move(900, 500)
            await page.mouse.wheel(0, 250)
            await page.wait_for_timeout(400)
            await snap(1300)
        await snap(1500)
        await browser.close()

    small = [f.resize((1000, int(f.height * 1000 / f.width)), Image.LANCZOS) for f in frames]
    palette = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in small]
    palette[0].save(f"{OUT}/demo.gif", save_all=True, append_images=palette[1:],
                    duration=durations, loop=0, optimize=True)
    print(f"Saved {len(frames)} frames to {OUT}/demo.gif and {OUT}/screenshot.png")


if __name__ == "__main__":
    asyncio.run(main())
