"""Take the screenshot for the README: real app, real models, synthetic documents.

    pip install playwright && playwright install chromium
    python docs/screenshot.py docs/screenshot.png
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [
    "Baş ağrısı olan kaç hasta var?",
    "Yatan hastayı saat kaçta ziyaret edebilirim?",
    "işıl kurgunun randevusu ne zaman",
]
PORT = 8599


def main(target: str) -> None:
    command = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless=true", f"--server.port={PORT}"]
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
        env = {**os.environ, "RAG_DB": str(Path(folder) / "a.db")}
        app = subprocess.Popen(command, cwd=ROOT, env=env)
        try:
            browser = p.chromium.launch(executable_path=os.environ.get("CHROME"))
            page = browser.new_page(viewport={"width": 1180, "height": 1000}, device_scale_factor=2)
            for _ in range(60):
                try:
                    page.goto(f"http://127.0.0.1:{PORT}")
                    break
                except Exception:
                    page.wait_for_timeout(500)
            page.get_by_role("button", name="Uydurma örnek dosyaları ekle").click()
            expect(page.get_by_text("ornek_randevu_listesi.pdf: 49 parça eklendi.")).to_be_visible(timeout=600_000)
            box = page.get_by_placeholder("Belgeler hakkında soru sor")
            for i, question in enumerate(QUESTIONS, 1):
                box.fill(question)
                box.press("Enter")
                # The caption under the reply appears when the reply is complete.
                expect(page.get_by_text("dil modeli")).to_have_count(i, timeout=300_000)
            page.wait_for_timeout(1500)
            page.screenshot(path=target)
            browser.close()
        finally:
            app.terminate()


if __name__ == "__main__":
    main(sys.argv[1])
