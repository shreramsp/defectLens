"""Assemble the demo app and publish it as a Hugging Face Space.

Note (Dec 2026): Hugging Face Spaces now requires a paid plan to host Gradio apps, so the public demo runs on
Streamlit Community Cloud from ``app/streamlit_app.py`` instead. This script is kept for anyone with a paid plan.

Usage:  python scripts/deploy_space.py
Reads HF_TOKEN (and GEMINI_API_KEY_DEMO or GEMINI_API_KEY) from .env. The Gemini key is
stored as an encrypted Space *secret*; it is never written into any file.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import gradio
from dotenv import dotenv_values
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def stage(dest: Path) -> None:
    app = ROOT / "app"
    shutil.copy2(app / "app.py", dest / "app.py")
    shutil.copy2(app / "requirements.txt", dest / "requirements.txt")
    readme = (app / "SPACE_README.md").read_text().replace("GRADIO_VERSION", gradio.__version__)
    (dest / "README.md").write_text(readme)
    shutil.copytree(app / "assets", dest / "assets")
    if (app / "examples").exists():
        shutil.copytree(app / "examples", dest / "examples")
    for sub in ("guides", "index"):
        shutil.copytree(ROOT / "data" / sub, dest / "data" / sub)
    figs = ROOT / "results" / "figures" / "03_evaluate"
    if figs.exists():
        shutil.copytree(figs, dest / "assets" / "figures")
    table = ROOT / "results" / "metrics" / "test_results.csv"
    if table.exists():
        shutil.copy2(table, dest / "assets" / "test_results.csv")


def main() -> None:
    env = dotenv_values(ROOT / ".env")
    api = HfApi(token=env["HF_TOKEN"])
    user = api.whoami()["name"]
    space_id = f"{user}/defectlens"
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    gemini_key = env.get("GEMINI_API_KEY_DEMO") or env.get("GEMINI_API_KEY")
    if gemini_key:
        api.add_space_secret(space_id, "GEMINI_API_KEY", gemini_key)
    api.add_space_variable(space_id, "MODELS_REPO", f"{user}/defectlens-models")
    api.add_space_variable(space_id, "DAILY_AGENT_LIMIT", os.environ.get("DAILY_AGENT_LIMIT", "40"))
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        api.upload_folder(folder_path=tmp, repo_id=space_id, repo_type="space", commit_message="Deploy DefectLens demo")
    print(f"Deployed: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
