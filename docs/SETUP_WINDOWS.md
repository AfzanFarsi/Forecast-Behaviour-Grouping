# Run the project on Windows 11 with VS Code

## Before you start
Install [Python 3.11 or 3.12 (64-bit)](https://www.python.org/downloads/windows/) and tick
**Add python.exe to PATH**. Do not use 3.13 or 3.14: the pinned library versions were tested on 3.11.
Install [Visual Studio Code](https://code.visualstudio.com/) and its **Python** extension.

## Steps
1. **Download** `Forecast_Behaviour_Grouping_INT396.zip`.
2. **Extract:** right-click → *Extract All* → choose a short path such as `C:\Projects`.
   Avoid OneDrive folders.
3. **Open VS Code.**
4. **File → Open Folder** → select `Forecast_Behaviour_Grouping` (the folder that contains `app.py`).
5. **Terminal → New Terminal** (PowerShell).
6. **Check Python:**
   ```powershell
   py --list
   py -3.11 --version
   ```
   If you installed 3.12, use `py -3.12` below.
7. **Virtual environment:**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If activation is blocked, run this once in the same terminal, then activate again:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```
   Success: the prompt begins with `(.venv)`.
8. **Install libraries** (needs internet, a few minutes):
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements-dev.txt
   ```
   Success: `Successfully installed ...`.
9. **Test the code on a small artificial sample** (no download needed):
   ```powershell
   python -m pytest
   ```
   Success: all tests `passed`.
10. **Check the data source** (about a minute):
    ```powershell
    python -m src.data_collection.downloader --check
    ```
    Success: `Availability check PASSED`. If not, stop and read the warnings (see below).
11. **Download and run everything:**
    ```powershell
    python run_pipeline.py
    ```
    The download is about 660 files. Because of the free API's hourly limit, expect **roughly
    1 to 2 hours**, including a long pause, and then about 10-20 minutes of computation. Keep the laptop awake. If it stops, run the same
    command again; finished files are skipped. Success ends with `ALL DONE`.

    Script order (done automatically): download → preprocess → features → clustering →
    behaviour → blending → summary → figures → report → slides.
12. **Models and results** are now in `models\`, `reports\tables\`, `reports\figures\`.
    To rebuild without downloading: `python run_pipeline.py --skip-download`
13. **Start the dashboard:**
    ```powershell
    streamlit run app.py
    ```
    If Streamlit asks for an e-mail, press Enter. The browser opens **http://localhost:8501**.
    Stop it with `Ctrl + C`.

## Optional: add dashboard screenshots to the report and slides
Keep the dashboard running, open a second terminal:
```powershell
.\.venv\Scripts\Activate.ps1
pip install playwright
python -m playwright install chromium
python scripts\capture_screenshots.py
python -m src.reporting.report
python -m src.reporting.slides
```
(You can instead save your own screenshots as PNG files in `reports\screenshots\`.)

## Notebooks
Open a file in `notebooks\`, choose the `.venv` kernel, click **Run All** (after the pipeline).

## Troubleshooting
| Problem | Fix |
|---|---|
| `python` or `py` not recognised | Reinstall Python with *Add to PATH*; restart VS Code. |
| Package installation fails | Check `python --version` is 3.11/3.12 inside `.venv`; upgrade pip; delete `.venv` and recreate; check internet or college proxy. |
| `ModuleNotFoundError: src` | Run commands from the project folder (where `app.py` is). |
| `ModuleNotFoundError` for a library | The virtual environment is not active. Activate it. |
| Download waits for a long time | Normal rate limiting. |
| `STOPPED: ... daily limit` | Run again the next day. |
| `--check` shows incomplete data in the first week only | In `config\config.yaml` move `period.start` later (for example `2024-07-01`) and `splits.train_end` / `validation_end` so training still covers 12 months, then run the check again. |
| A variable is missing in both weeks, or `Request rejected` | Copy the log text and ask for help. Do not fill gaps by hand. |
| Missing dataset / model files not found | Run `python run_pipeline.py`. |
| `Permission denied` on .docx/.pptx/.csv | Close the file in Word, PowerPoint or Excel. |
| Wrong file path | Do not move single files; open the whole project folder. |
| Port already in use | `streamlit run app.py --server.port 8502` |
| Streamlit page shows an error | Read the last line in the terminal; rerun the pipeline; reinstall requirements. |
| Detailed log | `logs\pipeline.log` |
