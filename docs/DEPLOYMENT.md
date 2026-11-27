# Put the project online

| Where | Meaning |
|---|---|
| Local run | The dashboard runs only on your laptop (`localhost`). |
| GitHub | Stores your code and files online. It does **not** run the app. |
| Streamlit Community Cloud | Reads your GitHub repository and runs the app at a public web address. |

**Run the pipeline successfully first.** The online app uses the files in `data/processed`,
`models` and `reports/tables`; it does not download data itself.

Privacy: the report, slides and *About* page contain your name and registration number.
Use a private repository, or remove them, if you do not want them public.

## 1. GitHub account and repository
1. Sign up at https://github.com/ and verify your e-mail.
2. Click **+ → New repository**. Name: `forecast-behaviour-grouping`.
3. Do **not** add a README, .gitignore or licence (the project already has files). Create it.

## 2. Push from VS Code
Install Git from https://git-scm.com/download/win, restart VS Code, then in the project terminal:
```powershell
git --version
git config --global user.name "Syed Afzan Farsi"
git config --global user.email "YOUR_GITHUB_EMAIL"
git init
git add .
git status
git commit -m "INT396 forecast behaviour grouping project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/forecast-behaviour-grouping.git
git push -u origin main
```
A browser window asks you to sign in. Replace `YOUR_USERNAME` and `YOUR_GITHUB_EMAIL`.

Before committing, `git status` must **not** list `.venv` or files in `data/raw`.
Check large files (GitHub rejects files over 100 MB):
```powershell
Get-ChildItem -Recurse -File | Where-Object { $_.Length -gt 50MB -and $_.FullName -notmatch '\\.venv' }
```
No API keys or passwords are needed by this project. Never add any.

## 3. Deploy
1. Open https://share.streamlit.io/ and **Continue with GitHub**; authorise access.
2. Click **Create app** and choose to deploy from a GitHub repository.
3. Repository: `YOUR_USERNAME/forecast-behaviour-grouping`; Branch: `main`; Main file path: `app.py`.
4. Choose an app URL if offered. In **Advanced settings** select **Python 3.11**
   (the saved model files need the same library and Python versions).
5. Click **Deploy** and wait for the build.

Your address will look like `https://<your-chosen-name>.streamlit.app`. It exists only after
you deploy; copy the real one from the browser.

## 4. Test the live app
Open it in a private window, visit all eight pages, change filters, and confirm there is **no**
red "synthetic test data" banner.

## 5. Troubleshooting
| Problem | Fix |
|---|---|
| "Results have not been generated yet" | Processed data or models were not pushed. Run the pipeline, then `git add data/processed models reports data/external`, commit, push. |
| Dependency build fails | Select Python 3.11; keep `requirements.txt` unchanged in the repository root. |
| Model loading error | Rerun the pipeline locally with the pinned versions, commit `models/` again. |
| `ModuleNotFoundError: src` or `dashboard` | `src/` and `dashboard/` must be next to `app.py`. |
| Memory limit or slow app | Restart the app from its menu; reduce locations and rerun the pipeline if necessary. |
| File over 100 MB | Do not commit it. Raw data are already ignored; the dashboard does not need them. |
| App sleeping | Open it and wake it before your demonstration. |

Open **Manage app** (bottom corner of your deployed app) to read the error log.

## 6. Update the live app
```powershell
git add .
git commit -m "Describe the change"
git push
```
The app updates from GitHub automatically; reboot it from the menu if it does not.
