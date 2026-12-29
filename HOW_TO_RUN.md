# How to run the app

The app shows our forecasts for past days of 2026. Everything it needs is already saved in this project, so you do not download data or train anything.

## The first time

You need [Python](https://www.python.org/downloads/) 3.13.

**1. Open a terminal in the project folder.** This is the folder with the file `app.py`. On many computers you can right-click inside the folder and choose "Open in Terminal".

**2. Make a separate place for the packages.** This keeps them apart from the rest of your computer. If the folder already has a `.venv` folder, skip this step.

```bash
python3 -m venv .venv
```

**3. Turn it on.**

| Your computer | Command |
| --- | --- |
| Linux or Mac | `source .venv/bin/activate` |
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |

You now see `(.venv)` at the start of the line.

**4. Install what the app needs.**

```bash
pip install -r requirements.txt
```

**5. Start the app.**

```bash
streamlit run app.py
```

Your browser opens the page. If it does not, open the "Local URL" from the terminal, normally http://localhost:8501.

**To stop the app,** go back to the terminal and press `Ctrl + C`.

## Every other time

Open a terminal in the project folder, then:

```bash
source .venv/bin/activate
streamlit run app.py
```

## How to use the page

1. Click one of the four example buttons, or pick a day.
2. Read the warning and the hours to avoid.
3. Look at the chart. The dashed line is the limit for a high-demand day.
4. Below the chart you see what really happened.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `streamlit: command not found` | Do step 3 again, then step 4 |
| `File does not exist: app.py` | You are in the wrong folder. Go to the folder with `app.py` |
| `python3: command not found` | Install Python. On Windows, try `python` instead of `python3` |
| An error when installing pandas or Streamlit | Check your version with `python3 --version`. We tested 3.13 |
| "Our data ends on December 25, 2026" | This is not an error. Pick an earlier day |

These steps were tested on Linux. The Windows and Mac commands are the usual ones, but we did not test them.
