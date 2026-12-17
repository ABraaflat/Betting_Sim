# 🎯 Daily Bet Board — how to start it

## One-time setup (PowerShell)
```
cd C:\Users\alanb\OneDrive\Documents\bet_board
python -m pip install -r requirements.txt
```

## Start the app (PowerShell, every time)
```
cd C:\Users\alanb\OneDrive\Documents\bet_board
python -m streamlit run bet_board.py
```
It opens in your browser. Press **Ctrl+C** in PowerShell to stop it.

## Odds API key
If your other apps already have your key saved, it's picked up automatically.
If not, click **⚙️ Settings**, paste the key, tick **Remember the key on this PC**, and press **Save settings**.

## What to expect
- **The first run of the day is slow.** It simulates every game and downloads data. NFL is the slowest because it loads 10 seasons the first time. After that, reopening the app is instant until you press **🎲 Re-run today's sims** in ⚙️ Settings.
- **Odds credits:** each 🔄 Fresh odds uses about 3 credits per league that has games (you get 500 a month free).
- **Every bet is $10.** Tick **Log $10** on the bets you actually place, then press the log button.
- **Results grade themselves** the next time you open the app after the games finish. You can also use **🔁 Check results now** on the My Bets tab.

## Online (Streamlit Cloud + GitHub)
With `GH_TOKEN` and `GH_REPO` in the app's Secrets, bets, app picks, settings, odds and sims are saved
to a separate branch in your repo called **betboard-data**, so nothing is lost when the app restarts,
and your phone, your PC and the robot all see the same bets.

The **🤖 morning robot** (`robot.py`, run by `.github/workflows/bet_robot.yml`) runs every day around
8:40 AM Pacific. It grades finished bets, simulates the day's games, pulls odds once and logs the app's
3★+ picks, and the four app bots (⭐ Best Bets, 💰 Profit, 🛡️ Safest, 🎰 Parlay) place their pretend $10 bets. Opening the app afterward is instant and doesn't spend more Odds API credits.
Run it by hand: GitHub → Actions → Bet Board robot → Run workflow.

## Files
| File | What it is |
|---|---|
| `bet_board.py` | The app |
| `engines\nfl_engine.py`, `nba_engine.py`, `nhl_engine.py` | Prediction engines copied from your NFL, NBA and NHL apps |
| `odds_feed.py` | Pulls odds from The Odds API |
| `picks.py` | Scores the bets and builds parlays |
| `tracker.py` | Your bet log and report card |
| `compare_tab.py` | The 🤖 App vs Me tab: your bets vs the four app bots, with charts |
| `daily.py` | The day's sims, odds and app picks (shared by the app and the robot) |
| `gh_store.py` | Saves to the GitHub data branch, or the local data folder on your PC |
| `robot.py` + `.github\workflows\bet_robot.yml` | The morning robot |
| `data\` | Your saved bets, the app's picks, settings, and today's sims (created automatically) |

Your NFL, NBA and NHL apps are not used or changed by this app.
If you upgrade one of their models later, the engine file here needs re-copying to match.
