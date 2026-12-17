"""
🤖 Bet Board morning robot — runs on GitHub every morning (see .github/workflows/bet_robot.yml).

1. Grades yesterday's (and any older) open bets and app picks.
2. Simulates today's NFL, NBA and NHL games.
3. Pulls today's odds once (so opening the app later doesn't spend more credits).
4. Logs the app's own 3★+ picks for the Report Card, and the four app bots place their $10 bets.
5. Deletes saved sims older than a week.

Everything is saved to the betboard-data branch through gh_store.
You can also run it on your PC (PowerShell, in the bet_board folder):  python robot.py
"""
import datetime as dt
import json
import sys
from zoneinfo import ZoneInfo

import daily
import gh_store
import odds_feed
import picks
import tracker

ET = ZoneInfo("America/New_York")


def main():
    day = dt.datetime.now(ET).date()
    print(f"🤖 Bet Board robot — {day}  (saving to: {gh_store.mode()})")
    problems = []

    # 1. grade
    for which in ("mine", "app", "bots"):
        try:
            n = tracker.grade(which, daily.ENGINES)
            print(f"  graded {n} {dict(mine='of your bets', app='app picks', bots='bot bets')[which]}")
        except Exception as e:
            problems.append(f"grading {which}: {e}")

    # 2. sims
    try:
        settings = json.loads(gh_store.read_text("settings.json") or "{}")
    except Exception:
        settings = {}
    leagues = settings.get("leagues") or ["NFL", "NBA", "NHL"]
    saved, errors = daily.run_sims(day, leagues, saved={},
                                   progress=lambda i, n, lg: print(f"  simulating {lg}…", flush=True))
    for lg, e in errors.items():
        problems.append(f"{lg} sims: {e}")
    games = [g for lg in leagues for g in saved.get(lg, {}).get("games", [])]
    for lg in leagues:
        print(f"  {lg}: {len(saved.get(lg, {}).get('games', []))} games simulated")

    # 3. odds (only leagues that actually play today)
    with_games = sorted({g["league"] for g in games})
    key = daily.odds_key_from_env()
    if with_games and not key:
        problems.append("ODDS_API_KEY secret is missing, so no odds were pulled")
    offers, info, oerr = daily.get_odds(with_games, key, force=bool(key))
    for lg, e in oerr.items():
        problems.append(f"{lg} odds: {e}")
    left = [v.get("left") for v in info.values() if v.get("left")]
    if left:
        print(f"  odds pulled · {left[-1]} Odds API credits left this month")

    # 4. the app's own picks
    try:
        board, _ = picks.build_board(games, offers, odds_feed.market_fair(offers),
                                     trust=float(settings.get("trust", 0.5)))
        n = daily.log_app_picks(board, day)
        print(f"  logged {n} app pick(s) (3★ or better)")
        for bot, k in daily.place_bot_bets(board, offers, day, float(settings.get("safe_min", 0.65))).items():
            print(f"  {bot}: placed {k} bet(s)")
        if not board.empty:
            for r in picks.best_bets(board, n=5).itertuples():
                print(f"    {'★' * r.stars:<5} {r.league} {r.game}: {r.bet} {r.odds} ({r.book})  hit {r.hit:.0%}  EV ${r.ev:+.2f}")
    except Exception as e:
        problems.append(f"picks: {e}")

    # 5. tidy up
    try:
        daily.clean_old_sims()
    except Exception as e:
        print("  (couldn't clean old sims:", e, ")")

    if problems:
        print("\n⚠️ Problems:")
        for p in problems:
            print("  -", p)
    # only fail the run (red ❌ on GitHub) if nothing useful happened at all
    if not games and errors and len(errors) >= len(leagues):
        sys.exit(1)
    print("✅ done")


if __name__ == "__main__":
    main()
