"""
The day's work, shared by the app (bet_board.py) and the morning robot (robot.py):
simulate the games, pull odds, score the board, and log the app's own picks.
"""
import datetime as dt
import gzip
import os
import pickle

import numpy as np
import pandas as pd

import gh_store
import odds_feed
import picks
import tracker
from engines import nba_engine, nfl_engine, nhl_engine

ENGINES = {"NFL": nfl_engine, "NBA": nba_engine, "NHL": nhl_engine}
KEEP_DRAWS = 20000          # sims kept per game when saving (plenty for 0.5-point accuracy, keeps files small)
APP_PICK_STARS = 3


def sims_name(day):
    return f"sims_{day.isoformat()}.pkl.gz"


def load_sims(day):
    try:
        b = gh_store.read_bytes(sims_name(day))
        return pickle.loads(gzip.decompress(b)) if b else {}
    except Exception:
        return {}


def save_sims(day, saved):
    slim = {}
    for lg, v in saved.items():
        games = []
        for g in v["games"]:
            g = dict(g)
            g["h"] = np.asarray(g["h"][:KEEP_DRAWS], dtype=np.int16)
            g["a"] = np.asarray(g["a"][:KEEP_DRAWS], dtype=np.int16)
            games.append(g)
        slim[lg] = dict(v, games=games)
    gh_store.write_bytes(sims_name(day), gzip.compress(pickle.dumps(slim), 6), f"sims for {day}")


def run_sims(day, leagues, saved=None, progress=None):
    """Sims any league in `leagues` not already in `saved`. Returns (saved, errors)."""
    saved = dict(saved or {})
    errors = {}
    todo = [lg for lg in leagues if lg not in saved]
    for i, lg in enumerate(todo):
        if progress:
            progress(i, len(todo), lg)
        try:
            games = ENGINES[lg].predict_day(day)
            for g in games:
                g["h"], g["a"] = np.asarray(g["h"]).astype(np.int16), np.asarray(g["a"]).astype(np.int16)
            saved[lg] = dict(games=games, at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"))
        except Exception as e:
            errors[lg] = f"{type(e).__name__}: {e}"[:300]
    if todo and any(lg in saved for lg in todo):
        try:
            save_sims(day, saved)
        except Exception as e:
            errors["save"] = f"couldn't save sims: {e}"[:300]
    return saved, errors


def get_odds(leagues, key, force=False):
    frames, info, errors = [], {}, {}
    for lg in leagues:
        try:
            events, at, left = odds_feed.fetch_league(lg, key, force=force)
            frames.append(odds_feed.offers_table(lg, events, ENGINES[lg].match_team))
            info[lg] = dict(at=at, left=left)
        except Exception as e:
            errors[lg] = str(e)
    offers = pd.concat(frames, ignore_index=True) if frames else odds_feed.offers_table("NFL", [], lambda x: None)
    return offers, info, errors


def log_app_picks(board, day):
    """Every 3★+ Best Bet goes into app_picks.csv once per day, so the Report Card can judge the model."""
    if board is None or board.empty:
        return 0
    have = tracker.load("app", fresh=True)
    seen = set(have[have.date.astype(str) == str(day)].bet) if len(have) else set()
    newp = picks.best_bets(board, n=10)
    newp = newp[(newp.stars >= APP_PICK_STARS) & ~newp.bet.isin(seen)]
    if newp.empty:
        return 0
    return tracker.add([tracker.make_single(r, day, "App pick") for _, r in newp.iterrows()], "app")


def clean_old_sims(keep_days=7):
    cutoff = dt.date.today() - dt.timedelta(days=keep_days)
    for n in gh_store.list_names():
        if n.startswith("sims_"):
            try:
                d = dt.date.fromisoformat(n[5:15])
            except ValueError:
                continue
            if d < cutoff:
                gh_store.delete(n)


def odds_key_from_env():
    return os.environ.get("ODDS_API_KEY", "")
