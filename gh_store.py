"""
Where the Bet Board keeps its files.

- On Streamlit Cloud / the daily robot (GH_TOKEN and GH_REPO set): files live on a separate
  branch called "betboard-data" in your GitHub repo, so they survive restarts and are shared
  between your phone, your PC and the robot. Same idea as your NFL app's data branch.
- On your PC with no token: files live in the local data folder, like before.
"""
import base64
import os
import time
from pathlib import Path

import requests

BRANCH = "betboard-data"
LOCAL = Path(__file__).resolve().parent / "data"
_CACHE = {}            # name -> (time, bytes or None, sha)
CACHE_SECONDS = 20


def _secret(name):
    v = os.environ.get(name)
    if v:
        return v
    try:
        import streamlit as st
        v = st.secrets.get(name)
        return str(v) if v else None
    except Exception:
        return None


def config():
    tok, repo = _secret("GH_TOKEN"), _secret("GH_REPO")
    return (tok, repo.strip().strip("/")) if tok and repo else None


def mode():
    return "github" if config() else "local"


def _gh(method, path, **kw):
    tok, repo = config()
    headers = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28"}
    headers.update(kw.pop("headers", {}))
    return requests.request(method, f"https://api.github.com/repos/{repo}{path}", headers=headers, timeout=30, **kw)


_branch_ok = False


def _ensure_branch():
    global _branch_ok
    if _branch_ok:
        return
    r = _gh("GET", f"/git/ref/heads/{BRANCH}")
    if r.status_code == 200:
        _branch_ok = True
        return
    info = _gh("GET", "")
    if info.status_code == 404:
        raise RuntimeError("GitHub can't find the repo in GH_REPO (should look like yourname/betting_sim), "
                           "or the token can't see it.")
    if info.status_code == 401:
        raise RuntimeError("GitHub rejected GH_TOKEN (expired or mistyped).")
    info.raise_for_status()
    base = info.json().get("default_branch", "main")
    sha = _gh("GET", f"/git/ref/heads/{base}").json()["object"]["sha"]
    r = _gh("POST", "/git/refs", json={"ref": f"refs/heads/{BRANCH}", "sha": sha})
    if r.status_code not in (200, 201, 422):          # 422 = someone else just made it
        if r.status_code == 403:
            raise RuntimeError("GH_TOKEN isn't allowed to write to the repo. Give it Contents: Read and write.")
        r.raise_for_status()
    _branch_ok = True


def _sha(name):
    r = _gh("GET", f"/contents/{name}", params={"ref": BRANCH})
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json().get("sha")


def read_bytes(name, fresh=False):
    """File contents (bytes) or None if it doesn't exist yet."""
    if not config():
        p = LOCAL / name
        return p.read_bytes() if p.exists() else None
    hit = _CACHE.get(name)
    if hit and not fresh and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    _ensure_branch()
    r = _gh("GET", f"/contents/{name}", params={"ref": BRANCH}, headers={"Accept": "application/vnd.github.raw+json"})
    if r.status_code == 404:
        _CACHE[name] = (time.time(), None, None)
        return None
    r.raise_for_status()
    _CACHE[name] = (time.time(), r.content, None)
    return r.content


def write_bytes(name, data, msg=None):
    if not config():
        LOCAL.mkdir(exist_ok=True)
        (LOCAL / name).write_bytes(data)
        return
    _ensure_branch()
    body = {"message": msg or f"update {name}", "branch": BRANCH, "content": base64.b64encode(data).decode("ascii")}
    for attempt in range(4):
        sha = _sha(name)
        if sha:
            body["sha"] = sha
        else:
            body.pop("sha", None)
        r = _gh("PUT", f"/contents/{name}", json=body)
        if r.status_code in (200, 201):
            _CACHE[name] = (time.time(), data, None)
            return
        if r.status_code in (409, 422) and attempt < 3:   # file changed underneath us: try again
            time.sleep(1 + attempt)
            continue
        if r.status_code == 403:
            raise RuntimeError("GH_TOKEN isn't allowed to write to the repo. Give it Contents: Read and write.")
        r.raise_for_status()


def read_text(name, fresh=False):
    b = read_bytes(name, fresh=fresh)
    return None if b is None else b.decode("utf-8")


def write_text(name, text, msg=None):
    write_bytes(name, text.encode("utf-8"), msg)


def delete(name):
    if not config():
        (LOCAL / name).unlink(missing_ok=True)
        return
    sha = _sha(name)
    if sha:
        _gh("DELETE", f"/contents/{name}", json={"message": f"remove {name}", "sha": sha, "branch": BRANCH})
    _CACHE.pop(name, None)


def list_names():
    if not config():
        return [p.name for p in LOCAL.glob("*")] if LOCAL.exists() else []
    _ensure_branch()
    r = _gh("GET", "/contents/", params={"ref": BRANCH})
    if r.status_code == 404:
        return []
    r.raise_for_status()
    return [x["name"] for x in r.json() if x.get("type") == "file"]


def status_line():
    if not config():
        return "💾 Saving to this computer's data folder."
    try:
        _ensure_branch()
        return f"☁️ Saving to GitHub ({config()[1]}, branch {BRANCH}) — bets survive restarts and sync to every device."
    except Exception as e:
        return f"⚠️ GitHub saving isn't working: {e}"


class Conflict(Exception):
    pass


def update_text(name, fn, msg=None, tries=5):
    """Safe read-change-write for small files (the bet logs): fn(old_text or None) -> new_text.
    If the robot and the app save at the same moment, it re-reads and re-applies instead of
    overwriting the other's change."""
    if not config():
        p = LOCAL / name
        old = p.read_text(encoding="utf-8") if p.exists() else None
        new = fn(old)
        if new is not None:
            LOCAL.mkdir(exist_ok=True)
            p.write_text(new, encoding="utf-8")
        return new
    _ensure_branch()
    for attempt in range(tries):
        r = _gh("GET", f"/contents/{name}", params={"ref": BRANCH})
        if r.status_code == 404:
            old, sha = None, None
        else:
            r.raise_for_status()
            j = r.json()
            sha = j["sha"]
            old = base64.b64decode(j.get("content") or "").decode("utf-8") if j.get("content") else \
                _gh("GET", f"/contents/{name}", params={"ref": BRANCH},
                    headers={"Accept": "application/vnd.github.raw+json"}).text
        new = fn(old)
        if new is None or new == old:
            return old
        body = {"message": msg or f"update {name}", "branch": BRANCH,
                "content": base64.b64encode(new.encode("utf-8")).decode("ascii")}
        if sha:
            body["sha"] = sha
        w = _gh("PUT", f"/contents/{name}", json=body)
        if w.status_code in (200, 201):
            _CACHE[name] = (time.time(), new.encode("utf-8"), None)
            return new
        if w.status_code in (409, 422):
            time.sleep(1 + attempt)
            continue
        if w.status_code == 403:
            raise RuntimeError("GH_TOKEN isn't allowed to write to the repo. Give it Contents: Read and write.")
        w.raise_for_status()
    raise Conflict(f"Couldn't save {name} after {tries} tries — try again in a minute.")
