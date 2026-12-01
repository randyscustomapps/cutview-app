"""Check for update: download newer Cutview Python code from GitHub.

Only the cutview/ Python package is updated (into the update folder, see packaging/cutview_loader.py).
Nothing is sent anywhere; it only reads the repo. Settings live next to the update folder:
  update.json        {"repo": "owner/name", "branch": "main"}   (optional; defaults are used if missing)
  update_token.txt   optional; only needed if the repo is private (never put this in the repo)
The newest GitHub release is used if the repo has releases, otherwise the newest code on the branch.
No key is needed for the default public repo.
"""
from __future__ import annotations

import io
import json
import os
import py_compile
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

from . import __version__

DEFAULT_REPO = "randyscustomapps/cutview-app"     # public code-only update source; update.json wins
API = "https://api.github.com"
TIMEOUT = 25


def _loader():
    try:
        import cutview_loader  # frozen exe / Linux launcher
        return cutview_loader
    except Exception:  # noqa: BLE001
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "packaging"))
        try:
            import cutview_loader
            return cutview_loader
        except Exception:  # noqa: BLE001
            return None
        finally:
            sys.path.pop(0)


_L = _loader()


def update_root():
    if _L is not None:
        return _L.update_root()
    return os.environ.get("CUTVIEW_UPDATE_DIR") or os.path.join(os.path.expanduser("~"), ".local", "share", "Cutview")


def runtime():
    return getattr(_L, "RUNTIME", 1)


def parse_version(v):
    out = []
    for part in str(v).strip().lstrip("vV").split("."):
        m = re.match(r"\d+", part)
        out.append(int(m.group()) if m else 0)
    while len(out) < 3:
        out.append(0)
    return tuple(out[:3])


def newer(a, b):
    return parse_version(a) > parse_version(b)


def running_version():
    return __version__


def config():
    cfg = {"repo": DEFAULT_REPO, "branch": "main"}
    try:
        with open(os.path.join(update_root(), "update.json"), encoding="utf-8") as fh:
            cfg.update({k: v for k, v in json.load(fh).items() if isinstance(v, str)})
    except Exception:  # noqa: BLE001
        pass
    return cfg


def token():
    for p in (os.path.join(update_root(), "update_token.txt"),):
        try:
            with open(p, encoding="utf-8") as fh:
                t = fh.read().strip()
            if t:
                return t
        except OSError:
            pass
    return os.environ.get("CUTVIEW_UPDATE_TOKEN", "").strip()


class UpdateError(Exception):
    """A plain-words problem to show Randy."""


def _get(url, raw=False):
    req = urllib.request.Request(url, headers={"User-Agent": "Cutview-updater",
                                               "Accept": "application/vnd.github.raw" if raw
                                               else "application/vnd.github+json",
                                               "X-GitHub-Api-Version": "2022-11-28"})
    t = token()
    if t:
        req.add_header("Authorization", f"Bearer {t}")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            if t:
                raise UpdateError("GitHub said no. The update key (update_token.txt) is wrong or expired.") from e
            raise UpdateError("GitHub said no. Try again later.") from e
        if e.code == 404:
            raise FileNotFoundError(url) from e
        raise UpdateError(f"GitHub answered with error {e.code}.") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise UpdateError("No connection to GitHub. Check the internet and try again.") from e


def check():
    """Look at the repo. Returns dict(current, available, newer, needs_rebuild, zip_url, source)."""
    cfg = config()
    repo = cfg.get("repo", "").strip()
    if not repo:
        raise UpdateError("Updates are not set up on this computer yet (no GitHub repo named in update.json).")
    zip_url, src = None, None
    try:
        rel = json.loads(_get(f"{API}/repos/{repo}/releases/latest"))
        zip_url, src = rel.get("zipball_url"), f"release {rel.get('tag_name', '')}".strip()
        ref = rel.get("tag_name")
    except FileNotFoundError:
        ref = cfg.get("branch") or "main"
        zip_url, src = f"{API}/repos/{repo}/zipball/{ref}", f"branch {ref}"
    try:
        init = _get(f"{API}/repos/{repo}/contents/cutview/__init__.py?ref={ref}", raw=True).decode("utf-8", "replace")
    except FileNotFoundError as e:
        raise UpdateError(f"The repo {repo} has no Cutview code (cutview/__init__.py) yet.") from e
    avail, rt = meta_from_text(init)
    return dict(current=__version__, available=avail or "?", newer=bool(avail) and newer(avail, __version__),
                needs_rebuild=rt > runtime(), zip_url=zip_url, source=src, repo=repo)


def meta_from_text(txt):
    v = re.search(r"""^__version__\s*=\s*["']([^"']+)["']""", txt, re.M)
    r = re.search(r"""^__min_runtime__\s*=\s*(\d+)""", txt, re.M)
    return (v.group(1) if v else None), (int(r.group(1)) if r else 1)


def install_zip(data: bytes):
    """Unpack the cutview/ folder from a GitHub zip into the update folder. Checks it first: the version is there,
    every .py file compiles, and it does not need a rebuild. The old update is kept until the new one is in."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise UpdateError("The download was not a proper zip file. Try again.") from e
    names = zf.namelist()
    inits = [n for n in names if re.fullmatch(r"(?:[^/]+/)?cutview/__init__\.py", n)]
    if not inits:
        raise UpdateError("The download has no Cutview code in it.")
    prefix = inits[0][: -len("__init__.py")]                 # '<top>/cutview/' or 'cutview/'
    ver, rt = meta_from_text(zf.read(inits[0]).decode("utf-8", "replace"))
    if not ver:
        raise UpdateError("The download has no version number.")
    if rt > runtime():
        raise UpdateError(f"Version {ver} needs a full rebuild of Cutview (new Python parts). "
                          "Double-click build_windows.bat once instead.")
    root = update_root()
    os.makedirs(root, exist_ok=True)
    stage = tempfile.mkdtemp(prefix="app-new-", dir=root)
    try:
        pkg = os.path.join(stage, "cutview")
        for n in names:
            if not n.startswith(prefix) or n.endswith("/"):
                continue
            rel = n[len(prefix):]
            if "__pycache__" in rel or ".." in rel.split("/"):
                continue
            out = os.path.join(pkg, *rel.split("/"))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "wb") as fh:
                fh.write(zf.read(n))
        for dp, _, fs in os.walk(pkg):
            for f in fs:
                if f.endswith(".py"):
                    try:
                        py_compile.compile(os.path.join(dp, f), doraise=True)
                    except py_compile.PyCompileError as e:
                        raise UpdateError(f"Version {ver} has a broken file ({f}); not installed.") from e
        dest = os.path.join(root, "app")
        old = os.path.join(root, "app-old")
        shutil.rmtree(old, ignore_errors=True)
        if os.path.exists(dest):
            os.replace(dest, old)
        os.replace(stage, dest)
        shutil.rmtree(old, ignore_errors=True)
        try:
            os.remove(os.path.join(root, "update_failed.txt"))
        except OSError:
            pass
        return ver
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def download_and_install(info):
    return install_zip(_get(info["zip_url"]))


def remove_update():
    """Go back to the built-in code (deletes the downloaded update folder)."""
    shutil.rmtree(os.path.join(update_root(), "app"), ignore_errors=True)


def restart_command():
    """Program and arguments that start Cutview again the same way it was started."""
    if getattr(sys, "frozen", False):
        return sys.executable, sys.argv[1:]
    args = list(getattr(sys, "orig_argv", [sys.executable] + sys.argv))[1:]
    return sys.executable, args
