"""
dbnn_browser.py - open a page (an HTML file or a URL) in a new tab of the browser that is already running.

Python's webbrowser.open() often starts the browser program again ("firefox page.html"). If a browser is
already open (another profile, a snap or flatpak build, started from another environment) that second start
fails with "Firefox is already running" or does nothing. open_in_browser() instead asks for a new tab, trying
in turn:

  Linux    $BROWSER if set; xdg-open / gio open (the desktop's own way, which hands the page to the running
           default browser); firefox --new-tab, then chrome/chromium/brave/edge (which reuse a running window);
           webbrowser.open_new_tab
  macOS    open (reuses the running browser); webbrowser.open_new_tab
  Windows  os.startfile; webbrowser.open_new_tab

A try counts as failed when the program is missing or exits with an error within a few seconds. The tries run
in a background thread, so a window calling this never freezes; if every one fails the page's address is
printed so it can be opened by hand.

    from dbnn_browser import open_in_browser
    open_in_browser("visualizations/run/dashboard.html")
"""
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

__version__ = "2027.01.01.1"

_LINUX_TRIES = (
    ["xdg-open"], ["gio", "open"],
    ["firefox", "--new-tab"], ["google-chrome"], ["google-chrome-stable"], ["chromium"], ["chromium-browser"],
    ["brave-browser"], ["microsoft-edge"],
)


def page_url(target):
    """file:// address for a local path, the string itself for an http(s) or file URL."""
    t = str(target)
    if t.startswith(("http://", "https://", "file://")):
        return t
    return Path(os.path.abspath(t)).as_uri()


def _run(cmd, url, wait=4.0):
    """True if cmd accepted the page: it exited with status 0, or is still running (a browser it started)."""
    if shutil.which(cmd[0]) is None:
        return False
    try:
        p = subprocess.Popen(cmd + [url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return False
    try:
        return p.wait(timeout=wait) == 0
    except subprocess.TimeoutExpired:
        return True                          # a browser that stays open: it took the page


def _open_now(url):
    if sys.platform.startswith("win"):
        try:
            os.startfile(url)                # the default browser; a running one opens a tab
            return True
        except Exception:
            pass
    elif sys.platform == "darwin":
        if _run(["open"], url):
            return True
    else:
        if os.environ.get("BROWSER"):
            import webbrowser
            try:
                if webbrowser.open_new_tab(url):
                    return True
            except Exception:
                pass
        headless = not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if not headless:
            for cmd in _LINUX_TRIES:
                if _run(list(cmd), url):
                    return True
    import webbrowser
    try:
        return bool(webbrowser.open_new_tab(url))
    except Exception:
        return False


def open_in_browser(target, background=True, quiet=False):
    """Open a page in a new tab of the running browser (see the module text). Returns at once when
    background is True (the default); with background=False, returns whether it opened."""
    url = page_url(target)

    def go():
        ok = _open_now(url)
        if not ok and not quiet:
            print(f"🌐 Could not open a browser tab; open this page by hand: {url}")
        return ok

    if background:
        threading.Thread(target=go, daemon=True).start()
        return None
    return go()


if __name__ == "__main__":
    for a in sys.argv[1:]:
        print("opened" if open_in_browser(a, background=False) else "not opened", a)
