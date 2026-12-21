"""The X display AI2-THOR 2.1.0 renders to.

AI2-THOR 2.1.0 is a Unity player for Linux that needs an X server with the GLX extension (it has no headless or
CloudRendering mode). Upstream starts an Xorg on a GPU as root. The paper's runs used an Xvfb instead: a virtual
framebuffer whose OpenGL is Mesa's software renderer (llvmpipe), so that neither root nor a GPU is needed:

    Xvfb :<n> -screen 0 1024x768x24 +extension GLX +render -noreset

`started(...)` is a context manager that starts such an Xvfb on a free display number and stops it afterwards, or, if
a display number is given, uses that X server as it is. Standard library only (runs in the main environment).

    python display.py --check        start an Xvfb, report its display number, stop it
"""
import contextlib
import os
import shutil
import subprocess
import sys
import time


def find_xvfb(configured=None, data=None):
    """The Xvfb binary: the configured one, else the one setup unpacked under <data>/xvfb, else the one on PATH."""
    cands = [configured, os.path.join(data, "xvfb", "usr", "bin", "Xvfb") if data else None, shutil.which("Xvfb")]
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise SystemExit("no Xvfb found. Install the system package (Debian/Ubuntu: xvfb), or rerun scripts/setup/ebalfred.sh "
                     "(it unpacks the Ubuntu package without root), or set display.number in configs/ebalfred.yaml to "
                     "an X server that is already running. See docs/benchmarks/ebalfred.md.")


def free_display(first=90, last=199):
    for n in range(first, last + 1):
        if not os.path.exists(f"/tmp/.X11-unix/X{n}") and not os.path.exists(f"/tmp/.X{n}-lock"):
            return n
    raise SystemExit(f"no free X display number between {first} and {last}")


@contextlib.contextmanager
def started(number="auto", xvfb=None, data=None, screen="1024x768x24", log=None):
    """Yields the display number (a string). number='auto': an Xvfb of our own, stopped on exit."""
    if str(number) != "auto":
        if not os.path.exists(f"/tmp/.X11-unix/X{number}"):
            raise SystemExit(f"display.number is {number}, but no X server is running on :{number}")
        yield str(number)
        return
    binary = find_xvfb(xvfb, data)
    proc = None
    for _ in range(5):  # another process may take the number between the check and the start
        n = free_display()
        out = open(log, "a") if log else subprocess.DEVNULL
        proc = subprocess.Popen([binary, f":{n}", "-screen", "0", screen, "+extension", "GLX", "+render", "-noreset"],
                                stdout=out, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 15 and proc.poll() is None and not os.path.exists(f"/tmp/.X11-unix/X{n}"):
            time.sleep(0.2)
        if proc.poll() is None and os.path.exists(f"/tmp/.X11-unix/X{n}"):
            break
        proc.kill()
        proc = None
    if proc is None:
        raise SystemExit(f"{binary} did not start" + (f"; see {log}" if log else ""))
    print(f"Xvfb on display :{n} (software rendering)", flush=True)
    try:
        yield str(n)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        with started(data=sys.argv[2] if len(sys.argv) > 2 else None) as n:
            print("ok: X display", n)
    else:
        raise SystemExit(__doc__)
