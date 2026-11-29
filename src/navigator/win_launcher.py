"""Windows GUI launcher utilities for ForeverNavigator.

Handles three Windows-specific startup hygiene issues so ForeverNavigator opens
like a normal desktop application with no stray terminal window:

1. **Venv `pythonw.exe` repair**: `uv venv` on Windows can populate
   `.venv\\Scripts\\pythonw.exe` with a Console-subsystem (CUI, subsystem=3)
   trampoline that launches `python.exe` and keeps a terminal window open for
   the entire lifetime of the app. `repair_venv_pythonw()` detects that and
   replaces it with CPython's genuine GUI-subsystem (subsystem=2) venv launcher
   from `<base_prefix>\\Lib\\venv\\scripts\\nt\\pythonw.exe`.
2. **Safe console detachment**: If ForeverNavigator is still launched with a
   dedicated console window (no interactive shell attached), `detach_own_console()`
   detaches and closes that console while leaving existing user terminals intact.
3. **Desktop/folder shortcut & icon**: Generates a crisp compass `.ico` icon
   and a `ForeverNavigator.lnk` Windows shortcut that launches
   `.venv\\Scripts\\pythonw.exe -m src.ui.app` directly (zero terminal flash).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

PE_SUBSYSTEM_WINDOWS_GUI = 2
PE_SUBSYSTEM_WINDOWS_CUI = 3

_PYTHON_EXES = frozenset({"python.exe", "pythonw.exe"})


def get_pe_subsystem(exe_path: Path) -> Optional[int]:
    """Return the Windows PE Optional Header Subsystem value (2=GUI, 3=CUI), or None."""
    try:
        with open(exe_path, "rb") as f:
            dos = f.read(64)
            if len(dos) < 64 or dos[:2] != b"MZ":
                return None
            pe_offset = struct.unpack_from("<I", dos, 0x3C)[0]
            f.seek(pe_offset)
            pe_hdr = f.read(4 + 20 + 70)
            if len(pe_hdr) < 94 or pe_hdr[:4] != b"PE\x00\x00":
                return None
            magic = struct.unpack_from("<H", pe_hdr, 24)[0]
            # 0x10B = PE32, 0x20B = PE32+; Subsystem is at offset +68 in both optional headers
            if magic not in (0x10B, 0x20B):
                return None
            return int(struct.unpack_from("<H", pe_hdr, 24 + 68)[0])
    except OSError:
        return None


def _read_pyvenv_home(venv_dir: Path) -> Optional[Path]:
    """Read the `home = ...` directory from `<venv_dir>/pyvenv.cfg`."""
    cfg = venv_dir / "pyvenv.cfg"
    if not cfg.is_file():
        return None
    try:
        for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            key, sep, val = line.partition("=")
            if sep and key.strip().lower() == "home":
                home = Path(val.strip())
                if home.is_dir():
                    return home
    except OSError:
        return None
    return None


def repair_venv_pythonw(venv_dir: Path, base_prefix: Optional[Path] = None) -> bool:
    """Replace a CUI `.venv\\Scripts\\pythonw.exe` shim with CPython's true GUI launcher.

    Returns True if `.venv\\Scripts\\pythonw.exe` was repaired, False if already
    GUI-subsystem or if no genuine GUI launcher could be found.
    """
    if os.name != "nt":
        return False

    scripts_dir = venv_dir / "Scripts"
    target = scripts_dir / "pythonw.exe"
    if target.is_file() and get_pe_subsystem(target) == PE_SUBSYSTEM_WINDOWS_GUI:
        return False

    candidates: list[Path] = []
    if base_prefix is not None:
        candidates.append(Path(base_prefix))
    cfg_home = _read_pyvenv_home(venv_dir)
    if cfg_home is not None and cfg_home not in candidates:
        candidates.append(cfg_home)
    sys_base = Path(sys.base_prefix)
    if sys_base not in candidates:
        candidates.append(sys_base)

    src_launcher: Optional[Path] = None
    for home in candidates:
        base_pythonw = home / "pythonw.exe"
        venv_launcher = home / "Lib" / "venv" / "scripts" / "nt" / "pythonw.exe"
        if (
            base_pythonw.is_file()
            and get_pe_subsystem(base_pythonw) == PE_SUBSYSTEM_WINDOWS_GUI
            and venv_launcher.is_file()
            and get_pe_subsystem(venv_launcher) == PE_SUBSYSTEM_WINDOWS_GUI
        ):
            src_launcher = venv_launcher
            break

    if src_launcher is None:
        return False

    scripts_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = scripts_dir / f".pythonw_repair_{os.getpid()}.tmp"
    try:
        shutil.copy2(src_launcher, tmp_path)
        os.replace(tmp_path, target)
        return get_pe_subsystem(target) == PE_SUBSYSTEM_WINDOWS_GUI
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _query_process_exe_name(pid: int) -> Optional[str]:
    """Return lowercase executable basename for `pid` on Windows, or None."""
    if os.name != "nt" or pid <= 0:
        return None
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return None
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = ctypes.c_uint32(len(buf))
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return None
        return Path(buf.value).name.lower()
    finally:
        kernel32.CloseHandle(handle)


def _console_is_python_only(pids: Sequence[int]) -> bool:
    """Return True iff every PID attached to the console is a Python executable."""
    if not pids:
        return False
    for pid in pids:
        exe = _query_process_exe_name(int(pid))
        if exe is None or exe not in _PYTHON_EXES:
            return False
    return True


def detach_own_console() -> bool:
    """Close a dedicated Windows console window created solely for this Python process.

    If the app was started from an existing terminal (PowerShell, cmd, Windows
    Terminal, IDE terminal, etc.), that shell is attached to the console process
    list so this function leaves the terminal untouched and returns False.
    """
    if os.name != "nt":
        return False
    if os.environ.get("FN_KEEP_CONSOLE", "").strip() in ("1", "true", "yes"):
        return False

    kernel32 = ctypes.windll.kernel32
    if not kernel32.GetConsoleWindow():
        return False

    buf_len = 64
    arr_type = ctypes.c_uint32 * buf_len
    pids = arr_type()
    count = int(kernel32.GetConsoleProcessList(pids, buf_len))
    if count <= 0 or count > buf_len:
        return False

    attached = [int(pids[i]) for i in range(count)]
    if not _console_is_python_only(attached):
        return False

    if not kernel32.FreeConsole():
        return False
    return True


def set_windows_app_id(app_id: str = "ForeverNavigator.App") -> None:
    """Assign an explicit Windows AppUserModelID so the taskbar uses our own icon/group."""
    if os.name != "nt":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(str(app_id))
    except Exception:
        pass


def ensure_app_icon(icon_path: Path) -> Optional[Path]:
    """Create a crisp dark-tactical compass `.ico` if missing and return its path."""
    if icon_path.is_file() and icon_path.stat().st_size > 0:
        return icon_path
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Dark rounded-circle badge with gold tactical compass ring
    pad = 12
    draw.ellipse(
        [pad, pad, size - pad, size - pad],
        fill=(13, 17, 23, 255),
        outline=(240, 180, 41, 255),
        width=14,
    )
    inner = 38
    draw.ellipse(
        [inner, inner, size - inner, size - inner],
        fill=(22, 27, 34, 255),
        outline=(88, 166, 255, 220),
        width=5,
    )

    cx = cy = size // 2
    # Cardinal ticks
    for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        draw.line(
            [cx + dx * 66, cy + dy * 66, cx + dx * 82, cy + dy * 82],
            fill=(139, 148, 158, 255),
            width=6,
        )

    # North-east gold needle and south-west steel tail (classic navigator arrow)
    north_poly = [(cx, cy - 68), (cx + 22, cy), (cx, cy - 12), (cx - 22, cy)]
    south_poly = [(cx, cy + 64), (cx + 18, cy), (cx, cy + 10), (cx - 18, cy)]
    draw.polygon(south_poly, fill=(88, 166, 255, 255))
    draw.polygon(north_poly, fill=(240, 180, 41, 255))
    draw.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=(240, 246, 252, 255))

    icon_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(
        icon_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return icon_path


def create_windows_shortcut(
    project_dir: Path,
    shortcut_path: Optional[Path] = None,
    icon_path: Optional[Path] = None,
) -> Optional[Path]:
    """Create a direct GUI `ForeverNavigator.lnk` shortcut pointing to `.venv\\Scripts\\pythonw.exe`."""
    if os.name != "nt":
        return None

    project_dir = project_dir.resolve()
    pythonw = project_dir / ".venv" / "Scripts" / "pythonw.exe"
    if not pythonw.is_file():
        return None

    lnk = (shortcut_path or (project_dir / "ForeverNavigator.lnk")).resolve()
    ico = icon_path if (icon_path is not None and icon_path.is_file()) else None

    def _ps_escape(val: str) -> str:
        return val.replace("'", "''")

    lines = [
        "$ws = New-Object -ComObject WScript.Shell",
        f"$sc = $ws.CreateShortcut('{_ps_escape(str(lnk))}')",
        f"$sc.TargetPath = '{_ps_escape(str(pythonw))}'",
        "$sc.Arguments = '-m src.ui.app'",
        f"$sc.WorkingDirectory = '{_ps_escape(str(project_dir))}'",
        "$sc.Description = 'ForeverNavigator — Live 2D/3D Map Navigator'",
    ]
    if ico is not None:
        lines.append(f"$sc.IconLocation = '{_ps_escape(str(ico.resolve()))},0'")
    lines.append("$sc.Save()")

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    res = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", "; ".join(lines)],
        capture_output=True,
        text=True,
        creationflags=creationflags,
        check=False,
    )
    if res.returncode != 0 or not lnk.is_file():
        return None
    return lnk


def setup_windows_launcher(project_dir: Path) -> dict[str, object]:
    """Repair `.venv\\Scripts\\pythonw.exe`, ensure app icon, and create `ForeverNavigator.lnk`."""
    project_dir = project_dir.resolve()
    venv_dir = project_dir / ".venv"
    repaired = repair_venv_pythonw(venv_dir)
    icon_path = ensure_app_icon(project_dir / "src" / "ui" / "forever_navigator.ico")
    shortcut = create_windows_shortcut(project_dir, icon_path=icon_path)
    return {
        "repaired_pythonw": repaired,
        "pythonw_subsystem": get_pe_subsystem(venv_dir / "Scripts" / "pythonw.exe"),
        "icon_path": str(icon_path) if icon_path else None,
        "shortcut_path": str(shortcut) if shortcut else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ForeverNavigator Windows GUI launcher setup")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing .venv",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Repair .venv pythonw.exe, generate icon, and create ForeverNavigator.lnk",
    )
    args = parser.parse_args(argv)
    if args.setup:
        info = setup_windows_launcher(args.project_dir)
        subsys = info["pythonw_subsystem"]
        if subsys == PE_SUBSYSTEM_WINDOWS_GUI:
            return 0
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
