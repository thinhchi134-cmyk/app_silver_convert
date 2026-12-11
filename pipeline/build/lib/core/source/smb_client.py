"""Mở nguồn UNC bằng phiên xác thực Windows hiện tại."""

import ctypes
from ctypes import wintypes
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess


def share_parts(value):
    path = PureWindowsPath(value)
    parts = path.drive.lstrip("\\").split("\\")
    if (not path.drive.startswith("\\\\") or len(parts) != 2
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", parts[0])
            or not parts[1] or parts[1] in {".", ".."} or ".." in path.parts):
        raise ValueError(r"Nhập đường dẫn dạng \\máy-chủ\share\thư-mục.")
    return parts[0], path.drive


def ping_share(value):
    host, _ = share_parts(value)
    result = subprocess.run(
        ["ping", "-n", "1", "-w", "1500", host], timeout=6,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return result.returncode == 0


def connect_share(value, username="", password=""):
    _, share = share_parts(value)
    if password and not username:
        raise ValueError("Nhập tài khoản nếu dùng mật khẩu SMB.")
    if username:
        class NetworkResource(ctypes.Structure):
            _fields_ = [
                ("scope", wintypes.DWORD), ("type", wintypes.DWORD),
                ("display_type", wintypes.DWORD), ("usage", wintypes.DWORD),
                ("local_name", wintypes.LPWSTR), ("remote_name", wintypes.LPWSTR),
                ("comment", wintypes.LPWSTR), ("provider", wintypes.LPWSTR),
            ]

        resource = NetworkResource(type=1, remote_name=share)
        connect = ctypes.WinDLL("mpr").WNetAddConnection2W
        connect.argtypes = (ctypes.POINTER(NetworkResource), wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        connect.restype = wintypes.DWORD
        code = connect(ctypes.byref(resource), password, username, 4)
        if code == 1219:
            raise ValueError(
                "Windows đang kết nối máy chủ bằng tài khoản khác (1219). "
                "Mở Silver bằng run_silver_smb.cmd với tài khoản riêng, rồi để trống ô đăng nhập trong app."
            )
        if code:
            raise ctypes.WinError(code)
    with os.scandir(value) as entries:
        next(entries, None)


def resolve_share(path):
    share = Path(path).resolve(strict=True)
    if not share.is_dir():
        raise ValueError(f"Nguồn SMB phải là thư mục truy cập được: {share}")
    return share
