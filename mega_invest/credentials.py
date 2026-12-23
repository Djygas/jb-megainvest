# -*- coding: utf-8 -*-
"""Хранение секретов JB MegaInvest в Windows Credential Manager.

API-ключ LLM никогда не записывается в settings.json, историю, отчёты или
логи: он сохраняется только как Generic Credential в Windows Credential
Manager (через advapi32: CredWriteW/CredReadW/CredDeleteW). В настройках
хранится только имя credential-записи.
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

CRED_TYPE_GENERIC = 1
CRED_PERSIST_LOCAL_MACHINE = 2
ERROR_NOT_FOUND = 1168
DEFAULT_CREDENTIAL_NAME = "jb_megainvest_llm_api_key"


class CredentialError(RuntimeError):
    """Ошибка доступа к Windows Credential Manager."""


if sys.platform == "win32":  # pragma: no cover - платформенная ветка
    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class _CREDENTIALW(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", _FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.POINTER(ctypes.c_byte)),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _advapi32.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIALW), wintypes.DWORD]
    _advapi32.CredWriteW.restype = wintypes.BOOL
    _advapi32.CredReadW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.POINTER(_CREDENTIALW)),
    ]
    _advapi32.CredReadW.restype = wintypes.BOOL
    _advapi32.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    _advapi32.CredDeleteW.restype = wintypes.BOOL
    _advapi32.CredFree.argtypes = [ctypes.c_void_p]
    _advapi32.CredFree.restype = None


class CredentialStore:
    """Обёртка над Generic Credential Windows Credential Manager."""

    def __init__(self, target_name: str = DEFAULT_CREDENTIAL_NAME) -> None:
        name = (target_name or DEFAULT_CREDENTIAL_NAME).strip()
        if not name:
            name = DEFAULT_CREDENTIAL_NAME
        self.target_name = name

    @property
    def available(self) -> bool:
        return sys.platform == "win32"

    def _require_windows(self) -> None:
        if sys.platform != "win32":
            raise CredentialError("Windows Credential Manager доступен только в Windows")

    def get(self) -> str | None:
        """Возвращает сохранённый секрет или None, если записи нет."""
        self._require_windows()
        ptr = ctypes.POINTER(_CREDENTIALW)()
        ok = _advapi32.CredReadW(self.target_name, CRED_TYPE_GENERIC, 0, ctypes.byref(ptr))
        if not ok:
            err = ctypes.get_last_error()
            if err == ERROR_NOT_FOUND:
                return None
            raise CredentialError(f"Не удалось прочитать секрет из Credential Manager (код {err})")
        try:
            cred = ptr.contents
            size = int(cred.CredentialBlobSize)
            if size <= 0 or not cred.CredentialBlob:
                return None
            raw = ctypes.string_at(cred.CredentialBlob, size)
            try:
                text = raw.decode("utf-16-le")
            except UnicodeDecodeError:
                text = raw.decode("utf-8", errors="replace")
            return text.rstrip("\x00").strip() or None
        finally:
            _advapi32.CredFree(ptr)

    def set(self, secret: str) -> None:
        """Сохраняет секрет (перезаписывает существующую запись)."""
        self._require_windows()
        text = (secret or "").strip()
        if not text:
            raise CredentialError("Пустой секрет нельзя сохранить")
        blob = text.encode("utf-16-le")
        buf = ctypes.create_string_buffer(blob, len(blob))
        credentials = _CREDENTIALW()
        ctypes.memset(ctypes.byref(credentials), 0, ctypes.sizeof(credentials))
        credentials.Type = CRED_TYPE_GENERIC
        credentials.TargetName = self.target_name
        credentials.Comment = "JB MegaInvest: API-ключ LLM (хранится только в Credential Manager)"
        credentials.UserName = "jb_megainvest"
        credentials.CredentialBlobSize = len(blob)
        credentials.CredentialBlob = ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte))
        credentials.Persist = CRED_PERSIST_LOCAL_MACHINE
        ok = _advapi32.CredWriteW(ctypes.byref(credentials), 0)
        if not ok:
            err = ctypes.get_last_error()
            raise CredentialError(f"Не удалось сохранить секрет в Credential Manager (код {err})")

    def delete(self) -> bool:
        """Удаляет запись; возвращает True, если запись существовала."""
        self._require_windows()
        ok = _advapi32.CredDeleteW(self.target_name, CRED_TYPE_GENERIC, 0)
        if ok:
            return True
        err = ctypes.get_last_error()
        if err == ERROR_NOT_FOUND:
            return False
        raise CredentialError(f"Не удалось удалить секрет из Credential Manager (код {err})")

    def has(self) -> bool:
        try:
            return bool(self.get())
        except CredentialError:
            return False
