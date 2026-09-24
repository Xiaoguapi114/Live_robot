# -*- coding: utf-8 -*-
"""Store DeepSeek API keys outside the project in the OS credential store."""

from __future__ import annotations


SERVICE_NAME = "LiveRobot:DeepSeek"


class CredentialStoreError(RuntimeError):
    """Raised when the operating-system credential store is unavailable."""


def _keyring_module():
    try:
        import keyring
    except ImportError as exc:
        raise CredentialStoreError(
            "缺少 keyring 依赖，请先更新环境：conda env update -n live-robot-asr -f environment.yml"
        ) from exc
    return keyring


def get_api_key(profile_name: str) -> str:
    name = str(profile_name or "").strip()
    if not name:
        return ""
    try:
        return _keyring_module().get_password(SERVICE_NAME, name) or ""
    except Exception as exc:
        raise CredentialStoreError("无法读取 Windows 凭据管理器中的 API Key。") from exc


def set_api_key(profile_name: str, api_key: str) -> None:
    name = str(profile_name or "").strip()
    secret = str(api_key or "").strip()
    if not name:
        raise ValueError("Key 名称不能为空。")
    if not secret:
        raise ValueError("API Key 不能为空。")
    try:
        keyring = _keyring_module()
        keyring.set_password(SERVICE_NAME, name, secret)
        if keyring.get_password(SERVICE_NAME, name) != secret:
            raise CredentialStoreError("API Key 写入后无法验证。")
    except CredentialStoreError:
        raise
    except Exception as exc:
        raise CredentialStoreError("无法将 API Key 写入 Windows 凭据管理器。") from exc


def delete_api_key(profile_name: str) -> bool:
    name = str(profile_name or "").strip()
    if not name:
        return False
    try:
        keyring = _keyring_module()
        if not keyring.get_password(SERVICE_NAME, name):
            return False
        keyring.delete_password(SERVICE_NAME, name)
        return True
    except Exception as exc:
        raise CredentialStoreError("无法删除 Windows 凭据管理器中的 API Key。") from exc
