import json

import pytest

import web_bot.bot as bot_module


@pytest.fixture
def isolated_config(monkeypatch, tmp_path):
    path = tmp_path / "live_robot_config.json"
    monkeypatch.setattr(bot_module, "_config_path", lambda: str(path))
    return path


@pytest.fixture
def fake_credential_store(monkeypatch):
    secrets = {}
    monkeypatch.setattr(
        bot_module.credential_store,
        "get_api_key",
        lambda name: secrets.get(name, ""),
    )
    monkeypatch.setattr(
        bot_module.credential_store,
        "set_api_key",
        lambda name, key: secrets.__setitem__(name, key),
    )
    monkeypatch.setattr(
        bot_module.credential_store,
        "delete_api_key",
        lambda name: secrets.pop(name, None) is not None,
    )
    return secrets


def test_save_config_never_writes_api_key(isolated_config):
    bot_module.save_config_dict(
        {
            "api_key_profiles": [{"name": "primary", "key": "secret-value"}],
            "active_api_key_profile": "primary",
            "deepseek_api_key": "legacy-secret",
        }
    )

    saved = json.loads(isolated_config.read_text(encoding="utf-8"))

    assert saved["api_key_profiles"] == [{"name": "primary"}]
    assert "deepseek_api_key" not in saved
    assert "secret-value" not in isolated_config.read_text(encoding="utf-8")
    assert "legacy-secret" not in isolated_config.read_text(encoding="utf-8")


def test_legacy_keys_are_migrated_before_plaintext_is_removed(
    isolated_config, fake_credential_store
):
    isolated_config.write_text(
        json.dumps(
            {
                "api_key_profiles": [
                    {"name": "primary", "key": "profile-secret"}
                ],
                "active_api_key_profile": "primary",
                "deepseek_api_key": "profile-secret",
            }
        ),
        encoding="utf-8",
    )

    config = bot_module.get_config_dict()

    assert fake_credential_store == {"primary": "profile-secret"}
    assert config["api_key_profiles"] == [{"name": "primary"}]
    assert "deepseek_api_key" not in config
    saved_text = isolated_config.read_text(encoding="utf-8")
    assert "profile-secret" not in saved_text


def test_failed_legacy_migration_keeps_original_config(
    isolated_config, monkeypatch
):
    original = {
        "api_key_profiles": [{"name": "primary", "key": "keep-this-secret"}],
        "active_api_key_profile": "primary",
    }
    isolated_config.write_text(json.dumps(original), encoding="utf-8")
    monkeypatch.setattr(bot_module.credential_store, "get_api_key", lambda _name: "")

    def fail_write(_name, _key):
        raise RuntimeError("credential store unavailable")

    monkeypatch.setattr(bot_module.credential_store, "set_api_key", fail_write)
    monkeypatch.setattr(
        bot_module.credential_store, "delete_api_key", lambda _name: False
    )

    with pytest.raises(RuntimeError, match="credential store unavailable"):
        bot_module.get_config_dict()

    assert json.loads(isolated_config.read_text(encoding="utf-8")) == original


def test_public_config_only_reports_credential_status(
    isolated_config, fake_credential_store
):
    isolated_config.write_text(
        json.dumps(
            {
                "api_key_profiles": [{"name": "primary"}],
                "active_api_key_profile": "primary",
            }
        ),
        encoding="utf-8",
    )
    fake_credential_store["primary"] = "hidden-secret"

    public = bot_module.get_public_config_dict()

    assert public["api_key_profiles"] == [
        {"name": "primary", "configured": True}
    ]
    assert "hidden-secret" not in json.dumps(public)


def test_profile_save_and_delete_keep_secret_out_of_config(
    isolated_config, fake_credential_store
):
    isolated_config.write_text("{}", encoding="utf-8")

    saved = bot_module.save_api_key_profile("primary", "new-secret")

    assert fake_credential_store == {"primary": "new-secret"}
    assert saved["api_key_profiles"] == [{"name": "primary"}]
    assert "new-secret" not in isolated_config.read_text(encoding="utf-8")

    deleted = bot_module.delete_api_key_profile("primary")

    assert fake_credential_store == {}
    assert deleted["api_key_profiles"] == []


def test_apply_config_reads_selected_key_from_credential_store(
    fake_credential_store,
):
    fake_credential_store["primary"] = "runtime-secret"
    original = (
        bot_module.DEEPSEEK_API_KEY,
        bot_module.API_KEY_PROFILES,
        bot_module.ACTIVE_API_KEY_PROFILE,
    )
    try:
        bot_module.apply_config(
            {
                "api_key_profiles": [{"name": "primary"}],
                "active_api_key_profile": "primary",
            }
        )

        assert bot_module.DEEPSEEK_API_KEY == "runtime-secret"
    finally:
        (
            bot_module.DEEPSEEK_API_KEY,
            bot_module.API_KEY_PROFILES,
            bot_module.ACTIVE_API_KEY_PROFILE,
        ) = original
