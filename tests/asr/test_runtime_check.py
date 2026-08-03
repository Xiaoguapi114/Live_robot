from scripts.check_asr_runtime import collect_runtime_info


def test_runtime_report_has_stable_non_secret_shape():
    report = collect_runtime_info(load_model=False)
    assert set(report) == {
        "ok", "python", "ffmpeg", "faster_whisper", "ctranslate2",
        "cuda", "model", "errors",
    }
    assert report["model"] == "turbo"
    assert isinstance(report["errors"], list)


def test_runtime_report_does_not_copy_environment_secrets(monkeypatch):
    monkeypatch.setenv("BILI_COOKIE", "SESSDATA=secret-value")
    rendered = str(collect_runtime_info(load_model=False))
    assert "secret-value" not in rendered
    assert "SESSDATA" not in rendered
