from pathlib import Path
from types import SimpleNamespace

import yaml

from scripts import check_asr_runtime
from scripts.check_asr_runtime import collect_runtime_info


ENVIRONMENT_FILE = Path(__file__).resolve().parents[2] / "environment.yml"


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


def test_environment_exactly_pins_the_runtime_validated_by_acceptance():
    environment = yaml.safe_load(ENVIRONMENT_FILE.read_text(encoding="utf-8"))
    dependencies = environment["dependencies"]
    conda_dependencies = {item for item in dependencies if isinstance(item, str)}
    pip_dependencies = next(
        item["pip"] for item in dependencies if isinstance(item, dict) and "pip" in item
    )

    assert {
        "python=3.11.15",
        "ffmpeg=7.1.1",
        "cuda-libraries=12.4.1",
        "cudnn=9.14.0.64",
    }.issubset(conda_dependencies)
    assert set(pip_dependencies) == {
        "fastapi==0.141.1",
        "uvicorn[standard]==0.52.1",
        "requests==2.34.2",
        "websockets==15.0.1",
        "openai==1.109.1",
        "jinja2==3.1.6",
        "numpy==2.4.6",
        "faster-whisper==1.2.1",
        "ctranslate2==4.8.1",
        "pytest==8.4.2",
        "pytest-asyncio==0.26.0",
        "httpx==0.27.2",
        "playwright==1.48.0",
        "beautifulsoup4==4.15.0",
        "pyyaml==6.0.3",
        "keyring==25.6.0",
    }


def test_cuda_info_reports_gpu_name_and_memory_mib(monkeypatch):
    monkeypatch.setattr(check_asr_runtime.shutil, "which", lambda _name: "nvidia-smi")

    def fake_run(argv, **_kwargs):
        if "--query-gpu=count" in argv:
            return SimpleNamespace(returncode=0, stdout="1\n")
        if "--query-gpu=name,memory.total" in argv:
            return SimpleNamespace(returncode=0, stdout="NVIDIA GeForce RTX 4060, 8188\n")
        raise AssertionError(f"unexpected argv: {argv}")

    monkeypatch.setattr(check_asr_runtime.subprocess, "run", fake_run)

    assert check_asr_runtime._cuda_info() == {
        "available": True,
        "device_count": 1,
        "gpu_name": "NVIDIA GeForce RTX 4060",
        "gpu_memory_mib": 8188,
    }


def test_cuda_info_returns_null_gpu_fields_when_nvidia_smi_missing(monkeypatch):
    monkeypatch.setattr(check_asr_runtime.shutil, "which", lambda _name: None)

    assert check_asr_runtime._cuda_info() == {
        "available": False,
        "device_count": 0,
        "gpu_name": None,
        "gpu_memory_mib": None,
    }
