"""Report non-secret prerequisites for the local ASR runtime."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import subprocess
import sys
from typing import Any


def _package_info(distribution: str) -> dict[str, Any]:
    try:
        return {"available": True, "version": importlib.metadata.version(distribution)}
    except importlib.metadata.PackageNotFoundError:
        return {"available": False, "version": None}


def _ffmpeg_info() -> dict[str, Any]:
    executable = shutil.which("ffmpeg")
    if not executable:
        return {"available": False, "version": None}

    try:
        completed = subprocess.run(
            [executable, "-version"],
            capture_output=True,
            check=False,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False, "version": None}

    first_line = completed.stdout.splitlines()[0] if completed.stdout else ""
    return {
        "available": completed.returncode == 0,
        "version": first_line or None,
    }


def _cuda_info() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {
            "available": False,
            "device_count": 0,
            "gpu_name": None,
            "gpu_memory_mib": None,
        }

    try:
        completed = subprocess.run(
            [executable, "--query-gpu=count", "--format=csv,noheader"],
            capture_output=True,
            check=False,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        first_count_line = (
            completed.stdout.strip().splitlines()[0].strip()
            if completed.returncode == 0 and completed.stdout and completed.stdout.strip()
            else ""
        )
        device_count = int(first_count_line) if first_count_line else 0
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        device_count = 0

    gpu_name: str | None = None
    gpu_memory_mib: int | None = None
    if device_count > 0:
        try:
            detail = subprocess.run(
                [
                    executable,
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                check=False,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            if detail.returncode == 0 and detail.stdout:
                first_line = next(
                    (line.strip() for line in detail.stdout.splitlines() if line.strip()),
                    "",
                )
                if first_line:
                    if "," in first_line:
                        name_part, mem_part = first_line.rsplit(",", 1)
                    else:
                        name_part, mem_part = first_line, ""
                    gpu_name = name_part.strip() or None
                    mem_text = mem_part.strip()
                    if mem_text:
                        try:
                            gpu_memory_mib = int(float(mem_text))
                        except ValueError:
                            gpu_memory_mib = None
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass

    return {
        "available": device_count > 0,
        "device_count": device_count,
        "gpu_name": gpu_name,
        "gpu_memory_mib": gpu_memory_mib,
    }


def _run_model_self_check(model_name: str) -> bool:
    try:
        import numpy
        from faster_whisper import WhisperModel

        model = WhisperModel(model_name, device="cuda", compute_type="float16")
        segments, _ = model.transcribe(numpy.zeros(16_000, dtype=numpy.float32))
        next(iter(segments), None)
        return True
    except Exception:
        return False


def collect_runtime_info(model_name: str = "turbo", load_model: bool = False) -> dict:
    """Return stable diagnostics; never include argv, environment, cookies, or URLs."""
    python = {
        "version": ".".join(map(str, sys.version_info[:3])),
        "supported": sys.version_info >= (3, 9),
    }
    ffmpeg = _ffmpeg_info()
    faster_whisper = _package_info("faster-whisper")
    ctranslate2 = _package_info("ctranslate2")
    cuda = _cuda_info()
    errors = []

    if not python["supported"]:
        errors.append("python_version_unsupported")
    if not ffmpeg["available"]:
        errors.append("ffmpeg_unavailable")
    if not faster_whisper["available"]:
        errors.append("faster_whisper_unavailable")
    if not ctranslate2["available"]:
        errors.append("ctranslate2_unavailable")
    if not cuda["available"]:
        errors.append("cuda_unavailable")
    if load_model and not _run_model_self_check(model_name):
        errors.append("model_self_check_failed")

    return {
        "ok": not errors,
        "python": python,
        "ffmpeg": ffmpeg,
        "faster_whisper": faster_whisper,
        "ctranslate2": ctranslate2,
        "cuda": cuda,
        "model": model_name,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="turbo")
    parser.add_argument("--load-model", action="store_true")
    args = parser.parse_args()
    report = collect_runtime_info(args.model, args.load_model)
    sys.stdout.write(json.dumps(report, ensure_ascii=False) + "\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
