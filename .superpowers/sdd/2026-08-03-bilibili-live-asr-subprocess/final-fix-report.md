# Final Fix Report — Bilibili Live ASR Subprocess

## Takeover context

This report records the final hardening wave following
`final-branch-review.md`.  A takeover audit read that review and inspected the
complete uncommitted diff before making the completion decision.  No additional
code changes were needed during takeover: the existing wave already implements
the required corrections and regression coverage.

## Findings addressed

All five Important findings are covered:

1. The POSIX launcher now receives an owner-liveness pipe, and its watchdog
   TERM/KILLs the owned process group after owner death.  The owner-death
   integration test uses a worker and descendant that ignore cooperative TERM.
2. ASR start, stop, and WebSocket transport are restricted to loopback and
   same-origin/originless-local requests; foreign origins are rejected before
   WebSocket acceptance.
3. Manager status messages contain a sanitized point-in-time snapshot, so
   rapid `error` then `stopped` transitions retain their respective state and
   error data.  The browser explicitly renders every lifecycle state and the
   stable terminal error.
4. Each worker session has an opaque public generation.  Status, transcript,
   and system events carry it; clients receive a reset on generation change;
   transcript replay is cleared at terminal `stopped`, including autonomous
   terminal transitions.
5. An unrequested clean worker exit now records the stable `worker_exited`
   error before final cleanup.

All five Minor findings are covered:

1. Worker `running` status reports `real_room_id` after stream resolution.
2. CUDA-runtime/model-library load failures are classified as
   `cuda_unavailable` without exposing exception details.
3. `environment.yml` exactly pins the accepted Python, FFmpeg, CUDA, cuDNN,
   faster-whisper, and CTranslate2 baseline (with a regression test).
4. Browser WebSocket reconnect uses a single guarded timer and capped
   exponential backoff, resetting after live traffic.
5. The modified CSS and JavaScript asset query keys were bumped.

## Files in the fix wave

- Runtime and application code: `environment.yml`, `web_bot/app.py`,
  `web_bot/asr/manager.py`, `web_bot/asr/process_control.py`,
  `web_bot/asr/worker.py`, `web_bot/static/css/style.css`,
  `web_bot/static/js/app.js`, and `web_bot/templates/index.html`.
- Regression coverage: `tests/asr/test_api.py`, `tests/asr/test_manager.py`,
  `tests/asr/test_process_control.py`, `tests/asr/test_runtime_check.py`,
  `tests/asr/test_worker.py`, `tests/web/test_asr_page.py`, and the helpers
  `tests/helpers/fake_asr_worker.py`, `tests/helpers/spawn_asr_owner.py`, and
  `tests/helpers/spawn_process_tree.py`.

## RED/GREEN evidence

- The recorded pre-fix RED run was **22 failed, 87 passed, 1 skipped**.
- Fresh takeover compilation of every changed Python module/test passed with
  `D:\\Study\\Python\\Miniconda\\envs\\live-robot-asr\\python.exe -m py_compile`.
- Fresh focused regression run: **109 passed, 1 skipped** in 76.18 seconds.
- Fresh full-suite run: **161 passed, 1 skipped** in 28.61 seconds.
- `git diff --check` completed with no whitespace errors.
- The exact runtime-pin regression passed; a fresh runtime probe with the
  environment FFmpeg directory on the Python process PATH reported Python
  3.11.15, FFmpeg 7.1.1, faster-whisper 1.2.1, CTranslate2 4.8.1, and one
  CUDA device, with `ok: true`.
- The diff secret scan found no token-like credential values.  The only
  untracked file was the intended POSIX owner-death test helper.  No `ffmpeg`
  process remained after the test runs.

The single skip is intentional: the owner-death integration test is marked
POSIX-only because it validates POSIX process groups and the liveness-pipe
launcher.  Windows uses the separate kill-on-close Job-object implementation,
which is covered by the portable controller tests.

## Residual risks

- The POSIX owner-death integration path cannot execute on this Windows host;
  its skip is expected.  It is exercised by the POSIX-specific regression when
  run on Linux/macOS CI.
- The full suite emitted the existing Starlette TestClient deprecation warning
  and a shared-worktree `.pytest_cache` permission warning.  Neither affected
  test execution or result collection.
- This local verification confirms installed dependency versions and CUDA
  visibility but does not download or load the large Whisper model; that
  remains an environment/network/GPU acceptance concern outside this review
  wave.
