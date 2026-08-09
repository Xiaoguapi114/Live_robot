# Exceptional Final Fix Report — Bilibili Live ASR Subprocess

## Scope and starting point

This exceptional second fix wave started from clean commit `c865b08` and was
limited to the two residual findings in `final-fix-rereview.md`:

1. the POSIX owner-watchdog launch hazard and owner-death race; and
2. the browser reconnect counter resetting on short-lived initial traffic.

The Windows Job-object branch and unrelated ASR behavior were left unchanged.

## Findings addressed

### POSIX launcher ownership

The embedded POSIX launcher no longer uses `preexec_fn`.  The anchor is created
with Python 3.11's `process_group=0`, and the target joins that owned group with
`process_group=group_id`.  The owner watcher is started only after target
creation returns, so no thread exists during either `Popen` call.

This ordering also closes the launch-window race.  Missing acknowledgement
still prevents target creation.  If the owner dies after queuing the
acknowledgement or while the target is being created, EOF remains pending on
the launcher-only owner FD; the watcher starts after the target has joined the
anchor's group, observes EOF, and performs the existing TERM/KILL cleanup over
the complete group.  If target creation fails, the launcher's `finally` path
cleans the anchor.  The target and anchor retain `close_fds=True`, so neither
inherits the owner-liveness FD.

Coverage now includes:

- a platform-neutral execution of the real launcher program with controlled
  process/thread boundaries, proving the target is established before owner
  cleanup and observing both `process_group` arguments;
- a bounded POSIX integration that queues the acknowledgement while the
  launcher is stopped, kills the owner, resumes the launcher, and verifies no
  later target remains; and
- 20 bounded POSIX launch/kill cycles under a 30-second outer deadline.

The two real process-group tests are intentionally skipped on Windows; the
portable launcher-orchestration test executes there.

### Browser reconnect stability

A connection is now stable only after it remains continuously open for
10,000 ms.  `onopen` starts that timer and `onclose` cancels it.  Initial
status, transcript, and system traffic no longer reset the attempt counter.
Consequently repeated short open/status/close flaps advance through the capped
1/2/4/8/15/30-second delay sequence, while a genuinely stable connection
resets the counter.  Explicit user start continues to reset attempts, the
single pending reconnect-timer guard is unchanged, and unload clears both
timers.

The JavaScript asset key was changed to
`?v=20260809-asr-residual-fix`, ensuring clients fetch the corrected behavior.

## RED evidence

### POSIX orchestration

Command:

```powershell
& 'D:\Study\Python\Miniconda\envs\live-robot-asr\python.exe' -m pytest -p no:cacheprovider tests\asr\test_process_control.py::test_posix_launcher_establishes_target_before_owner_cleanup -q
```

Pre-fix result: **1 failed**.  The recorded event order placed
`watchdog_started` at index 1 and `target_established` at index 7; TERM and KILL
were both observed while `target_established` was false.

### Browser short flaps

Command:

```powershell
& 'D:\Study\Python\Miniconda\envs\live-robot-asr\python.exe' -m pytest -p no:cacheprovider tests\web\test_asr_page.py::test_asr_websocket_short_status_flaps_advance_through_capped_backoff -q
```

Pre-fix result: **1 failed**.  The second short connection, after receiving its
mandatory initial status, scheduled the first test delay (41 ms) again instead
of advancing to 83 ms.

Command:

```powershell
& 'D:\Study\Python\Miniconda\envs\live-robot-asr\python.exe' -m pytest -p no:cacheprovider tests\web\test_asr_page.py::test_asr_websocket_resets_backoff_only_after_stable_open_interval -q
```

Pre-fix result: **1 failed**.  The attempt counter was already zero after the
initial status instead of remaining at four until the stable-open criterion.

### Browser asset delivery

The existing rendered-index test was first changed to require the new
JavaScript asset key.  It failed against the old
`?v=20260803-asr-hardening` URL, then passed after the template update.

## GREEN and verification evidence

- POSIX deterministic regression: **1 passed**.
- New process regressions on this Windows host: **1 passed, 2 POSIX-only
  skipped**.
- Complete process-control file: **22 passed, 3 skipped** in 1.21 seconds.
- Complete browser file: **10 passed, 1 warning** in 23.52 seconds.
- Complete repository suite in `live-robot-asr`: **164 passed, 3 skipped,
  1 warning** in 29.04 seconds after review-driven test hardening.
- `py_compile` for every changed Python source/test/helper: exit 0.
- `git diff --check`: exit 0.
- Added-line credential-pattern audit: zero hits.
- FFmpeg residue count after tests: zero.

The warning is the pre-existing Starlette/httpx deprecation warning.  The three
skips are the established POSIX owner-death integration plus the two new
POSIX-only integrations on a Windows host.

## Residual risks

- This Windows host cannot execute real POSIX process groups.  The portable
  launcher test covers ordering and arguments here; Linux/macOS CI must execute
  the bounded owner-death and stress integrations.
- `process_group` requires Python 3.11, matching the project's exactly pinned
  Python 3.11 runtime.
- Background-tab timer throttling can delay the stable reset beyond 10 seconds.
  That is conservative: it retains stronger backoff rather than resetting too
  early.
- A permission-restricted ignored `.pytest_cache` predates this wave (August 3)
  and was not changed by the `-p no:cacheprovider` verification runs.  It was
  preserved rather than deleting pre-existing workspace residue.
