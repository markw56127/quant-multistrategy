# options_data — daily options-chain snapshot collector

**Status:** INFRASTRUCTURE — no model consumes this yet, by design. Historical
options data is not free (OptionMetrics / ORATS / CBOE DataShop), so we bank
our own: each daily run adds a point-in-time snapshot nobody can question
later. Today's collection is next year's dataset; a future surface-fitting or
vol-risk-premium project starts with real data instead of a paywall.

> ### ⚠ First chains actually banked 2026-08-19
>
> Audited 2026-08-19: `snapshots/` was empty, so no chain data exists before
> that date. Options history **cannot be recovered at any price**, so those
> weeks are simply gone.
>
> This is a scheduling gap, not a code defect — the collector worked first try
> once invoked, banking 43,513 contracts. This repo is developed on **both a
> MacBook and a Windows machine**, and the cron line below is correct for the
> Mac; it simply was not running anywhere. Schedules for both platforms are
> now documented side by side.
>
> The real defect was that failure was **silent**: nothing noticed that the one
> non-regenerable dataset had collected nothing. That part is fixed — see
> *Verify it is actually running*. Trust `--check`, not a green log line.
>
> **If daily uptime is not realistic**, do not leave this half-scheduled.
> Either run it somewhere that does not depend on a laptop being awake (a small
> always-on box, or a free cron runner), or mark this module dormant and stop
> counting on the data existing later. A collector believed to be running but
> isn't is worse than one known to be off.

## What it collects (one run per trading day)

- `snapshots/{YYYY-MM-DD}/{ticker}.parquet` — full chains (all listed
  expiries, calls+puts: strike, bid/ask/last, volume, OI, implied vol) for
  **SPY, QQQ, IWM, ^SPX, ^VIX**, with underlying spot and a UTC fetch
  timestamp on every row. ~43k contracts / ~1.8 MB per day.
- `snapshots/vix_term_structure.csv` — appended daily ^VIX9D / ^VIX / ^VIX3M
  closes (the always-useful companion series).

Idempotent (same-day reruns skipped; `--force` refreshes). Yahoo chains are
15-minute-delayed retail data — fine for surface history, not for
market-making. Best run in the last hour of the session; any consistent time
works, the timestamp records the truth.

## Schedule it: INSTALLED 2026-09-26 (launchd)

**Coverage gap:** between 2026-07-06 and 2026-09-26 the collector was never scheduled, so
only one day was banked. That window is permanently lost. Collection resumed 2026-09-26.

The job runs weekdays at **12:30 PT (15:30 ET)** via launchd, not cron: cron on macOS can't
read `~/Desktop` without Full Disk Access, fails silently, and skips runs while the Mac
sleeps. launchd runs a missed slot when the Mac wakes. The job definition is kept at
`com.markwang.options-snapshots.plist`.

```bash
# install / reload
cp options_data/com.markwang.options-snapshots.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.markwang.options-snapshots.plist
# status (runs, last exit code)
launchctl print gui/$(id -u)/com.markwang.options-snapshots | grep -E "runs|last exit"
# remove
launchctl bootout gui/$(id -u)/com.markwang.options-snapshots
```

Log: `options_data/collect.log`. **Check it weekly for gaps.** A day the Mac is off
entirely is still lost; the snapshot folder date plus the UTC timestamp on every row
record what was actually captured. The 2026-09-26 (Saturday) folder was the install
test and holds Friday's closing chains.

## 1-minute bars (added 2026-09-30)

`collect_intraday.py` banks 1-minute OHLCV bars for **41 ETFs**: broad equity, rates and
credit, commodities, sector SPDRs, **leveraged/inverse ETFs** (TQQQ/SQQQ, UPRO/SPXU,
SSO/SDS, TMF/TMV, SOXL/SOXS) and vol ETPs. Yahoo keeps 1-minute history for only about
8 trading days, so this data is lost unless banked. Its purpose is the intraday
forced-flow studies daily data can't reach: leveraged-ETF rebalancing into the close, and
*when* the (crowded) month-end flows now hit.

- Output: `intraday/{YYYY-MM-DD}.parquet`, long format (ts_utc, ticker, OHLCV), about
  0.35 MB/day. Git-ignored, so back it up along with `snapshots/`.
- **Self-healing:** each run re-reads the last 7 days and writes any completed day not on
  disk, so missed runs are filled automatically if the gap is under about a week. Today
  is written only after 16:00 ET.
- Backfilled at install: 2026-09-22 → 2026-09-30.
- Schedule: launchd `com.markwang.intraday-bars`, weekdays **13:30 PT (16:30 ET, after the
  close)**. Log: `collect_intraday.log`. Job definition: `com.markwang.intraday-bars.plist`.
  Install, status and remove work like the snapshot job, with the label swapped.

## Single-stock options, analyst estimates, ETF assets (added 2026-09-30)

`collect_extras.py` banks three more feeds whose history isn't free later:

| part | what | output | schedule |
|---|---|---|---|
| `stock_options` | chains for **50 liquid single stocks**, expiries ≤ 6 months (same schema as the index chains) | `snapshots/{date}/stocks/{TICKER}.parquet` (~1.9 MB/day) | `com.markwang.stock-options`, weekdays **12:40 PT**, pre-close |
| `estimates` | **all current S&P 500 members** (list refreshed from Wikipedia each run): EPS and revenue consensus, EPS trend with its 7/30/60/90-day-ago values, revisions, recommendation counts, price targets, next earnings date. Point-in-time history is otherwise a paid product (I/B/E/S) | `estimates/{date}.parquet`, long format (~0.3 MB/day) | `com.markwang.eod-extras`, weekdays **14:00 PT** |
| `etf_aum` | total assets, shares outstanding, NAV and price for **61 ETFs**. ΔAUM net of returns gives fund flows | `etf_aum/{date}.csv`, one file per day; tracked in git, but **only when someone commits** | same job, 14:00 PT |

What each enables: cross-sectional option signals (skew, call–put IV spread) for stock
selection; **earnings-revision** signals, the anomaly the free-data screen couldn't test;
and an ETF-flow price-pressure study. Every part retries with backoff, is isolated from
the others, and is idempotent per date (`--force` rewrites). Option expiries also retry
3× on Yahoo timeouts. Log: `collect_extras.log`.

First collection: 2026-09-30, gathered after the close at install time. Coverage: 503/503
S&P 500 names, 50/50 stocks, 61/61 ETFs with total assets (37 also report shares
outstanding).

### The full daily schedule (weekdays, Pacific), revised 2026-10-07

| first run | retries | job | data |
|---|---|---|---|
| 12:30 | **12:45, 12:55** (pre-close), 15:00, 18:00 | `com.markwang.options-snapshots` | index/ETF chains (SPY, QQQ, IWM, SPX, VIX), VIX term structure |
| **12:00** | 12:30, 12:45, 12:57 (pre-close), 15:10, 18:10 | `com.markwang.stock-options` | single-stock chains: CORE 50 first, then the rest of the S&P 500 (~12 min) |
| 13:30 | 18:20 | `com.markwang.intraday-bars` | 1-minute bars, 41 ETFs (also self-heals gaps under 7 days) |
| 14:00 | 16:00, 19:00 | `com.markwang.eod-extras` | S&P 500 analyst estimates, ETF assets |
| 19:30 | — | `com.markwang.collection-check` | **macOS notification if any feed is missing today, or if chains were captured after hours** |
| 15:30 | 19:15 | `com.markwang.forward-tests` | builds the day's vol surfaces (`../vol_surface`); on Wednesdays computes the pre-registered forward-test signals (`../forward_tests`) |

- Every job runs under `caffeinate -i -s`, so a run that starts during a brief dark wake
  holds the Mac awake until it finishes. Collectors are idempotent, so retries only fill
  gaps. A retry capture is post-close, and every row keeps its true `fetched_utc`.
- Logs: `~/Library/Logs/trading_model/*.log`. They were moved out of `~/Desktop` because
  launchd silently lost write access to the Desktop log files after 2026-10-02.
- **Missed a day?** Run `python options_data/catch_up.py` the same evening (or before the
  next open). Chains, estimates and ETF assets are only available as *current* snapshots,
  so a day not captured before the next session opens is gone for good. 1-minute bars and
  the VIX daily series can be backfilled for about a week.
- Status of all jobs: `for L in options-snapshots stock-options intraday-bars eod-extras collection-check; do launchctl print gui/$(id -u)/com.markwang.$L | grep -E "runs|last exit"; done`

### iCloud: why every collector is write-only (2026-10-08)

`~/Desktop` is synced to **iCloud Drive with "Optimize Mac Storage"**, so macOS offloads
older files to the cloud and leaves placeholders on disk. A foreground program reading a
placeholder triggers a download automatically. A **background (launchd) job gets
`[Errno 11] Resource deadlock avoided`** instead. That broke the ETF-assets append on
2026-10-08 (filled the same evening), and it is the likely cause of the Desktop log
failures after 10-02.

- The upside: **all collected data is already backed up to iCloud.**
- The rule: **collectors never read back earlier files.** Every feed writes a new file per
  day (`snapshots/{date}/`, `intraday/{date}.parquet`, `estimates/{date}.parquet`,
  `etf_aum/{date}.csv`, `snapshots/vix_term_structure/{date}.csv`). Idempotency and the
  nightly check use `.exists()`, which reads only metadata and works on placeholders. Logs
  live in `~/Library/Logs`, outside iCloud.
- Reading for research happens in the foreground, where macOS downloads on demand. Use
  `collect_snapshots.load_vix_term_structure()` to combine the VIX files with the legacy
  CSV.
- Legacy files kept: `snapshots/vix_term_structure.csv` (through 2026-10-07) and
  `etf_aum_legacy_until_2026-10-07.csv` (already split into `etf_aum/`).

**Every job has a hard time limit** (`safeio.py`: index chains 20 min, stock chains 40, bars 15,
estimates + ETF assets 45, nightly check 5, surfaces + signals 75), enforced by SIGALRM even
inside a hung network call, so a stuck run can't block later slots. All files are written
to `<name>.tmp` and renamed, so a killed job never leaves a half-written file that retries
would skip. The nightly alert runs on the same Mac, so it cannot report the Mac's own jobs
being stuck or off.

**Lid closed works, mostly.** On power, a closed Mac still wakes briefly every few minutes;
launchd runs overdue jobs then, and `caffeinate` holds it awake until they finish. But a
job can start before the network is up. Every collector now waits up to 5 minutes for
Yahoo's host to resolve (`netwait.py`), and the chain jobs retry twice before the 13:00 PT
close.

### Launcher outside iCloud (2026-12-17)

All jobs now run through `~/Library/Application Support/trading_model/run_job.sh` (repo copy
in `runtime/`; install by copying it back there). It sits outside the iCloud Desktop, and it
logs every run to `~/Library/Logs/trading_model/runner.log`: start, whether the script is
readable by Python, exit code, stderr tail. From 2026-12-09, scheduled runs during sleep
wake-ups died within a second (power log: caffeinate `ClientDied`, duration 00:00:00)
before any job logging started. Manual runs while awake work. `runtime/probe.sh`
(launchd `com.markwang.probe`, every 15 min) records which of Desktop read/write, local
read, network and imports work at each wake. Note: under launchd, `head` is denied
Desktop access by macOS privacy controls while Python is allowed, so probes test with Python.

Estimates and ETF assets captured before the open are now labeled with the previous
session (`netwait.market_day`), which is the data they hold.

**Log in after every restart.** A restart with FileVault stops at the login screen, and no job
runs until you log in. Check `launchctl print gui/$(id -u)/com.markwang.stock-options | grep runs`.

### Gap log

| dates | what was lost | cause |
|---|---|---|
| 2026-07-07 → 09-25 | everything | collector never scheduled |
| 2026-10-05 (Mon) | index + stock chains, ETF assets | Mac asleep (dark wakes only); jobs froze mid-run |
| 2026-12-21 (Mon) | **all scheduled runs**; recovered after the close (after-hours chains, estimates, ETF assets, bars) | the Mac was restarted Sun 12-20 and sat at the login screen until 20:29 Mon. **launchd user agents exist only in a logged-in session** (every agent showed `runs = 0`) |
| 2026-12-17 (Thu) | index and stock chains captured after hours (so 12-16's signal week and its Thursday fallback are lost); estimates, ETF assets and bars OK | all dark-wake runs logged `network still down after 300s`: the wait used wall-clock time, which includes sleep, so it expired after only seconds of awake time. Now `time.monotonic()` (awake time only) |
| 2026-12-16 (Wed) | index and stock chains | scheduled runs died instantly during sleep (launcher not yet installed) |
| 2026-12-09 → 12-16 | all chains, estimates, ETF assets (12-16 estimates/assets recovered after the close); bars backfilled | scheduled runs die instantly during sleep wake-ups; diagnosis in progress (launcher + probe) |
| 2026-11-24 → 12-03 | all chains, estimates and ETF assets (12-03 recovered post-close; its chains are after-hours); also 11-23 stock chains, estimates, ETF assets. 1-minute bars backfilled | **likely stuck jobs, not the Mac being off:** the network dropped on 11-24, and every job's log (even the network-free nightly check) went silent until a restart on 12-03 18:13. On 12-03 the Mac was awake on AC through the window. launchd never starts a job while an earlier copy runs, so stuck runs block all later slots. Fixed: every job now has a hard time limit (`safeio.time_limit`), and all writes are atomic |
| 2026-10-13 (Tue) | index chains captured **after hours** (15:06 PT), flagged and unrecoverable; stock chains fine (12:52) | lid closed: the 12:30 run started before the network was up (`curl: (6) Could not resolve host`); the next try was post-close |
| 2026-10-08 (Thu) | nothing lost: ETF assets failed at 14:00 and 16:00 (iCloud placeholder), filled at 18:14 | iCloud Optimize Storage |
| 2026-10-06 (Tue) | *recovered* 2026-10-07 01:00 PT from Tuesday's close (see `snapshots/2026-10-06/RECOVERED.txt`) | same |

## Single-stock universe: expanded to the S&P 500 (2026-10-19)

- **CORE 50** (`collect_extras.CORE`): the original hand-picked liquid names. This is the
  **frozen universe of the pre-registered forward tests F2/F3**. They are always
  collected first, with the original settings (≤ 6 months, all strikes). Never edit the list.
- **Expansion:** every other current S&P 500 member (~453 names, list refreshed daily from
  Wikipedia), trimmed to expiries ≤ 4 months and strikes within ±40% of spot. About 1
  second per name, about 9 MB/day, about 2.3 GB/yr in iCloud.
- **Why:** 50 names gives cross-sectional tests ~3× the noise of 500. The CORE 50 were
  28% tech, with no utilities, real estate or materials, and chosen by 2026 popularity.
  The full index matches the analyst-estimates universe, and it enables **implied
  correlation** (index variance vs member variances), the quantity behind index skew
  running ~3× stock skew.
- Any test on the expanded universe needs its **own** pre-registration. It does not alter
  F2/F3.

## Schedule it (Windows — this machine)

**First, you need an interpreter that can run this at all.** As of 2026-08-19
no environment on this machine can:

| env | status |
|---|---|
| `trading-model` (the one the root README documents) | **does not exist** |
| `options-risk` | has pandas/yfinance/pyarrow, **missing `loguru`** |
| `base` | missing pandas |

Pick one and fix it — either is fine:

```powershell
# (a) minimal: add the one missing package to an env you already have
C:\Users\markw\miniconda3\envs\options-risk\python.exe -m pip install loguru

# (b) or build the env the root README documents
mamba create -n trading-model python=3.11 -y
mamba activate trading-model
pip install -r ..\requirements.txt
```

Then confirm, because the wrong interpreter path is exactly how this silently
failed before:

```powershell
C:\Users\markw\miniconda3\envs\<env>\python.exe -c "import loguru, yfinance, pyarrow; print('ok')"
```

Then register a weekday task (adjust 15:30 to your local offset from ET):

```powershell
schtasks /Create /TN "OptionsSnapshot" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 15:30 ^
  /TR "cmd /c cd /d C:\Users\markw\Projects\pde-rl-trading-model\options_data && C:\Users\markw\miniconda3\envs\<env>\python.exe collect_snapshots.py >> collect.log 2>&1"

schtasks /Query /TN "OptionsSnapshot"        # confirm it registered
schtasks /Run   /TN "OptionsSnapshot"        # fire once now to prove it works
```

The script exits **non-zero** when a ticker fails, so Task Scheduler records a
failed run instead of a green one that collected nothing.

<details><summary>macOS / Linux equivalent</summary>

```
crontab -e
30 15 * * 1-5 cd /path/to/pde-rl-trading-model/options_data && /usr/bin/env python collect_snapshots.py >> collect.log 2>&1
```
</details>

A missed day is a permanent hole — this is the one part of the repo where
uptime matters.

## Verify it is actually running

Trusting the schedule is what cost six weeks. Audit instead:

```bash
python collect_snapshots.py --check
```

It compares collected days against **real NYSE trading days** (taken from SPY's
price history, so holidays are not miscounted) and lists every gap:

```
COVERAGE: 2/8 trading days (25%) over 2026-08-10 -> 2026-08-19
COVERAGE: 6 MISSING trading day(s) — permanently unrecoverable
  missing: 2026-08-11
  ...
```

The same summary prints at the end of every collection run, so a developing gap
shows up in the log without anyone going looking for it.

## Back it up

`snapshots/`, `intraday/` and `estimates/` are **git-ignored** (grows ~450 MB/yr) and is the only
non-regenerable data in the repo — everything else re-downloads. Sync it to
cloud storage or an external disk periodically.
