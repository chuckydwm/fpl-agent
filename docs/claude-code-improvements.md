# Claude Code prompt

Read AGENTS.md if present, README.md and docs/audit-2026-12-26.md. Inspect the current implementation before editing. Implement improvements in small, reviewable stages, preserving the public read-only design.

## 1. Verified team news and minutes

Trace ops/channelswatch.py, ops/brief.py, agent/planner.py and models/minutes.py. Add a structured, opt-in team news override input with player ID, source URL, timestamp, expiry, affected gameweeks, probability or availability, and confidence. Default to the existing statistical model without verified input. Never turn arbitrary scraped text into authoritative probabilities. Reject invalid or stale records, surface conflicts and explain which source changed each projection. Wire accepted overrides into planning and preserve point-in-time behavior in backtests.

## 2. Recovery and rotation

Replace automatic next-week recovery assumptions with explicit event-specific availability where supported. Keep uncertainty visible and retain a conservative fallback. Handle doubles and blanks correctly.

## 3. Chips and lineup risk

Extend the optimiser and independent validator to evaluate Wildcard, Free Hit, Bench Boost and Triple Captain with correct squad reversion, free-transfer rollover, chip availability and one-chip-per-week constraints. Compare chip choices against no chip. Include bench substitution value and captain/vice absence risk, respecting formation and bench order. Keep the existing no-chip path stable.

## 4. Evaluation

Use dated predictions and rolling out-of-sample evaluation against simple minutes and points baselines. Report calibration, MAE and transfer value by position and horizon. Tune weights only with historical validation. Extend robustness to correlated team and rotation scenarios and optional price changes.

## Delivery

Add focused tests for stale or conflicting news, overrides, recovery, doubles, chip transitions, budget, captain absence and automatic substitutions. Run the repository's lint, formatting, type and test checks. Explain limitations and show before/after examples using fixed historical data. Keep credentials out of the repository. Summarize changes and open a reviewable pull request.
