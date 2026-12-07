# Train detector and provisional catalogue audit

The per-row audits (`*_audit.csv`, `matches.csv`), parquet copies and the provisional master catalogue named below are kept locally in `data/archive/reports_2026-12-07/`, not in the repository.

Train only: 2024-07-01 00:00:00+00:00 through 2025-09-01 00:00:00+00:00 (exclusive). Thresholds remain caller-supplied candidate choices. This is not final-test acceptance.

The detector produced 495 completed candidate events. Of 79 published train reference flares, 79 have full usable coverage, 79 associate within 10 minutes, and only 40 meet the separate 20-second onset target. Misses and late/early starts remain in the audit.

Reference-window fluence: 77 have complete H/P exposure and the complete pre-event background window. 74 of these agree within 10%; median ratio 1.016. This reproduces the existing integration convention: the validator treats published timestamps as bin centres; integrate H+P, subtract the [-15,-5] minute median background and divide by the CZT-pair 32 cm² area. It tests the processed data/reference integration, not automatically the detector's predicted boundaries. Incomplete cases are explicitly retained, not counted as validated fluences.

The GOES stand-in assembly has 3917 provisional master rows. Every HXR source link is preserved. GOES supplies reference times only: no SXR trigger, measured SoLEXS rate or estimated class is fabricated. Neupert/confidence/flare-wide coverage remain unassessed in this provisional catalogue.

Two GOES diagnostics are distinct: one-to-one peak association within ±10 minutes, and the issue's rising-window merge rule (HXR peak between GOES start minus 5 minutes and GOES peak). Their per-class results describe observed HXR association, not detection of every SXR flare. Unmatched HXR candidates are not proven false alarms. Full usable exposure, never model readiness, determines reference eligibility.

The ~6,000 HEL1OS figure covers a different mission period and is only a sanity reference. Do not rescale or tune this split-specific count to force it to that total. Final the test split is not scored here.

Acceptance remains incomplete: onset accuracy, missed events, post-change/validation behaviour, false triggers and measured catalogue context need further work. Raw downloads and the old cleaning project remain paused.
