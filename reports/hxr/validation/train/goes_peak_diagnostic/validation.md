# Catalogue validation: TRAIN HXR versus GOES; peak ±10min diagnostic

| Metric | Value |
| --- | --- |
| analysis_start | 2024-07-01T00:00:00+00:00 |
| analysis_end | 2025-09-01T00:00:00+00:00 |
| anchor | peak |
| tolerance_s | 600.0 |
| min_coverage | 1.0 |
| coverage_policy | whole_event_interval |
| observed_days | 408.65555555555557 |
| references_in_period | 3857 |
| references_outside_period | 0 |
| references_coverage_excluded | 268 |
| eligible_references | 3589 |
| recovered | 406 |
| recall | 0.11312343271106158 |
| eligible_detections | 495 |
| detections_outside_period | 0 |
| detections_coverage_excluded | 0 |
| unmatched_detections | 89 |
| unmatched_per_observed_day | 0.2177873242883167 |
| class_comparable_pairs | 0 |
| matched_class_letter_accuracy | n/a |
| start_offset_s_count | 406 |
| start_offset_s_median | 340.0 |
| start_offset_s_abs_median | 340.0 |
| start_offset_s_abs_p90 | 595.0 |
| peak_offset_s_count | 406 |
| peak_offset_s_median | -130.0 |
| peak_offset_s_abs_median | 130.0 |
| peak_offset_s_abs_p90 | 395.0 |
| latency_s_count | 406 |
| latency_s_median | 370.0 |
| latency_s_abs_median | 370.0 |
| latency_s_abs_p90 | 660.0 |

| Class | References | Eligible | Excluded | Recovered | Recall |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 0 | 0 | n/a |
| B | 62 | 61 | 1 | 0 | 0.0 |
| C | 3044 | 2827 | 217 | 100 | 0.035373187124159884 |
| M | 721 | 673 | 48 | 280 | 0.4160475482912333 |
| X | 30 | 28 | 2 | 26 | 0.9285714285714286 |
| unknown | 0 | 0 | 0 | 0 | n/a |
| M+ | 751 | 701 | 50 | 306 | 0.43651925820256776 |

Offsets are seconds: detection minus reference. Latency uses trigger minus reference start.
Coverage uses the whole event interval and an explicit threshold. Exclusions remain in the audit.
Unmatched detections are not established false alarms. Missing metrics are n/a, not zero.
Class accuracy covers matched pairs with both class letters known; unknown classes are excluded from it.
Matching tolerance and detector settings must be fixed before the final test evaluation.
This report alone does not establish acceptance, causality, class calibration or fluence agreement.
