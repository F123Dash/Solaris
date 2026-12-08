# Catalogue validation: TRAIN actual all_master; development only

| Metric | Value |
| --- | --- |
| analysis_start | 2024-07-01T00:00:00+00:00 |
| analysis_end | 2025-09-01T00:00:00+00:00 |
| anchor | peak |
| tolerance_s | 180.0 |
| min_coverage | 1.0 |
| coverage_policy | whole_event_interval |
| observed_days | 410.63645833333334 |
| references_in_period | 3857 |
| references_outside_period | 0 |
| references_coverage_excluded | 202 |
| eligible_references | 3655 |
| recovered | 2753 |
| recall | 0.7532147742818057 |
| eligible_detections | 7976 |
| detections_outside_period | 0 |
| detections_coverage_excluded | 0 |
| unmatched_detections | 5223 |
| unmatched_per_observed_day | 12.719279776566356 |
| class_comparable_pairs | 2721 |
| matched_class_letter_accuracy | 0.9790518191841234 |
| start_offset_s_count | 2753 |
| start_offset_s_median | 60.0 |
| start_offset_s_abs_median | 60.0 |
| start_offset_s_abs_p90 | 240.0 |
| peak_offset_s_count | 2753 |
| peak_offset_s_median | 0.0 |
| peak_offset_s_abs_median | 0.0 |
| peak_offset_s_abs_p90 | 60.0 |
| latency_s_count | 2753 |
| latency_s_median | 240.0 |
| latency_s_abs_median | 240.0 |
| latency_s_abs_p90 | 420.0 |

| Class | References | Eligible | Excluded | Recovered | Recall |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 0 | 0 | n/a |
| B | 62 | 61 | 1 | 41 | 0.6721311475409836 |
| C | 3044 | 2881 | 163 | 2110 | 0.7323845886844845 |
| M | 721 | 685 | 36 | 579 | 0.8452554744525548 |
| X | 30 | 28 | 2 | 23 | 0.8214285714285714 |
| unknown | 0 | 0 | 0 | 0 | n/a |
| M+ | 751 | 713 | 38 | 602 | 0.844319775596073 |

Offsets are seconds: detection minus reference. Latency uses trigger minus reference start.
Coverage uses the whole event interval and an explicit threshold. Exclusions remain in the audit.
Unmatched detections are not established false alarms. Missing metrics are n/a, not zero.
Class accuracy covers matched pairs with both class letters known; unknown classes are excluded from it.
Matching tolerance and detector settings must be fixed before the final test evaluation.
This report alone does not establish acceptance, causality, class calibration or fluence agreement.
