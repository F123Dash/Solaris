# Catalogue validation: TRAIN only; selected bright CZT references

| Metric | Value |
| --- | --- |
| analysis_start | 2024-07-01T00:00:00+00:00 |
| analysis_end | 2025-09-01T00:00:00+00:00 |
| anchor | start |
| tolerance_s | 600.0 |
| min_coverage | 1.0 |
| coverage_policy | whole_event_interval |
| observed_days | 408.65555555555557 |
| references_in_period | 79 |
| references_outside_period | 0 |
| references_coverage_excluded | 0 |
| eligible_references | 79 |
| recovered | 79 |
| recall | 1.0 |
| eligible_detections | 495 |
| detections_outside_period | 0 |
| detections_coverage_excluded | 0 |
| unmatched_detections | 416 |
| unmatched_per_observed_day | 1.0179722124038173 |
| class_comparable_pairs | 0 |
| matched_class_letter_accuracy | n/a |
| start_offset_s_count | 79 |
| start_offset_s_median | -15.0 |
| start_offset_s_abs_median | 15.0 |
| start_offset_s_abs_p90 | 125.00000000000014 |
| peak_offset_s_count | 0 |
| peak_offset_s_median | n/a |
| peak_offset_s_abs_median | n/a |
| peak_offset_s_abs_p90 | n/a |
| latency_s_count | 79 |
| latency_s_median | 25.0 |
| latency_s_abs_median | 25.0 |
| latency_s_abs_p90 | 137.00000000000003 |

| Class | References | Eligible | Excluded | Recovered | Recall |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 0 | 0 | n/a |
| B | 0 | 0 | 0 | 0 | n/a |
| C | 4 | 4 | 0 | 4 | 1.0 |
| M | 54 | 54 | 0 | 54 | 1.0 |
| X | 21 | 21 | 0 | 21 | 1.0 |
| unknown | 0 | 0 | 0 | 0 | n/a |
| M+ | 75 | 75 | 0 | 75 | 1.0 |

Offsets are seconds: detection minus reference. Latency uses trigger minus reference start.
Coverage uses the whole event interval and an explicit threshold. Exclusions remain in the audit.
Unmatched detections are not established false alarms. Missing metrics are n/a, not zero.
Class accuracy covers matched pairs with both class letters known; unknown classes are excluded from it.
Matching tolerance and detector settings must be fixed before the final test evaluation.
This report alone does not establish acceptance, causality, class calibration or fluence agreement.
