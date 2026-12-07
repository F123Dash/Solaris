# Catalogue validation: VAL only; selected bright CZT references

| Metric | Value |
| --- | --- |
| analysis_start | 2025-09-03T00:00:00+00:00 |
| analysis_end | 2026-03-01T00:00:00+00:00 |
| anchor | start |
| tolerance_s | 600.0 |
| min_coverage | 1.0 |
| coverage_policy | whole_event_interval |
| observed_days | 151.8616898148148 |
| references_in_period | 21 |
| references_outside_period | 0 |
| references_coverage_excluded | 0 |
| eligible_references | 21 |
| recovered | 20 |
| recall | 0.9523809523809523 |
| eligible_detections | 217 |
| detections_outside_period | 0 |
| detections_coverage_excluded | 0 |
| unmatched_detections | 197 |
| unmatched_per_observed_day | 1.2972330298723025 |
| class_comparable_pairs | 0 |
| matched_class_letter_accuracy | n/a |
| start_offset_s_count | 20 |
| start_offset_s_median | -15.0 |
| start_offset_s_abs_median | 25.0 |
| start_offset_s_abs_p90 | 149.00000000000006 |
| peak_offset_s_count | 0 |
| peak_offset_s_median | n/a |
| peak_offset_s_abs_median | n/a |
| peak_offset_s_abs_p90 | n/a |
| latency_s_count | 20 |
| latency_s_median | 15.0 |
| latency_s_abs_median | 25.0 |
| latency_s_abs_p90 | 109.00000000000006 |

| Class | References | Eligible | Excluded | Recovered | Recall |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 0 | 0 | n/a |
| B | 0 | 0 | 0 | 0 | n/a |
| C | 2 | 2 | 0 | 2 | 1.0 |
| M | 11 | 11 | 0 | 11 | 1.0 |
| X | 8 | 8 | 0 | 7 | 0.875 |
| unknown | 0 | 0 | 0 | 0 | n/a |
| M+ | 19 | 19 | 0 | 18 | 0.9473684210526315 |

Offsets are seconds: detection minus reference. Latency uses trigger minus reference start.
Coverage uses the whole event interval and an explicit threshold. Exclusions remain in the audit.
Unmatched detections are not established false alarms. Missing metrics are n/a, not zero.
Class accuracy covers matched pairs with both class letters known; unknown classes are excluded from it.
Matching tolerance and detector settings must be fixed before the final test evaluation.
This report alone does not establish acceptance, causality, class calibration or fluence agreement.
