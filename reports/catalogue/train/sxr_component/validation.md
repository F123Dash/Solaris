# Catalogue validation: TRAIN actual sxr_component; development only

| Metric | Value |
| --- | --- |
| analysis_start | 2024-07-01T00:00:00+00:00 |
| analysis_end | 2025-09-01T00:00:00+00:00 |
| anchor | peak |
| tolerance_s | 180.0 |
| min_coverage | 1.0 |
| coverage_policy | whole_event_interval |
| observed_days | 336.7153935185185 |
| references_in_period | 3857 |
| references_outside_period | 0 |
| references_coverage_excluded | 868 |
| eligible_references | 2989 |
| recovered | 2725 |
| recall | 0.9116761458681834 |
| eligible_detections | 7897 |
| detections_outside_period | 0 |
| detections_coverage_excluded | 181 |
| unmatched_detections | 5172 |
| unmatched_per_observed_day | 15.360153113152972 |
| class_comparable_pairs | 2725 |
| matched_class_letter_accuracy | 0.9794495412844036 |
| start_offset_s_count | 2725 |
| start_offset_s_median | 60.0 |
| start_offset_s_abs_median | 60.0 |
| start_offset_s_abs_p90 | 240.0 |
| peak_offset_s_count | 2725 |
| peak_offset_s_median | 0.0 |
| peak_offset_s_abs_median | 0.0 |
| peak_offset_s_abs_p90 | 60.0 |
| latency_s_count | 2725 |
| latency_s_median | 240.0 |
| latency_s_abs_median | 240.0 |
| latency_s_abs_p90 | 420.0 |

| Class | References | Eligible | Excluded | Recovered | Recall |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 0 | 0 | n/a |
| B | 62 | 45 | 17 | 41 | 0.9111111111111111 |
| C | 3044 | 2318 | 726 | 2096 | 0.9042277825711821 |
| M | 721 | 603 | 118 | 566 | 0.9386401326699834 |
| X | 30 | 23 | 7 | 22 | 0.9565217391304348 |
| unknown | 0 | 0 | 0 | 0 | n/a |
| M+ | 751 | 626 | 125 | 588 | 0.939297124600639 |

Offsets are seconds: detection minus reference. Latency uses trigger minus reference start.
Coverage uses the whole event interval and an explicit threshold. Exclusions remain in the audit.
Unmatched detections are not established false alarms. Missing metrics are n/a, not zero.
Class accuracy covers matched pairs with both class letters known; unknown classes are excluded from it.
Matching tolerance and detector settings must be fixed before the final test evaluation.
This report alone does not establish acceptance, causality, class calibration or fluence agreement.
