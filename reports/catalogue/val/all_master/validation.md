# Catalogue validation: VAL actual all_master; development only

| Metric | Value |
| --- | --- |
| analysis_start | 2025-09-03T00:00:00+00:00 |
| analysis_end | 2026-03-01T00:00:00+00:00 |
| anchor | peak |
| tolerance_s | 180.0 |
| min_coverage | 1.0 |
| coverage_policy | whole_event_interval |
| observed_days | 165.77164351851852 |
| references_in_period | 1571 |
| references_outside_period | 0 |
| references_coverage_excluded | 136 |
| eligible_references | 1435 |
| recovered | 1107 |
| recall | 0.7714285714285715 |
| eligible_detections | 3434 |
| detections_outside_period | 0 |
| detections_coverage_excluded | 0 |
| unmatched_detections | 2327 |
| unmatched_per_observed_day | 14.037382694707063 |
| class_comparable_pairs | 1092 |
| matched_class_letter_accuracy | 0.9551282051282052 |
| start_offset_s_count | 1107 |
| start_offset_s_median | 60.0 |
| start_offset_s_abs_median | 60.0 |
| start_offset_s_abs_p90 | 240.0 |
| peak_offset_s_count | 1107 |
| peak_offset_s_median | 0.0 |
| peak_offset_s_abs_median | 0.0 |
| peak_offset_s_abs_p90 | 60.0 |
| latency_s_count | 1107 |
| latency_s_median | 240.0 |
| latency_s_abs_median | 240.0 |
| latency_s_abs_p90 | 420.0 |

| Class | References | Eligible | Excluded | Recovered | Recall |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 0 | 0 | n/a |
| B | 105 | 94 | 11 | 58 | 0.6170212765957447 |
| C | 1261 | 1188 | 73 | 932 | 0.7845117845117845 |
| M | 190 | 142 | 48 | 107 | 0.7535211267605634 |
| X | 15 | 11 | 4 | 10 | 0.9090909090909091 |
| unknown | 0 | 0 | 0 | 0 | n/a |
| M+ | 205 | 153 | 52 | 117 | 0.7647058823529411 |

Offsets are seconds: detection minus reference. Latency uses trigger minus reference start.
Coverage uses the whole event interval and an explicit threshold. Exclusions remain in the audit.
Unmatched detections are not established false alarms. Missing metrics are n/a, not zero.
Class accuracy covers matched pairs with both class letters known; unknown classes are excluded from it.
Matching tolerance and detector settings must be fixed before the final test evaluation.
This report alone does not establish acceptance, causality, class calibration or fluence agreement.
