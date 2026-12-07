# Catalogue validation: VAL HXR versus GOES; peak ±10min diagnostic

| Metric | Value |
| --- | --- |
| analysis_start | 2025-09-03T00:00:00+00:00 |
| analysis_end | 2026-03-01T00:00:00+00:00 |
| anchor | peak |
| tolerance_s | 600.0 |
| min_coverage | 1.0 |
| coverage_policy | whole_event_interval |
| observed_days | 151.8616898148148 |
| references_in_period | 1571 |
| references_outside_period | 0 |
| references_coverage_excluded | 213 |
| eligible_references | 1358 |
| recovered | 174 |
| recall | 0.12812960235640647 |
| eligible_detections | 217 |
| detections_outside_period | 0 |
| detections_coverage_excluded | 0 |
| unmatched_detections | 43 |
| unmatched_per_observed_day | 0.2831523872310102 |
| class_comparable_pairs | 0 |
| matched_class_letter_accuracy | n/a |
| start_offset_s_count | 174 |
| start_offset_s_median | 305.0 |
| start_offset_s_abs_median | 310.0 |
| start_offset_s_abs_p90 | 600.0 |
| peak_offset_s_count | 174 |
| peak_offset_s_median | -120.0 |
| peak_offset_s_abs_median | 130.0 |
| peak_offset_s_abs_p90 | 360.0 |
| latency_s_count | 174 |
| latency_s_median | 330.0 |
| latency_s_abs_median | 340.0 |
| latency_s_abs_p90 | 668.0000000000007 |

| Class | References | Eligible | Excluded | Recovered | Recall |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 0 | 0 | n/a |
| B | 105 | 87 | 18 | 0 | 0.0 |
| C | 1261 | 1126 | 135 | 91 | 0.08081705150976909 |
| M | 190 | 134 | 56 | 75 | 0.5597014925373134 |
| X | 15 | 11 | 4 | 8 | 0.7272727272727273 |
| unknown | 0 | 0 | 0 | 0 | n/a |
| M+ | 205 | 145 | 60 | 83 | 0.5724137931034483 |

Offsets are seconds: detection minus reference. Latency uses trigger minus reference start.
Coverage uses the whole event interval and an explicit threshold. Exclusions remain in the audit.
Unmatched detections are not established false alarms. Missing metrics are n/a, not zero.
Class accuracy covers matched pairs with both class letters known; unknown classes are excluded from it.
Matching tolerance and detector settings must be fixed before the final test evaluation.
This report alone does not establish acceptance, causality, class calibration or fluence agreement.
