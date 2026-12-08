# Catalogue validation: VAL actual sxr_component; development only

| Metric | Value |
| --- | --- |
| analysis_start | 2025-09-03T00:00:00+00:00 |
| analysis_end | 2026-03-01T00:00:00+00:00 |
| anchor | peak |
| tolerance_s | 180.0 |
| min_coverage | 1.0 |
| coverage_policy | whole_event_interval |
| observed_days | 143.12337962962962 |
| references_in_period | 1571 |
| references_outside_period | 0 |
| references_coverage_excluded | 369 |
| eligible_references | 1202 |
| recovered | 1094 |
| recall | 0.9101497504159733 |
| eligible_detections | 3410 |
| detections_outside_period | 0 |
| detections_coverage_excluded | 94 |
| unmatched_detections | 2316 |
| unmatched_per_observed_day | 16.18184258919315 |
| class_comparable_pairs | 1094 |
| matched_class_letter_accuracy | 0.9561243144424132 |
| start_offset_s_count | 1094 |
| start_offset_s_median | 60.0 |
| start_offset_s_abs_median | 60.0 |
| start_offset_s_abs_p90 | 240.0 |
| peak_offset_s_count | 1094 |
| peak_offset_s_median | 0.0 |
| peak_offset_s_abs_median | 0.0 |
| peak_offset_s_abs_p90 | 60.0 |
| latency_s_count | 1094 |
| latency_s_median | 240.0 |
| latency_s_abs_median | 240.0 |
| latency_s_abs_p90 | 420.0 |

| Class | References | Eligible | Excluded | Recovered | Recall |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 0 | 0 | n/a |
| B | 105 | 79 | 26 | 57 | 0.7215189873417721 |
| C | 1261 | 1000 | 261 | 925 | 0.925 |
| M | 190 | 113 | 77 | 102 | 0.9026548672566371 |
| X | 15 | 10 | 5 | 10 | 1.0 |
| unknown | 0 | 0 | 0 | 0 | n/a |
| M+ | 205 | 123 | 82 | 112 | 0.9105691056910569 |

Offsets are seconds: detection minus reference. Latency uses trigger minus reference start.
Coverage uses the whole event interval and an explicit threshold. Exclusions remain in the audit.
Unmatched detections are not established false alarms. Missing metrics are n/a, not zero.
Class accuracy covers matched pairs with both class letters known; unknown classes are excluded from it.
Matching tolerance and detector settings must be fixed before the final test evaluation.
This report alone does not establish acceptance, causality, class calibration or fluence agreement.
