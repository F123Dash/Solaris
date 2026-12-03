Solaris follows two X-ray instruments on India's Aditya-L1 spacecraft, which sits at the L1 point about
1.5 million km sunward of Earth. SoLEXS counts soft X-rays (about 2–22 keV). HEL1OS counts hard X-rays
(about 10–150 keV). The app replays their archived Level-1 data one minute at a time, so each view shows only
what the pipeline could have known at that minute. Two questions run side by side: is a flare under way now
(the nowcast), and will one start in the next 10, 30 or 60 minutes (the forecast)? GOES-18, NOAA's X-ray
monitor in geostationary orbit, is the reference both are scored against.

**Reading the top panel.** The orange bands are the GOES classes. Each band stands for a tenfold step in X-ray
flux. The black shape rising from the bottom is the SoLEXS count rate. Read the class off the band just above the
shadow's top edge. The band edges come from our fit of SoLEXS rate against GOES flux, so the class is an estimate:
about ±9 % on the number normally, ±17 % when the rate passes 14,000 c/s and the detector starts to saturate.
Thin vertical lines are nowcast triggers; a label with the class appears once that flare has ended. Along the
bottom, ticks mark GOES flare starts and the bars run from the first forecast alert to the GOES peak. Dark
covering means no SoLEXS data, or a part of the day the replay has not reached. Blue haze marks a solar energetic
particle event.

| Term | Meaning |
|---|---|
| GOES class | Peak flux of 0.1–0.8 nm X-rays at Earth. A starts at 10⁻⁸ W/m², then B, C, M and X, each ten times the last. The number multiplies: M2.5 is 2.5 × 10⁻⁵ W/m². |
| c/s | SoLEXS counts per second. |
| HEL1OS L, M, H | HEL1OS counts in its low, middle and high energy bands, per minute (per 10 s in the detail view). |
| Hardness | log₁₀ of hard over soft counts. It climbs as flare plasma heats and usually peaks before the soft X-ray flux does. |
| Nowcast trigger | The minute the detector declares a flare from SoLEXS alone. Lag is trigger minus GOES start. |
| HXR trigger | A burst in HEL1OS. Hard X-rays come from the impulsive phase, so the soft X-ray peak usually follows: by a median 4.1 min, and 1.2–12.3 min for the middle 80 % of the flares we matched. The status bar counts this down. |
| Compressed | Above 14,000 c/s SoLEXS undercounts. Those rates are read with a separate class map and a wider error bar. |
| SEP | Solar energetic particle event. Protons hit the detectors and raise the background, so readings in these hours deserve less trust. |
| P(C+ in 30 min) | Probability that a GOES flare of class C or above starts in the next 30 minutes. The probabilities are calibrated: of all minutes showing 0.20, about one in five was followed by such a flare. |
| Forecast alert | Switches on when P(M+ in 30 min) reaches its threshold and off when it drops below a lower one, so it does not flicker. M+ flares start in only about 1 % of 30-minute windows, which is why the threshold sits at a few per cent. |
| Lead time | GOES peak minus the first minute the alert was on, counting from 30 min before the flare start. |
| Base rate | Share of minutes followed by a flare of that class within the horizon. |
| Climatology | A forecast that always says the base rate. The bar every model must clear. |
| Persistence | A forecast that says "yes" if a flare of the class started in the last horizon-length of time. |
| TSS | True skill statistic: hit rate minus false-alarm rate. 0 means no skill, 1 means perfect. |
| BSS | Brier skill score: how much the probabilities beat climatology. 0 means no better, 1 means perfect. |
| Train, validation, test | Jul 2024 – Aug 2025 fits the models; Sep 2025 – Feb 2026 picks among them; Mar – Oct 2026 is scored once at the end. |
| Master catalogue | One row per flare, joining SoLEXS (sxr) and HEL1OS (hxr) detections; detected_by says which saw it. |
