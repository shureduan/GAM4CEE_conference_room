# Model card

Version: `2026-12-03-v5-gam-2`. This is an inference handoff, with pretrained weights and no raw sensor logs.

## Model and inputs

The fitted Gaussian P-spline GAM models `log(1 + PIR)`:

`intercept + weekend + s(light) + s(hour) + s(x) + s(y) + ti(x,y) + ti(light,hour)`.

There are 116 coefficients, second-difference smoothing penalties, and selected λ=0.1. Back-transform: `max(exp(eta) * smearing - 1, 0)` with smearing 1.762352433758862. Exact B-spline knots and centering constants are serialized in `metadata.json`; coefficients and covariance are in `weights.npz`. NumPy NPZ is loaded without pickle.

Training: 185 qualified hours over 14 dates, 17–30 November 2026, 06:00–21:00 EST. Smoothing was selected using date-held-out folds on the first 10 dates. The last 4 dates (54 hours) were held out for evaluation. The exported scenario model is the subsequent refit on all 185 hours. Spatial evaluations are reconstructed targets, not independent sensor observations.

PIR targets use the v5 reconstruction, retaining the upper/lower Gaussian chair rows centered at (6,3)/(7,0), σx=2 and σy=0.6. Only K01 was a functioning PIR; K04 and K02 PIR involve imputation. The reconstructed doorway minute series is multiplied by 0.6 and then by a clock weight of 1 during [12:00,14:00) and [17:30,18:30), otherwise 0.4, in America/New_York. Thus the combined factors are 0.6 and 0.24. Multiplication precedes hourly aggregation, including the half-hour boundaries. Raw measurements, other anchors, spatial kernels and light reconstruction are unchanged. The light input is uncalibrated ADC, not lux.

## Runtime room policy

- The room is 11×3 cells on x∈[0,11], y∈[0,3]. A call evaluates the current local one-hour bin midpoint and weekday/weekend flag.
- Three-sensor mode uses the original piecewise quadratic, y-invariant light interpolation. K02 is floored at 1500 ADC in x≤3. API output states whether this adjustment was applied.
- Direct-grid mode uses all 33 supplied measurements unchanged at cell centers. Dense nodes use bilinear interpolation with nearest-center boundary extension. There is no implicit ADC floor in this mode.
- The doorway x≤3 retains the compact Gaussian spatial prior and adjusted historical same-clock-hour mean amplitude. The exported amplitudes already include the minute weights; do not multiply again at inference. The hourly API does not switch within the 17:00 or 18:00 bin. Its light sensitivity is intentionally disabled, consistent with the fixed-doorway scenario policy. The hour-specific prior replaces the four-block averaging used for the poster.
- `activity_share` is an area-weighted normalized contribution, not a calibrated probability that a human is present. An all-zero activity map has undefined shares, returned as zeros with `activity_share_defined=false`; Jain uniformity is then null.

## Uncertainty

Within-cell correlation r=0.2974817023 (whole-date bootstrap 95% CI 0.2129905467–0.3701929855), U=1−r²=0.9115046368.

`V = max(U * temporal_reconstructed_PIR_variance, leave_date_out_MSE) + gradient^T Cov(beta) gradient`.

Temporal variance and cross-fitted MSE are pooled over the daytime training hours. Coefficient covariance comes from 160 whole-date bootstrap fits, holding selected smoothing and smearing fixed. In the fixed-doorway region the GAM fit-variance term is zero; the residual/prior variance proxy remains.

The output is `SD=sqrt(V)`, `lower=max(0,P−SD)`, `upper=P+SD`. These are heuristic one-model-SD bounds, not calibrated 68% or 95% intervals. Plot offsets are not applied to API data. Imputation, Gaussian geometry, and causal uncertainty are not fully captured.

## Evaluation and limits

| Held-out model | RMSE | R² |
|---|---:|---:|
| GAM with light | 15.1132 | 0.0656 |
| GAM without light | 14.5693 | 0.1317 |

The model predicts the reconstructed PIR field, not actual occupant counts. Light did not improve held-out accuracy. Lighting was controlled in response to activity, so the data do not establish that changing light changes occupancy. New calendar dates and instantaneous measurements are unvalidated generalization. Times outside 06:00–21:00 are rejected rather than reported as zero occupancy.

The repository serves prediction only. It does not automatically optimize lights or control hardware. The accompanying offline scenario figures maximize Jain uniformity, `J(P)=(sum P)^2/(N*sum(P^2))`, across ten chair cells. Five-start SLSQP searches seven light-profile parameters under the original pointwise light bounds, no increase in integrated indoor ADC, and no decrease in predicted chair activity. The doorway is fixed. This is the best feasible solution tested, not a certified global optimum or a causal intervention prediction.

## Provenance and verification

`metadata.json` includes SHA-256 fingerprints of source artifacts and the exported weights. Tests compare inference and light reconstruction against fixtures generated directly from the original research code, check time-zone/hour boundaries, dense-grid orientation, uncertainty bounds, input validation, CLI and REST responses. No original absolute filesystem paths are required at runtime.

Method references: [GAM spline formulation](https://www.stat.math.ethz.ch/R-manual/R-devel/library/mgcv/html/gam.html), [SciPy B-splines](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html), [FastAPI](https://fastapi.tiangolo.com/tutorial/first-steps/).
