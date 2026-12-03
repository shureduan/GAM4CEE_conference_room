# Doorway-weighted retraining revision

This directory preserves the changed research scripts and aggregate results for the v5 retraining. Web inference is self-contained in `room_gam/` and does not require this directory or original sensor files.

The reconstruction rule is:

`P_door,new(minute) = P_door,old(minute) * 0.6 * w(minute)`

where w=1 during [12:00,14:00) and [17:30,18:30), otherwise w=0.4, in America/New_York. The weights are applied before hourly aggregation. The compact doorway Gaussian, chair kernels and light interpolation are retained. Raw logs are not changed.

The GAM was refit on 185 daytime reconstructed fields using the same date split and basis specification. Smoothing was selected by date-held-out validation on the first ten dates. The last four dates are the evaluation set; the deployed coefficients are then refit on all 185 hours. See [results.json](prediction_section7_v2/results.json) and [validation.json](prediction_section7_v2/validation.json).

The scenario objective is directly `max J(P)`, with `J(P)=(sum(P))^2/(N*sum(P^2))` for N=10 chair cells. Five-start SLSQP retains the original light range, integrated ADC and predicted total-activity constraints. This search is not a global optimality guarantee and does not establish the causal effect of changing lights.

## Reproduce with the original research project

These are source snapshots, not a standalone training dataset. Copy the two directories here into the original submission project, retaining its `spatial_model_v2`, `spatial_model_v3` and `spatial_model_v4` modules and derived inputs. In particular, `spatial_model_v3/door_minute_reconstruction.csv` and `pir_reconstruction_all_hours.csv` are required. The historical reconstruction dependencies and raw logs are not distributed here.

With NumPy, SciPy, pandas and Matplotlib installed, run from that original project:

```bash
python spatial_model_v5/build_door_adjusted.py
python prediction_section7_v2/analyze_prediction.py
python prediction_section7_v2/validate_results.py
```

From this repository, export the newly fitted model:

```bash
python tools/export_bundle.py /path/to/original_submission
python -m pytest -q
```

Then run `python prediction_section7_v2/make_requested_figures.py` from the research project. That renderer expects this inference repository beside the original submission directory, under the name `GAM4CEE_conference_room`. Times New Roman is used when available. The revised figures are copied into the repository's `figures/` directory.

Source fingerprints are recorded in model metadata and reconstruction provenance. Figure fingerprints are in [figure_checksums.json](figure_checksums.json).
