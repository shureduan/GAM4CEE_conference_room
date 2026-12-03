# Revised poster figures

Model: `2026-12-03-v5-gam-2`. Each figure is supplied as a 300 dpi PNG and an SVG.

| File | Content |
|---|---|
| [01_Spatial_Reconstruction.png](01_Spatial_Reconstruction.png) | Five-panel spatial reconstruction with the revised doorway PIR. The light surface averages 13:00–15:00 (26 qualifying hours); the other mean fields use all 293 qualifying hours. |
| [02_Prediction_Example_and_Optimal_Light.png](02_Prediction_Example_and_Optimal_Light.png) | Left: a fixed fitted-data example, 24 Nov 2026 09:00–10:00 EST. Right: four constrained light scenarios maximizing Jain uniformity across ten chair cells, with predicted PIR and uncertainty envelopes. |
| [03_Correlation_Uncertainty_Table.png](03_Correlation_Uncertainty_Table.png) | Updated within-cell correlation r=0.297 (95% CI 0.213–0.370), and U=1−r²=0.912. Same formulas as the earlier table. |

The example was selected by median nonzero K01 activity during stable placement, without using prediction error. Its label is the reconstructed field, not a headcount observation. Prediction and label share a color scale.

Only the 3D PIR panels have a common +90 display offset to reveal both signed ±1 SD surfaces. This does not change model values; API lower bounds remain clipped at zero. These are heuristic model envelopes, not calibrated intervals.

For the correlation, each field is centered by its cell's temporal mean before pooling its covariance. The analysis uses 185 daytime hours across 14 dates; confidence limits resample entire dates. Grid cells are reconstructed evaluations, not independent sensors. The uncertainty variance proxy is U times each cell's temporal PIR variance; the final model SD additionally uses cross-fitted error and coefficient uncertainty.

See [provenance.json](provenance.json), [model card](../MODEL_CARD.md), and [revision sources and results](../research_revision/README.md).
