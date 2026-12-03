#!/usr/bin/env python3
"""Apply the requested doorway attenuation at minute resolution, preserving v4.

P_new(minute) = P_v4(minute) * 0.60 * clock_weight(minute).
Clock weight is 1 in [12:00,14:00) and [17:30,18:30), otherwise 0.40.
All other sensor anchors, light values and spatial kernels are unchanged.
"""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
spec = importlib.util.spec_from_file_location('chair_rows_v4', ROOT/'spatial_model_v4/build_chair_rows.py')
v4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v4)
v3 = v4.v3
pir_field = v4.pir_field
shapes = v4.shapes
CONFIG = copy.deepcopy(v4.CONFIG)
CONFIG['pir']['version'] = 'v5_door_time_weighted'
CONFIG['pir']['door_adjustment'] = {
    'overall_factor': 0.6, 'peak_clock_factor': 1.0, 'other_clock_factor': 0.4,
    'peak_windows': [['12:00','14:00'], ['17:30','18:30']],
    'timezone': 'America/New_York', 'intervals': 'start inclusive, end exclusive',
    'aggregation': 'Multiply each reconstructed minute first, then average within each hour',
    'combined_peak_factor': 0.6, 'combined_other_factor': 0.24,
}


def clock_weight(clock_minutes):
    minute = np.asarray(clock_minutes)
    peak = ((minute >= 720) & (minute < 840)) | ((minute >= 1050) & (minute < 1110))
    return np.where(peak, 1., .4)


def build():
    minute_path = ROOT/'spatial_model_v3/door_minute_reconstruction.csv'
    hour_path = ROOT/'spatial_model_v3/pir_reconstruction_all_hours.csv'
    original_minutes = pd.read_csv(minute_path)
    minute = original_minutes.copy()
    dates = pd.to_datetime(minute.minute_utc, utc=True).dt.tz_convert('America/New_York')
    clock = dates.dt.hour*60+dates.dt.minute
    np.testing.assert_array_equal(clock.to_numpy(), minute.clock_minute.to_numpy())
    minute['door_fraction_before_adjustment'] = minute.door_fraction_model
    minute['door_clock_weight'] = clock_weight(clock)
    minute['door_combined_factor'] = .6*minute.door_clock_weight
    minute['door_fraction_model'] = minute.door_fraction_before_adjustment*minute.door_combined_factor
    grouped = minute.groupby('hour_utc', sort=True)
    assert grouped.size().eq(60).all()
    hourly_fraction = grouped.door_fraction_model.mean()
    original_hourly_fraction = grouped.door_fraction_before_adjustment.mean()
    anchors = pd.read_csv(hour_path)
    scale = CONFIG['pir']['door_display_scale_fixed_from_v2']
    np.testing.assert_allclose(anchors.door_fraction_model, anchors.hour_utc.map(original_hourly_fraction), atol=1e-14)
    anchors['door_fraction_before_adjustment'] = anchors.door_fraction_model
    anchors['door_motion_amplitude_before_adjustment'] = anchors.door_motion_amplitude
    anchors['door_fraction_model'] = anchors.hour_utc.map(hourly_fraction)
    anchors['door_motion_amplitude'] = anchors.door_fraction_model*scale
    anchors['door_clock_weight_mean'] = anchors.hour_utc.map(grouped.door_clock_weight.mean())
    anchors['door_combined_factor_mean'] = .6*anchors.door_clock_weight_mean
    assert anchors.door_motion_amplitude.notna().all()
    assert (anchors.door_motion_amplitude <= .6*anchors.door_motion_amplitude_before_adjustment+1e-10).all()
    overlap = anchors[[f'{k}_windows' for k in ('K01','K02','K04')]].gt(0).all(axis=1)
    qualified = anchors.loc[anchors.quality_ge54].copy()
    assert len(anchors)==695 and overlap.sum()==297 and len(qualified)==293
    assert len(qualified[qualified.local_hour.between(6,20)])==185
    np.testing.assert_array_equal(clock_weight([719,720,839,840,1049,1050,1109,1110]), [.4,1,1,.4,.4,1,1,.4])

    minute.to_csv(OUT/'door_minute_reconstruction.csv', index=False)
    anchors.to_csv(OUT/'pir_reconstruction_all_hours.csv', index=False)
    anchors.loc[overlap].to_csv(OUT/'all_hourly_inputs.csv', index=False)
    (OUT/'model_config.json').write_text(json.dumps(CONFIG, indent=2)+'\n')
    x=np.linspace(0,11,111);y=np.linspace(0,3,31);xx,yy=np.meshgrid(x,y)
    old=pir_field(xx,yy,pd.read_csv(hour_path).loc[qualified.index])
    new=pir_field(xx,yy,qualified)
    np.testing.assert_allclose(new[:,:,x>=3],old[:,:,x>=3],rtol=0,atol=0)
    light,_=v3.compute_fields(xx,yy,qualified)
    afternoon=qualified[qualified.local_hour.between(13,14)]
    light_pm,_=v3.compute_fields(xx,yy,afternoon)
    np.savez_compressed(OUT/'display_fields.npz',x=x,y=y,light_mean=light.mean(0),
                        light_afternoon=light_pm.mean(0),pir_mean=new.mean(0))
    means=pd.DataFrame({'x':xx.ravel(),'y':yy.ravel(),'light_mean':light.mean(0).ravel(),
                        'light_afternoon':light_pm.mean(0).ravel(),'pir_mean':new.mean(0).ravel()})
    means.to_csv(OUT/'mean_fields.csv',index=False)
    metadata={
        'model_version':'v5_door_time_weighted', 'adjustment':CONFIG['pir']['door_adjustment'],
        'source_minutes':len(minute), 'source_hours':len(anchors), 'qualifying_hours':293,
        'training_common_hours':185, 'afternoon_hours':len(afternoon),
        'door_mean_before':float(qualified.door_motion_amplitude_before_adjustment.mean()),
        'door_mean_after':float(qualified.door_motion_amplitude.mean()),
        'only_reconstructed_door_values_modified':True, 'raw_files_modified':False,
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (minute_path,hour_path)},
        'validation':['minute boundaries checked', '60 minutes in each hour', 'chair fields exactly unchanged',
                      'K01/K04 and light inputs retained', 'hourly doorway uses mean of weighted minutes'],
    }
    (OUT/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2),flush=True)


if __name__=='__main__':build()
