#!/usr/bin/env python3
"""Export fitted research artifacts; inference itself needs none of this source tree.

Usage: python tools/export_bundle.py /path/to/12778_final_submission_...
Only requires NumPy and SciPy. No refitting or raw sensor logs are uploaded.
"""
import argparse,ast,csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline,RegularGridInterpolator
from scipy.linalg import block_diag,solve

REPO=Path(__file__).resolve().parents[1]

def selected_definitions(path,names,namespace):
    tree=ast.parse(path.read_text())
    nodes=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),namespace)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('submission',type=Path)
    parser.add_argument('--analysis-dir',default='prediction_section7_v2')
    parser.add_argument('--reconstruction-dir',default='spatial_model_v5')
    parser.add_argument('--model-version',default='2026-12-03-v5-gam-2')
    args=parser.parse_args()
    root=args.submission;source=root/args.analysis_dir;dest=REPO/'room_gam/artifacts';dest.mkdir(parents=True,exist_ok=True)
    result=json.loads((source/'results.json').read_text())
    model=np.load(source/'gam_fit.npz',allow_pickle=False);surfaces=np.load(source/'scenario_fields.npz',allow_pickle=False)
    xx,yy=np.meshgrid(surfaces['x'],surfaces['y'])
    mse=RegularGridInterpolator((model['fit_y'],model['fit_x']),model['crossfit_mse'])(np.column_stack([yy.ravel(),xx.ravel()])).reshape(xx.shape)
    noise=np.maximum(surfaces['06_10_variance_correlation'],mse)
    anchor_file=root/args.reconstruction_dir/'all_hourly_inputs.csv'
    rows=list(csv.DictReader(anchor_file.open()))
    rows=[r for r in rows if r['quality_ge54'].lower()=='true' and 6<=int(r['local_hour'])<21]
    assert len(rows)==185
    door=np.array([np.mean([float(r['door_motion_amplitude']) for r in rows if int(r['local_hour'])==h]) for h in range(6,21)])
    weights=dest/'weights.npz'
    np.savez_compressed(weights,beta=model['beta'],covariance=model['covariance'],smearing=model['smearing'],
                        noise_x=surfaces['x'],noise_y=surfaces['y'],base_variance=noise,door_amplitudes=door)
    # Read exact legacy basis definitions to create independent regression fixtures.
    ns={'np':np,'BSpline':BSpline,'block_diag':block_diag,'solve':solve}
    selected_definitions(source/'analyze_prediction.py',{'Basis','GAM','predict'},ns)
    legacy=ns['GAM']()
    bases={}
    for name,b in [('light',legacy.bl),('hour',legacy.bh),('x',legacy.bx),('y',legacy.by)]:
        bases[name]={'size':b.n,'degree':b.degree,'domain':[b.lo,b.hi],'knots':b.knots.tolist(),'center':b.center.tolist()}
    light_improved=result['gam']['held_out']['rmse']<result['gam']['no_light_held_out']['rmse']
    meta={'model_version':args.model_version,'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
        'formula':result['gam']['formula'],'coefficient_count':116,'selected_lambda':result['gam']['selected_lambda'],
        'bases':bases,'timezone':'America/New_York','supported_hours':[6,21],
        'hour_semantics':'Input timestamp is assigned to its local one-hour bin; GAM is evaluated at the bin midpoint.',
        'room':{'x_range':[0,11],'y_range':[0,3],'cells':[11,3],
                'sensors':{'K01':[6,3],'K02':[0,2],'K04':[7,0]}},
        'input_unit':'ADC codes, 0..4095; no lux calibration',
        'output_unit':'reconstructed PIR activity index, hourly scale; not people or occupancy probability',
        'uncertainty_index':result['correlations'][0]['uncertainty_index'],
        'within_cell_correlation':result['correlations'][0]['pearson_within_cell'],
        'uncertainty_formula':'max(U * temporal_PIR_variance, leave_date_out_MSE) + fitted_mean_variance',
        'uncertainty_interpretation':'Heuristic one-model-SD envelope; no guaranteed coverage',
        'doorway_policy':'x<=3 uses historical same-clock-hour reconstructed doorway amplitude; fixed across lighting inputs',
        'doorway_adjustment':result.get('door_adjustment'),
        'doorway_adjustment_applied':'Already applied to reconstructed minutes before hourly averaging; do not multiply again at inference',
        'sensor_light_policy':'Original parabolic column interpolation, y-invariant, corridor floor 1500 ADC',
        'grid_light_policy':'Direct measured 3x11 cell-center ADC; no floor; bilinear interpolation for dense output with constant boundary extension',
        'training':{'hours':len(rows),'dates':len(set(r['local_date'] for r in rows)),'date_range':result['dates'],
                    'target':result['reproducibility']['model'],
                    'validation':result['gam']['held_out'],'no_light_validation':result['gam']['no_light_held_out']},
        'limitations':['One functioning PIR; other spatial information includes imputation and Gaussian priors.',
                       'Light improved held-out RMSE in this split; causal effects remain unvalidated.' if light_improved else 'Light did not improve held-out accuracy over the no-light GAM.',
                       'This predicts model-based activity, not measured human positions or counts.',
                       'Live instantaneous light is an approximation to hourly training inputs.',
                       'Predictions beyond the historical dates are unvalidated temporal generalization.'],
        'source_sha256':{f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in ['gam_fit.npz','scenario_fields.npz','results.json']},
        'reconstructed_hourly_inputs_sha256':hashlib.sha256(anchor_file.read_bytes()).hexdigest()}
    (dest/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    # Deterministic edge/random points checked against the original research implementation.
    rng=np.random.default_rng(12778);n=50
    inputs={'light':rng.uniform(0,4095,n),'hour':rng.choice([6.5,13.5,20.5],n),
            'x':rng.uniform(0,11,n),'y':rng.uniform(0,3,n),'weekend':rng.integers(0,2,n)}
    inputs['light'][:3]=[0,1500,4095];inputs['x'][:3]=[0,6,11];inputs['y'][:3]=[0,3,1.5]
    X=legacy.design(**inputs);prediction=ns['predict'](X,model['beta'],float(model['smearing']))
    fixture={'inputs':{k:v.tolist() for k,v in inputs.items()},'pir_index':prediction.tolist()}
    (REPO/'tests/fixtures').mkdir(parents=True,exist_ok=True)
    (REPO/'tests/fixtures/legacy_core.json').write_text(json.dumps(fixture,indent=2)+'\n')
    (REPO/'tests/fixtures/door_reference.json').write_text(json.dumps({
        'source':'Adjusted reconstructed hourly anchors, averaged by local clock hour',
        'hours':list(range(6,21)), 'amplitude_at_0_2':door.tolist(),
        'adjustment':result.get('door_adjustment')},indent=2)+'\n')
    # Light interpolation has a second, independent fixture from the original v2 code.
    light_ns={'np':np,'CONFIG':json.loads((root/'spatial_model_v2/model_config.json').read_text())}
    selected_definitions(root/'spatial_model_v2/build_spatial_fields.py',{'ease_quadratic','light_field'},light_ns)
    x=np.linspace(0,11,111)
    fixtures=[]
    for readings in [[3450,1800,3600],[0,650,0],[4095,4095,4095]]:
        fixtures.append({'sensors':readings,'x':x.tolist(),'light':light_ns['light_field'](x,*readings).tolist()})
    (REPO/'tests/fixtures/legacy_light.json').write_text(json.dumps(fixtures,indent=2)+'\n')
    print(f'Exported {len(model["beta"])} coefficients and uncertainty grids; weights {weights.stat().st_size:,} bytes')

if __name__=='__main__':main()
