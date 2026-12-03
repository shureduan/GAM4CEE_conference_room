#!/usr/bin/env python3
"""Independent checks of data alignment, uncertainty and optimization constraints."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent;ROOT=OUT.parent
sys.path.insert(0,str(OUT));import analyze_prediction as analysis

def main():
    r=json.loads((OUT/'results.json').read_text());z=np.load(OUT/'scenario_fields.npz')
    source=ROOT/'spatial_model_v5/all_hourly_inputs.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==r['reproducibility']['source_sha256']
    a=pd.read_csv(source);a=a[a.quality_ge54 & a.local_hour.between(6,20)].reset_index(drop=True)
    xx,yy=np.meshgrid(np.arange(.5,11),np.arange(.5,3))
    light,_=analysis.spatial.v3.compute_fields(xx,yy,a);pir=analysis.spatial.pir_field(xx,yy,a)
    h=pd.read_csv(OUT/'hourly_summary.csv')
    assert h.hour_utc.tolist()==a.hour_utc.tolist()
    np.testing.assert_allclose(h.light_mean_adc,light.mean((1,2)),rtol=1e-12)
    np.testing.assert_allclose(h.pir_mean,pir.mean((1,2)),rtol=1e-12,atol=1e-12)
    # Verify U using an independent no-intercept regression on within-cell residuals.
    l=(light-light.mean(0)).ravel();p=(pir-pir.mean(0)).ravel()
    slope=np.linalg.lstsq(l[:,None],p,rcond=None)[0][0]
    unexplained=float(np.sum((p-slope*l)**2)/np.sum(p*p))
    np.testing.assert_allclose(unexplained,r['correlations'][0]['uncertainty_index'],atol=1e-12)
    # Duplicating interpolated cells must not strengthen the coefficient.
    np.testing.assert_allclose(analysis.corr(np.tile(l,2),np.tile(p,2)),analysis.corr(l,p),atol=1e-12)
    assert abs(1-analysis.corr(l,-2*l)**2)<1e-12
    train=r['gam']['train_days'];test=r['gam']['test_days']
    assert set(train).isdisjoint(test) and max(train)<min(test)
    held=pd.read_csv(OUT/'held_out_predictions.csv')
    assert held.hour_utc.nunique()==54
    assert set(pd.to_datetime(held.hour_utc,utc=True).dt.tz_convert('America/New_York').dt.date.astype(str))==set(test)
    np.testing.assert_allclose(np.sqrt(np.mean((held.observed-held.predicted)**2)),r['gam']['held_out']['rmse'],rtol=1e-12)
    X,Y=np.meshgrid(z['x'],z['y'])
    all_light,_=analysis.spatial.v3.compute_fields(X,Y,a)
    all_pir=analysis.spatial.pir_field(X,Y,a)
    export=[]
    for period,lo,hi in analysis.PERIODS:
        key=period.replace('–','_');mask=a.local_hour.between(lo,hi-1).to_numpy()
        base=z[key+'_light_baseline'];target=z[key+'_light_optimized']
        pred=z[key+'_pir_predicted'];lower=z[key+'_pir_lower_1sd'];upper=z[key+'_pir_upper_1sd']
        variance=z[key+'_variance'];vb=z[key+'_variance_correlation']
        np.testing.assert_allclose(base,all_light[mask].mean(0),atol=1e-10)
        np.testing.assert_allclose(target[:,z['x']<=3],base[:,z['x']<=3],atol=0,rtol=0)
        np.testing.assert_allclose(pred[:,z['x']<=3],all_pir[mask].mean(0)[:,z['x']<=3],atol=0,rtol=0)
        assert target[:,z['x']<=3].min()>=1500-1e-8
        assert target.min()>=0 and target.max()<=4095
        assert np.ptp(target,axis=0).max()==0
        assert (target>=all_light[mask].min(0)-1e-5).all()
        assert (target<=all_light[mask].max(0)+1e-5).all()
        assert np.max(abs(target-base))<=750+1e-5
        ii=z['x']>=3
        assert np.trapezoid(target[0,ii],z['x'][ii])<=np.trapezoid(base[0,ii],z['x'][ii])+1e-5
        assert np.isfinite(variance).all() and (variance>=vb-1e-10).all()
        assert (lower<=pred).all() and (upper>=pred).all() and lower.min()>=0
        np.testing.assert_allclose(upper-pred,np.sqrt(variance),atol=1e-10)
        cy,cx=[5,25],np.arange(45,90,10)
        p0=z[key+'_pir_baseline'][np.ix_(cy,cx)];p1=pred[np.ix_(cy,cx)]
        assert p1.sum()>=p0.sum()-1e-5
        assert analysis.jain(p1)>=analysis.jain(p0)-1e-5
        for yi in [5,15,25]:
            for xi in range(5,111,10):
                export.append(dict(period=period,x=z['x'][xi],y=z['y'][yi],
                    light_baseline_adc=base[yi,xi],light_target_adc=target[yi,xi],
                    pir_baseline=z[key+'_pir_baseline'][yi,xi],pir_prediction=pred[yi,xi],
                    uncertainty_variance=variance[yi,xi],pir_lower_1sd=lower[yi,xi],pir_upper_1sd=upper[yi,xi]))
    pd.DataFrame(export).to_csv(OUT/'scenario_cells.csv',index=False)
    result=dict(passed=True,checks=['Hourly timestamps and means align with source anchors',
        'Uncertainty index matches independent linear residual variance ratio',
        'Duplicating spatial evaluations does not change correlation',
        'Negative perfect correlation gives zero uncertainty index',
        'Chronological date holdout is disjoint and exported RMSE recomputes',
        'Doorway PIR and light are unchanged',
        'All optimized light constraints and chair-activity constraints hold',
        'All uncertainty envelopes are finite, nonnegative and enclose predictions',
        'Each block improves or retains the same-model chair uniformity',
        'Source file checksum is unchanged'],hours=185,exported_scenario_cells=len(export))
    (OUT/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
