#!/usr/bin/env python3
"""Section 7: reconstruction association, penalized spline GAM, light scenarios.

All outputs are derived from v5; raw data and prior reconstruction are immutable.
Grid samples are model evaluations, NOT independent sensor observations.
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline, RegularGridInterpolator
from scipy.linalg import block_diag, solve
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/'spatial_model_v5'))
import build_door_adjusted as spatial
SEED=12778
RNG=np.random.default_rng(SEED)
PERIODS=[('06–10',6,10),('10–14',10,14),('14–18',14,18),('18–21',18,21)]

def corr(x,y):
    x=np.asarray(x).ravel(); y=np.asarray(y).ravel()
    if x.std()<1e-12 or y.std()<1e-12:return np.nan
    return float(pearsonr(x,y).statistic)

def within(l,p):
    return corr(l-l.mean(0),p-p.mean(0))

def cluster_ci(l,p,days,n=1500):
    unique=np.unique(days); groups=[np.where(days==d)[0] for d in unique]
    rs=[]; rm=[]
    for _ in range(n):
        ix=np.concatenate([groups[i] for i in RNG.integers(0,len(groups),len(groups))])
        rs.append(within(l[ix],p[ix]));rm.append(corr(l[ix].mean(1),p[ix].mean(1)))
    return np.nanquantile(rs,[.025,.975]).tolist(),np.nanquantile(rm,[.025,.975]).tolist()

def correlation_analysis(a,l,p,x,y):
    L=l.reshape(len(a),-1);P=p.reshape(len(a),-1);days=a.local_date.to_numpy()
    rows=[]
    for name,mask in [('06–21',np.ones(len(a),bool))]+[(name,a.local_hour.between(lo,hi-1).to_numpy()) for name,lo,hi in PERIODS]+[('Stable placement',a.stable_244.to_numpy())]:
        ll=L[mask];pp=P[mask];ci,cim=cluster_ci(ll,pp,days[mask])
        r=within(ll,pp)
        rows.append(dict(period=name,hours=int(mask.sum()),days=int(len(np.unique(days[mask]))),
            pearson_hourly_mean=corr(ll.mean(1),pp.mean(1)),hourly_mean_ci_low=cim[0],hourly_mean_ci_high=cim[1],
            spearman_hourly_mean=float(spearmanr(ll.mean(1),pp.mean(1)).statistic),
            pearson_within_cell=r,within_ci_low=ci[0],within_ci_high=ci[1],
            pearson_pooled=corr(ll,pp),uncertainty_index=1-r*r))
    rcell=np.array([corr(L[:,i],P[:,i]) for i in range(L.shape[1])])
    dl=L.copy();dp=P.copy()
    for h in sorted(a.local_hour.unique()):
        ix=a.local_hour.eq(h).to_numpy();dl[ix]-=L[ix].mean(0);dp[ix]-=P[ix].mean(0)
    adjustment=corr(dl,dp)
    pd.DataFrame(rows).to_csv(OUT/'correlation_summary.csv',index=False)
    pd.DataFrame(dict(x=x.ravel(),y=y.ravel(),pearson_r=rcell,uncertainty_index=1-rcell**2,
                     pir_temporal_variance=P.var(0,ddof=1))).to_csv(OUT/'correlation_by_cell.csv',index=False)
    hours=a[['hour_utc','hour_local','local_date','local_hour','stable_244']].copy()
    hours['light_mean_adc']=L.mean(1);hours['pir_mean']=P.mean(1)
    hours['pearson_spatial']=[corr(ll,pp) for ll,pp in zip(L,P)]
    hours.to_csv(OUT/'hourly_summary.csv',index=False)
    return rows,rcell,adjustment

class Basis:
    def __init__(self,lo,hi,n,degree=3):
        self.lo=lo;self.hi=hi;self.n=n;self.degree=degree
        self.knots=np.r_[[lo]*(degree+1),np.linspace(lo,hi,n-degree+1)[1:-1],[hi]*(degree+1)]
        self.spline=BSpline(self.knots,np.eye(n),degree,extrapolate=False)
        self.center=self.spline(np.linspace(lo,hi,501)).mean(0)
        d=np.diff(np.eye(n),n=2,axis=0)
        self.penalty=d.T@d+.01*np.eye(n)
    def __call__(self,x):
        return self.spline(np.clip(x,self.lo,self.hi))-self.center

class GAM:
    """Gaussian P-spline GAM on log1p(PIR); mean uses training-only smearing."""
    def __init__(self):
        self.bl=Basis(0,4095,7);self.bh=Basis(6,21,6)
        self.bx=Basis(0,11,9);self.by=Basis(0,3,5)
        pxy=np.kron(self.bx.penalty,np.eye(5))+np.kron(np.eye(9),self.by.penalty)
        plh=np.kron(self.bl.penalty,np.eye(6))+np.kron(np.eye(7),self.bh.penalty)
        # Spatial main effects plus the centered tensor interaction.
        self.penalty=block_diag(np.zeros((2,2)),self.bl.penalty,self.bh.penalty,
                                self.bx.penalty,self.by.penalty,pxy,plh)
    def design(self,light,hour,x,y,weekend,no_light=False):
        light,hour,x,y,weekend=np.broadcast_arrays(light,hour,x,y,weekend)
        l=self.bl(light.ravel());h=self.bh(hour.ravel());bx=self.bx(x.ravel());by=self.by(y.ravel())
        xy=np.einsum('ni,nj->nij',bx,by).reshape(len(l),-1)
        lh=np.einsum('ni,nj->nij',l,h).reshape(len(l),-1)
        if no_light:l=l*0;lh=lh*0
        return np.column_stack([np.ones(len(l)),weekend.ravel(),l,h,bx,by,xy,lh])
    def fit_sufficient(self,xx,xy,lam):
        return solve(xx+lam*self.penalty+1e-7*np.eye(len(xy)),xy,assume_a='pos')

def predict(X,beta,smear):
    return np.maximum(np.exp(np.clip(X@beta,-15,12))*smear-1,0)

def metric(y,p):
    return dict(rmse=float(np.sqrt(np.mean((y-p)**2))),mae=float(np.mean(abs(y-p))),
                r2=float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)))

def fit_gam(a):
    # Regular evaluation lattice. Each hour has total weight 1 regardless of grid density.
    gx=np.linspace(0,11,23);gy=np.linspace(0,3,7);xx,yy=np.meshgrid(gx,gy)
    light,_=spatial.v3.compute_fields(xx,yy,a);pir=spatial.pir_field(xx,yy,a)
    n,m=len(a),xx.size
    h=a.local_hour.to_numpy()+.5
    weekend=(pd.to_datetime(a.local_date).dt.dayofweek>=5).to_numpy().astype(float)
    gam=GAM();X=gam.design(light,h[:,None,None],xx,yy,weekend[:,None,None]);z=np.log1p(pir.ravel())
    dates=a.local_date.to_numpy();days=np.unique(dates)
    mats=[];rhs=[]
    for day in days:
        ix=np.repeat(dates==day,m);xd=X[ix];zd=z[ix]
        mats.append(xd.T@xd/m);rhs.append(xd.T@zd/m)
    mats=np.array(mats);rhs=np.array(rhs)
    # Last four calendar dates are never used in selection or retrospective validation fit.
    ntrain=len(days)-4;train_days=days[:ntrain];hold_days=days[ntrain:]
    train=np.repeat(np.isin(dates,train_days),m);test=~train
    lambdas=[.01,.1,1.,10.,100.];cv=[]
    for lam in lambdas:
        losses=[]
        for d in range(ntrain):
            use=np.arange(ntrain)!=d
            beta=gam.fit_sufficient(mats[:ntrain][use].sum(0),rhs[:ntrain][use].sum(0),lam)
            va=np.repeat(dates==days[d],m)
            losses.append(float(np.mean((X[va]@beta-z[va])**2)))
        cv.append(dict(lambda_=lam,mean_leave_day_out_log_mse=float(np.mean(losses))))
    lam=min(cv,key=lambda q:q['mean_leave_day_out_log_mse'])['lambda_']
    btrain=gam.fit_sufficient(mats[:ntrain].sum(0),rhs[:ntrain].sum(0),lam)
    smear_train=float(np.mean(np.exp(z[train]-X[train]@btrain)))
    held=predict(X[test],btrain,smear_train);truth=pir.ravel()[test]
    report=dict(selected_lambda=lam,selection=cv,train_days=train_days.tolist(),test_days=hold_days.tolist(),
        train_hours=int(train.sum()/m),test_hours=int(test.sum()/m),held_out=metric(truth,held))
    # Same architecture with all light-dependent basis columns disabled.
    X0=gam.design(light,h[:,None,None],xx,yy,weekend[:,None,None],no_light=True)
    zero_cv=[]
    for ll in lambdas:
        losses=[]
        for day in train_days:
            tr=train & ~np.repeat(dates==day,m);va=np.repeat(dates==day,m)
            bb=gam.fit_sufficient(X0[tr].T@X0[tr]/m,X0[tr].T@z[tr]/m,ll)
            losses.append(float(np.mean((X0[va]@bb-z[va])**2)))
        zero_cv.append((float(np.mean(losses)),ll))
    lam0=min(zero_cv)[1]
    b0=gam.fit_sufficient(X0[train].T@X0[train]/m,X0[train].T@z[train]/m,lam0)
    s0=float(np.exp(z[train]-X0[train]@b0).mean())
    report['no_light_selected_lambda']=lam0
    report['no_light_held_out']=metric(truth,predict(X0[test],b0,s0))
    # Reference baseline: each spatial point's training average, no time or light model.
    reference=np.tile(pir[np.isin(dates,train_days)].mean(0),(int(test.sum()/m),1,1)).ravel()
    report['constant_spatial_held_out']=metric(truth,reference)
    held_hours=a.loc[np.isin(dates,hold_days),'hour_utc'].to_numpy()
    pd.DataFrame(dict(hour_utc=np.repeat(held_hours,m),x=np.tile(xx.ravel(),len(held_hours)),
                      y=np.tile(yy.ravel(),len(held_hours)),observed=truth,predicted=held)).to_csv(OUT/'held_out_predictions.csv',index=False)
    # Cross-fitted errors: each date entirely omitted, selected lambda held fixed.
    oof=np.empty_like(pir)
    for d,day in enumerate(days):
        used=np.arange(len(days))!=d;beta=gam.fit_sufficient(mats[used].sum(0),rhs[used].sum(0),lam)
        tr=np.repeat(dates!=day,m);va=np.repeat(dates==day,m)
        smear=float(np.exp(z[tr]-X[tr]@beta).mean())
        oof[dates==day]=predict(X[va],beta,smear).reshape(-1,*xx.shape)
    mse=((pir-oof)**2).mean(0)
    beta=gam.fit_sufficient(mats.sum(0),rhs.sum(0),lam)
    smear=float(np.exp(z-X@beta).mean())
    # Day bootstrap for coefficient uncertainty; all times and spatial cells travel together.
    boot=[]
    for _ in range(160):
        sampled=RNG.integers(0,len(days),len(days))
        boot.append(gam.fit_sufficient(mats[sampled].sum(0),rhs[sampled].sum(0),lam))
    covariance=np.cov(np.array(boot),rowvar=False)
    report.update(full_fit_smearing=smear,coefficient_count=int(len(beta)),fit_grid_shape=list(xx.shape),
                  cross_fitted=metric(pir,oof),bootstrap_days=160,
                  family='Gaussian on log1p(PIR); Duan smearing back-transform; nonnegative clipping',
                  formula='log(1+P) = intercept + weekend + s(L) + s(hour) + s(x) + s(y) + ti(x,y) + ti(L,hour)',
                  spatial_weights='Each reconstructed hour has total weight 1; no independent-grid sample claim')
    np.savez_compressed(OUT/'gam_fit.npz',beta=beta,covariance=covariance,smearing=smear,
                        lambda_=lam,fit_x=gx,fit_y=gy,crossfit_mse=mse,day_matrices=mats,day_rhs=rhs)
    return gam,beta,smear,covariance,(gx,gy,mse),report

def schedule_profile(x,baseline,delta):
    """C1 piecewise quadratic column changes, exactly zero at and left of x=3."""
    knots=np.array([3,4,5,6,7,8,9,11]);values=np.r_[0,delta*1000]
    change=np.zeros_like(x,dtype=float)
    for lo,hi,v0,v1 in zip(knots[:-1],knots[1:],values[:-1],values[1:]):
        t=spatial.v3.base.ease_quadratic((x-lo)/(hi-lo))
        change=np.where((x>lo)&(x<=hi),v0+(v1-v0)*t,change)
    return baseline+change

def period_predict(gam,beta,smear,light,x,y,a,gradient=False):
    p=np.zeros_like(x,dtype=float);g=np.zeros((x.size,len(beta))) if gradient else None
    # Average response predictions over observed hour/weekend contexts in this block.
    groups=a.assign(weekend=(pd.to_datetime(a.local_date).dt.dayofweek>=5).astype(int)).groupby(['local_hour','weekend']).size()
    for (hour,we),n in groups.items():
        X=gam.design(light,hour+.5,x,y,we);eta=np.exp(np.clip(X@beta,-15,12))*smear
        value=np.maximum(eta-1,0);w=n/len(a);p+=w*value.reshape(x.shape)
        if gradient:g+=w*X*(eta*(eta>1))[:,None]
    return (p,g) if gradient else p

def jain(p):
    return float(p.sum()**2/(p.size*np.sum(p*p))) if p.sum()>0 else 0.

def optimize_schedules(a,gam,beta,smear,covariance,msegrid,u):
    dx=np.linspace(0,11,111);dy=np.linspace(0,3,31);xx,yy=np.meshgrid(dx,dy)
    cx,cy=np.meshgrid(np.arange(4.5,9,1),np.array([.5,2.5]))
    full_light,_=spatial.v3.compute_fields(xx,yy,a);full_pir=spatial.pir_field(xx,yy,a)
    data={};rows=[];schedule=[]
    gx,gy,mse=msegrid
    mse_dense=RegularGridInterpolator((gy,gx),mse)(np.column_stack([yy.ravel(),xx.ravel()])).reshape(xx.shape)
    var_correlation=u*full_pir.var(0,ddof=1)
    for name,lo,hi in PERIODS:
        mask=a.local_hour.between(lo,hi-1).to_numpy();aa=a.loc[mask]
        baseline=full_light[mask].mean(0);base_line=baseline[0]
        observed=full_pir[mask].mean(0)
        base_chair=np.broadcast_to(np.interp(cx[0],dx,base_line),cx.shape)
        pred_base=period_predict(gam,beta,smear,base_chair,cx,cy,aa)
        total0=pred_base.sum();cv0=1/jain(pred_base)-1
        # Pointwise observed range plus a 750 ADC trust region around baseline.
        low=np.maximum(full_light[mask,0].min(0),base_line-750)
        high=np.minimum(full_light[mask,0].max(0),base_line+750)
        knots=np.array([4,5,6,7,8,9,11]);ki=(knots*10).astype(int)
        bounds=list(zip((low[ki]-base_line[ki])/1000,(high[ki]-base_line[ki])/1000))
        cache={}
        def evaluate(delta):
            key=tuple(delta)
            if key not in cache:
                profile=schedule_profile(dx,base_line,delta)
                light=np.broadcast_to(np.interp(cx[0],dx,profile),cx.shape)
                pred=period_predict(gam,beta,smear,light,cx,cy,aa)
                cache.clear();cache[key]=(profile,pred)
            return cache[key]
        def objective(delta):
            profile,pred=evaluate(delta)
            return -jain(pred)
        budget=np.trapezoid(base_line[dx>=3],dx[dx>=3])
        def constraints(delta):
            profile,pred=evaluate(delta)
            return np.r_[(pred.sum()-total0)/max(total0,1e-6),
                         (budget-np.trapezoid(profile[dx>=3],dx[dx>=3]))/max(budget,1),
                         (profile-low)/1000,(high-profile)/1000]
        starts=[np.zeros(7)]
        for _ in range(4):
            starts.append(np.array([RNG.uniform(max(l,-.20),min(h,.20)) for l,h in bounds]))
        candidates=[(objective(np.zeros(7)),np.zeros(7),'baseline feasible')]
        solver=[]
        for start in starts:
            res=minimize(objective,start,method='SLSQP',bounds=bounds,
                         constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=220,ftol=1e-9))
            feasible=float(constraints(res.x).min())>=-1e-6
            solver.append(dict(success=bool(res.success),feasible=feasible,message=str(res.message),objective=float(res.fun)))
            if feasible:candidates.append((float(res.fun),res.x.copy(),str(res.message)))
        _,delta,status=min(candidates,key=lambda q:q[0])
        opt_line,pred_chair=evaluate(delta);opt=np.broadcast_to(opt_line,xx.shape).copy()
        pred,grad=period_predict(gam,beta,smear,opt,xx,yy,aa,gradient=True)
        pred0=period_predict(gam,beta,smear,baseline,xx,yy,aa)
        # Preserve the reconstructed doorway exactly. No light control exists there.
        door=xx<=3;pred[door]=observed[door];pred0[door]=observed[door];grad[door.ravel()]=0
        var_fit=np.maximum(np.einsum('ij,jk,ik->i',grad,covariance,grad),0).reshape(xx.shape)
        variance=np.maximum(var_correlation,mse_dense)+var_fit
        sd=np.sqrt(variance);lower=np.maximum(pred-sd,0);upper=pred+sd
        data[name]=dict(light_baseline=baseline,light_optimized=opt,pir_baseline=pred0,pir_predicted=pred,
                        pir_observed_mean=observed,pir_lower_1sd=lower,pir_upper_1sd=upper,
                        variance=variance,variance_correlation=var_correlation,variance_fit=var_fit)
        rows.append(dict(period=name,hours=int(mask.sum()),baseline_uniformity=jain(pred_base),
                         scenario_uniformity=jain(pred_chair),baseline_chair_mean=float(pred_base.mean()),
                         scenario_chair_mean=float(pred_chair.mean()),baseline_cv2=cv0,scenario_cv2=1/jain(pred_chair)-1,
                         light_area_baseline_adc=budget,light_area_scenario_adc=float(np.trapezoid(opt_line[dx>=3],dx[dx>=3])),
                         mean_uncertainty_sd_chairs=float(sd[np.ix_([5,25],np.arange(45,90,10))].mean()),
                         constraint_min=float(constraints(delta).min()),solver=solver,status=status))
        for x,di in zip(knots,delta):
            i=int(x*10);schedule.append(dict(period=name,x=float(x),baseline_adc=float(base_line[i]),
                                            scenario_adc=float(opt_line[i]),change_adc=float(di*1000)))
        assert np.max(abs(opt[:,dx<=3]-baseline[:,dx<=3]))==0
        assert np.ptp(opt,axis=0).max()<1e-10
        assert constraints(delta).min()>-1e-6
        assert np.isfinite(variance).all() and variance.min()>=0
        print('Scenario',name,'Jain',rows[-1]['baseline_uniformity'],rows[-1]['scenario_uniformity'],flush=True)
    arrays={'x':dx,'y':dy}
    for k,v in data.items():
        for field,values in v.items():arrays[k.replace('–','_')+'_'+field]=values
    np.savez_compressed(OUT/'scenario_fields.npz',**arrays)
    pd.DataFrame(schedule).to_csv(OUT/'four_period_light_inputs.csv',index=False)
    pd.DataFrame([{k:v for k,v in row.items() if k!='solver'} for row in rows]).to_csv(OUT/'scenario_summary.csv',index=False)
    return rows

def main():
    source=ROOT/'spatial_model_v5/all_hourly_inputs.csv'
    a=pd.read_csv(source);a=a[a.quality_ge54 & a.local_hour.between(6,20)].reset_index(drop=True)
    assert len(a)==185 and a.local_date.nunique()==14 and a.hour_utc.is_unique
    xx,yy=np.meshgrid(np.arange(.5,11,1),np.arange(.5,3,1))
    light,_=spatial.v3.compute_fields(xx,yy,a);pir=spatial.pir_field(xx,yy,a)
    print('Correlation analysis:',len(a),'hours',flush=True)
    rows,rcell,adjustment=correlation_analysis(a,light,pir,xx,yy)
    print('Fitting penalized spline GAM',flush=True)
    gam,beta,smear,cov,mse,validation=fit_gam(a)
    print('Held-out metrics',validation['held_out'],'no light',validation['no_light_held_out'],flush=True)
    scenarios=optimize_schedules(a,gam,beta,smear,cov,mse,rows[0]['uncertainty_index'])
    report=dict(hours=len(a),days=int(a.local_date.nunique()),dates=[a.local_date.min(),a.local_date.max()],
        timezone='America/New_York (EST)',time_window='06:00 <= local time < 21:00',
        correlation_grid='33 equal-area cell-center values (11 x 3), not 33 independent sensors',
        correlations=rows,cell_and_clock_hour_adjusted_r=adjustment,gam=validation,scenarios=scenarios,
        uncertainty_definition='U=1-r_within^2; Vcorr(x,y)=U*Var_time(PIR(x,y)); V=max(Vcorr,day-crossfit MSE)+day-bootstrap delta-method model variance',
        envelope='Predicted PIR +/- 1 model SD, lower truncated at 0; heuristic envelope, not a calibrated confidence/prediction interval',
        optimization='Maximize Jain index over the ten chair cells, subject to the original light-range and total-activity constraints; no soft penalties',
        chair_region='10 cells: x=4.5,5.5,6.5,7.5,8.5; y=0.5,2.5. Table and doorway excluded from uniformity objective.',
        constraints=['Predicted chair activity total cannot decrease','Integrated indoor light ADC cannot increase (not an energy metric)',
                     'Each x stays in the observed block-specific range and within +/-750 ADC of baseline',
                     'Doorway light and PIR are fixed; light is constant along y; quadratic changes along x'],
        limitations=['One functioning PIR; K02 and K04 are reconstructed, so the field is mostly one temporal signal.',
                     'Existing light control responds to activity. Association does not identify the effect of changing light.',
                     'Day holdout tests prediction of the reconstructed field only, not real occupancy or causal response.',
                     'Uniformity is not headcount or utilization; reported gains are constrained model scenarios.',
                     'Total-light ADC targets are not actuator commands; daylight and fixture-response calibration are absent.',
                     'Spline and Gaussian prior uncertainty, imputation uncertainty, and causal uncertainty are not fully quantified.',
                     'SLSQP multi-start returns the best feasible tested solution, not a certified global optimum.'],
        door_adjustment=spatial.CONFIG['pir']['door_adjustment'],
        reproducibility=dict(seed=SEED,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                             model='v5_door_time_weighted',raw_files_modified=False),
        references=['https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html',
                    'https://www.stat.math.ethz.ch/R-manual/R-devel/library/mgcv/html/gam.html',
                    'https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html',
                    'https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html'])
    (OUT/'results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('Saved',OUT/'results.json',flush=True)

if __name__=='__main__':main()
