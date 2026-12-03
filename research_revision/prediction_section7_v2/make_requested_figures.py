#!/usr/bin/env python3
"""Render the three revised poster assets from v5 data and the exported GAM."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import numpy as np
import pandas as pd
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'12778-spatial-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
REPO = ROOT.parent/'GAM4CEE_conference_room'
FIG = OUT/'figures'
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(REPO))
from room_gam import RoomGAM
spec = importlib.util.spec_from_file_location('door_adjusted', ROOT/'spatial_model_v5/build_door_adjusted.py')
spatial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spatial)
RESULTS = json.loads((OUT/'results.json').read_text())
NAVY, UPPER, LOWER = '#142D49', '#8ACCE7', '#477FA6'
OFFSET = 90.


def style():
    for suffix in ('', ' Bold', ' Italic', ' Bold Italic'):
        path = Path('/System/Library/Fonts/Supplemental')/f'Times New Roman{suffix}.ttf'
        if path.exists():
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({'font.family':'Times New Roman', 'font.size':9,
                         'mathtext.fontset':'stix', 'svg.fonttype':'path',
                         'savefig.facecolor':'white'})


def save(fig, name):
    for ext in ('png','svg'):
        fig.savefig(FIG/f'{name}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)


def reconstruction():
    data=np.load(ROOT/'spatial_model_v5/display_fields.npz')
    v4=spatial.v4
    # Preserve the established panel proportions; only use v5 PIR values.
    original_save=v4.save
    def requested_save(fig, name, vector=False):
        if name=='00_Five_Panel_Chair_Row_Composite':
            save(fig,'01_Spatial_Reconstruction')
        else:
            plt.close(fig)
    v4.save=requested_save
    v4.figures(data['x'],data['y'],data['light_mean'],data['light_afternoon'],data['pir_mean'])
    v4.save=original_save


def example():
    source=ROOT/'spatial_model_v5/all_hourly_inputs.csv'
    all_rows=pd.read_csv(source)
    candidates=all_rows.loc[all_rows.quality_ge54 & all_rows.stable_244 &
                            all_rows.local_hour.between(6,20) & all_rows.K01_pir_rate.gt(0)].copy()
    median=float(candidates.K01_pir_rate.median())
    candidates['median_distance']=abs(candidates.K01_pir_rate-median)
    selected=candidates.sort_values(['median_distance','hour_utc']).iloc[:1]
    row=selected.iloc[0]
    request={'timestamp':pd.Timestamp(row.hour_local).isoformat(), 'grid':'cells',
             'light':{'kind':'sensors','unit':'adc',
                      **{k:float(row[f'{k}_adc_raw']) for k in ('K01','K02','K04')}}}
    prediction=RoomGAM().predict(**request)
    xx,yy=np.meshgrid(prediction['grid']['x'],prediction['grid']['y'])
    arrays={'light':np.array(prediction['light_adc']),
            'prediction':np.array(prediction['pir_index']),
            'sd':np.array(prediction['uncertainty']['sd']),
            'label':spatial.pir_field(xx,yy,selected)[0]}
    folder=OUT/'vertical_example'
    folder.mkdir(exist_ok=True)
    provenance={
        'timestamp':request['timestamp'],'model_version':prediction['model_version'],
        'selection':'Median nonzero K01 activity among stable-placement qualifying hours; earliest timestamp breaks ties. Selection does not use prediction error.',
        'candidate_hours':len(candidates),'median_nonzero_K01_rate':median,
        'example_kind':'Fitted-data illustration, not an independent test',
        'label':'v5 reconstructed PIR activity index',
        'cell_rmse':float(np.sqrt(np.mean((arrays['prediction']-arrays['label'])**2))),
        'cell_mae':float(np.mean(abs(arrays['prediction']-arrays['label']))),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    for name,value in [('input',request),('prediction',prediction),('provenance',provenance)]:
        (folder/f'{name}.json').write_text(json.dumps(value,indent=2)+'\n')
    np.savez_compressed(folder/'fields.npz',**arrays)
    return arrays,request


def axes3d(ax, label, maximum, pir=False):
    ax.set(xlim=(0,11),ylim=(0,3),zlim=(0,maximum))
    ax.set_xticks([0,3,6,9,11]);ax.set_yticks([0,3])
    ax.set_xlabel('x',labelpad=-7,fontsize=8)
    ax.set_ylabel('y',labelpad=-10,fontsize=8)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel(label,rotation=90,labelpad=0,fontsize=8)
    ax.tick_params(labelsize=7,pad=-2)
    ax.set_zticks([10,50,90,130,170] if pir else [0,1500,3000])
    ax.set_box_aspect((11,3,6.1 if pir else 5.1))
    ax.view_init(24,-64)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_facecolor((.98,.98,.98,.25))
        axis._axinfo['grid']['color']=(.77,.79,.81,.5)
        axis._axinfo['grid']['linewidth']=.6


def quads(x,y,z):
    v=np.stack([x,y,z],axis=-1)
    return np.stack([v[:-1,:-1],v[:-1,1:],v[1:,1:],v[1:,:-1]],axis=2).reshape(-1,4,3)


def uncertainty_surface(ax,x,y,pred,sd,zmax):
    xx,yy=np.meshgrid(x,y)
    faces=[];rgba=[]
    for z,color,alpha in [(pred-sd,LOWER,.31),(pred,NAVY,.86),(pred+sd,UPPER,.28)]:
        q=quads(xx[::2,::2],yy[::2,::2],(z+OFFSET)[::2,::2])
        faces.append(q)
        rgba.extend([colors.to_rgba(color,alpha)]*len(q))
    collection=Poly3DCollection(np.concatenate(faces),facecolors=np.array(rgba),
                                edgecolors='none',linewidths=0,zsort='average')
    collection.set_rasterized(True)
    ax.add_collection3d(collection)
    for z,color in [(pred-sd,'#3D7096'),(pred,NAVY),(pred+sd,'#6AAECE')]:
        for iy in (0,15,30):
            ax.plot(xx[iy],yy[iy],z[iy]+OFFSET,color=color,lw=.55,alpha=.85)
        for ix in (0,-1):
            ax.plot(xx[:,ix],yy[:,ix],z[:,ix]+OFFSET,color=color,lw=.5,alpha=.85)
    axes3d(ax,'PIR index + 90',zmax,pir=True)
    ax.plot([0,11],[3,3],[90,90],color='#7B8994',ls=(0,(3,3)),lw=.5)
    assert np.allclose((pred+sd+OFFSET)-(pred+OFFSET),sd)
    assert (pred-sd+OFFSET).min()>0


def combined():
    arrays,request=example()
    data=np.load(OUT/'scenario_fields.npz')
    x,y=data['x'],data['y'];xx,yy=np.meshgrid(x,y)
    fig=plt.figure(figsize=(18,6),facecolor='white')
    stamp=pd.Timestamp(request['timestamp'])
    fig.text(.110,.968,'Light-to-PIR Example',ha='center',fontsize=12,fontweight='bold')
    fig.text(.110,.935,f'{stamp:%d %b %Y} | {stamp.hour:02d}:00–{stamp.hour+1:02d}:00 EST',
             ha='center',fontsize=9)
    vmax=float(np.ceil(max(arrays['prediction'].max(),arrays['label'].max())/2)*2)
    sdmax=float(np.ceil(arrays['sd'].max()/10)*10)
    settings=[('light','a  Input: light (ADC)','viridis',4095,[0,2000,4095]),
              ('prediction','b  Prediction: PIR activity index','Blues',vmax,[0,vmax/2,vmax]),
              ('sd','c  Uncertainty: model SD','Purples',sdmax,[0,sdmax/2,sdmax]),
              ('label','d  Label: reconstructed PIR','Blues',vmax,[0,vmax/2,vmax])]
    for i,(key,title,cmap,limit,ticks) in enumerate(settings):
        bottom=.755-i*.195
        ax=fig.add_axes([.022,bottom,.174,.142])
        mesh=ax.pcolormesh(np.arange(12),np.arange(4),arrays[key],cmap=cmap,
                          vmin=0,vmax=limit,edgecolors='white',linewidth=.4)
        ax.set(xlim=(0,11),ylim=(0,3),aspect='equal')
        ax.set_xticks([0,3,6,9,11]);ax.set_yticks([0,3])
        ax.set_ylabel('y',rotation=0,labelpad=4,fontsize=8)
        ax.tick_params(labelsize=8,length=2,pad=1)
        if i<3:ax.set_xticklabels([])
        else:ax.set_xlabel('x',fontsize=8,labelpad=-1)
        for spine in ax.spines.values():spine.set_linewidth(.6)
        fig.text(.022,bottom+.151,title,ha='left',fontsize=10,fontweight='bold')
        cb=fig.colorbar(mesh,cax=fig.add_axes([.203,bottom,.006,.142]),ticks=ticks)
        cb.ax.tick_params(labelsize=8,length=2,pad=2);cb.outline.set_linewidth(.6)
    fig.text(.115,.085,'Prediction and label share a scale.',ha='center',fontsize=8)
    fig.text(.115,.062,'Fitted-data example; SD is uncalibrated.',ha='center',fontsize=8)

    formula=(r'Objective: $L_t^{*}=\operatorname{arg\,max}_{L\in\mathcal{F}_t}'
             r'\;J\!\left(\widehat{P}(L,t)\right)$'
             '   (Jain uniformity over 10 chair cells)')
    fig.text(.622,.965,formula,ha='center',va='center',fontsize=12)
    periods=['06–10','10–14','14–18','18–21']
    upper_max=max((data[p.replace('–','_')+'_pir_predicted']+
                   np.sqrt(data[p.replace('–','_')+'_variance'])).max()+OFFSET for p in periods)
    zmax=max(185,float(np.ceil(upper_max/20)*20))
    for i,period in enumerate(periods):
        stem=period.replace('–','_');left=.251+i*.185
        light=data[stem+'_light_optimized']
        ax=fig.add_axes([left,.535,.175,.35],projection='3d')
        surface=ax.plot_surface(xx,yy,light,cmap='viridis',vmin=0,vmax=4095,
                                rcount=31,ccount=111,linewidth=0,antialiased=True)
        surface.set_rasterized(True)
        axes3d(ax,'Light (ADC)',4200)
        ax.set_title(f'{period} EST\nLight target scenario',fontsize=10,pad=6)
        ax=fig.add_axes([left,.125,.175,.37],projection='3d')
        uncertainty_surface(ax,x,y,data[stem+'_pir_predicted'],np.sqrt(data[stem+'_variance']),zmax)
        ax.set_title('PIR and uncertainty envelope',fontsize=9.2,pad=2)
    fig.legend(handles=[Patch(facecolor=NAVY,label='Predicted PIR'),
                        Patch(facecolor=UPPER,alpha=.55,label=r'Upper: $P+\sigma$'),
                        Patch(facecolor=LOWER,alpha=.55,label=r'Lower: $P-\sigma$ (unclipped)')],
               loc='lower center',bbox_to_anchor=(.622,.042),ncol=3,frameon=False,fontsize=9,
               handlelength=1.8,columnspacing=1.6)
    fig.text(.622,.022,'PIR surfaces: +90 display offset; ±1 model SD, not a calibrated interval.',
             ha='center',fontsize=8,color='#455360')
    save(fig,'02_Prediction_Example_and_Optimal_Light')
    return {'example_timestamp':request['timestamp'],'display_offset':OFFSET,
            'envelope':'Signed P +/- SD, displayed at +90; API bounds remain nonnegative',
            'objective':RESULTS['optimization'],'zmax':zmax}


def correlation_table():
    # Preserve the pasted table's two rows, columns, rules and formula.
    row=RESULTS['correlations'][0]
    with plt.rc_context({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans'}):
        fig=plt.figure(figsize=(16,1.53),facecolor='white')
        ax=fig.add_axes([.012,.025,.976,.95]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        for y,lw in [( .975,1.35),(.72,.8),(.025,1.35)]:
            ax.plot([0,1],[y,y],color='black',lw=lw,clip_on=False)
        for x,label in [(.012,'Quantity'),(.31,'Calculation'),(.74,'Value')]:
            ax.text(x,.85,label,fontweight='bold',fontsize=13.5,va='center')
        ax.text(.012,.53,'Within-cell Pearson correlation',fontsize=13,va='center')
        ax.text(.31,.53,r'$r=\sum_{t,c}\widetilde{L}_{tc}\widetilde{P}_{tc}\,/\,'
                r'\sqrt{\left(\sum_{t,c}\widetilde{L}_{tc}^{\,2}\right)'
                r'\left(\sum_{t,c}\widetilde{P}_{tc}^{\,2}\right)}$',fontsize=15,va='center')
        ax.text(.74,.53,rf'$\mathbf{{{row["pearson_within_cell"]:.3f}}}$'
                f'  (95% CI: {row["within_ci_low"]:.3f}–{row["within_ci_high"]:.3f})',
                fontsize=13,va='center')
        ax.text(.012,.205,'Uncertainty index',fontsize=13,va='center')
        ax.text(.31,.205,r'$U=1-r^2$',fontsize=15,va='center')
        ax.text(.74,.205,rf'$\mathbf{{{row["uncertainty_index"]:.3f}}}$'+'  (dimensionless)',
                fontsize=13,va='center')
        save(fig,'03_Correlation_Uncertainty_Table')


def main():
    style()
    reconstruction()
    details=combined()
    correlation_table()
    details.update({'model_version':'2026-12-03-v5-gam-2',
                    'reconstruction':'v5_door_time_weighted',
                    'correlation':RESULTS['correlations'][0],
                    'door_adjustment':RESULTS['door_adjustment'],
                    'scenario_source_sha256':hashlib.sha256((OUT/'scenario_fields.npz').read_bytes()).hexdigest()})
    (FIG/'provenance.json').write_text(json.dumps(details,indent=2)+'\n')
    print(json.dumps(details,indent=2))


if __name__=='__main__':
    main()
