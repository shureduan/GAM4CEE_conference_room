import json,subprocess,sys
from pathlib import Path
import numpy as np
import pytest
from room_gam.model import RoomGAM,InputError,sensor_light_field

ROOT=Path(__file__).resolve().parents[1]
LIGHT={"kind":"sensors","unit":"adc","K01":3450,"K02":1800,"K04":3600}
TIME="2026-11-23T13:00:00-05:00"

@pytest.fixture(scope="module")
def model():return RoomGAM()

def test_matches_original_gam(model):
    f=json.loads((ROOT/'tests/fixtures/legacy_core.json').read_text())
    p,v=model.predict_points(**{k:np.array(value) for k,value in f['inputs'].items()})
    np.testing.assert_allclose(p,f['pir_index'],rtol=2e-10,atol=1e-10)
    assert (v>=0).all()

def test_matches_original_light():
    for f in json.loads((ROOT/'tests/fixtures/legacy_light.json').read_text()):
        np.testing.assert_allclose(sensor_light_field(np.array(f['x']),*f['sensors']),f['light'],atol=1e-10)

def test_grid_orientation_normalization_and_bounds(model):
    r=model.predict(LIGHT,TIME)
    assert r['grid']['shape']==[3,11] and r['grid']['y']==[.5,1.5,2.5]
    p=np.array(r['pir_index']);u=r['uncertainty']
    assert p.shape==(3,11) and p.min()>=0 and np.isfinite(p).all()
    assert np.isclose(np.sum(r['activity_share']),1)
    np.testing.assert_allclose(u['upper_1sd'],p+np.array(u['sd']))
    np.testing.assert_allclose(u['lower_1sd'],np.maximum(p-np.array(u['sd']),0))
    assert u['display_offset']==0 and 0<r['summary']['chair_uniformity']<=1

def test_dense_and_cell_centers_agree(model):
    cells=model.predict(LIGHT,TIME);dense=model.predict(LIGHT,TIME,'dense')
    assert dense['grid']['shape']==[31,111]
    assert np.isclose(np.sum(dense['activity_share']),1)
    for field in ['pir_index','light_adc']:
        np.testing.assert_allclose(np.array(dense[field])[np.ix_([5,15,25],np.arange(5,111,10))],cells[field],atol=1e-10)
    assert np.isclose(cells['summary']['chair_uniformity'],dense['summary']['chair_uniformity'])

def test_light_time_and_doorway_effects(model):
    a=model.predict(LIGHT,TIME);b=model.predict({**LIGHT,'K01':1800,'K04':1700},TIME)
    pa,pb=np.array(a['pir_index']),np.array(b['pir_index'])
    np.testing.assert_allclose(pa[:,:3],pb[:,:3],atol=0)
    assert not np.allclose(pa[:,4:],pb[:,4:])
    c=model.predict(LIGHT,"2026-11-23T08:00:00-05:00")
    assert not np.allclose(a['pir_index'],c['pir_index'])

def test_timezone_equivalence_and_hour_bin(model):
    a=model.predict(LIGHT,TIME);b=model.predict(LIGHT,"2026-11-23T18:59:00Z")
    np.testing.assert_array_equal(a['pir_index'],b['pir_index'])
    assert a['effective_local_hour']==13.5 and not a['weekend']
    summer=model.predict(LIGHT,"2026-07-06T17:00:00Z")
    assert summer['effective_local_hour']==13.5
    assert model.predict(LIGHT,"2026-11-28T13:00:00-05:00")['weekend']

@pytest.mark.parametrize('time',["2026-11-23T05:59:00-05:00","2026-11-23T21:00:00-05:00","2026-11-23T13:00:00","invalid"])
def test_unsupported_times(model,time):
    with pytest.raises(InputError):model.predict(LIGHT,time)

def test_supported_time_edges(model):
    assert model.predict(LIGHT,"2026-11-23T06:00:00-05:00")['effective_local_hour']==6.5
    assert model.predict(LIGHT,"2026-11-23T20:59:59-05:00")['effective_local_hour']==20.5

def test_direct_grid_measurements_are_preserved(model):
    arr=(np.arange(33).reshape(3,11)*80).tolist()
    r=model.predict({'kind':'grid','unit':'adc','values':arr},TIME)
    np.testing.assert_array_equal(r['light_adc'],arr)
    assert not r['input_processing']['corridor_floor_applied']
    dense=model.predict({'kind':'grid','unit':'adc','values':arr},TIME,'dense')
    np.testing.assert_allclose(np.array(dense['light_adc'])[np.ix_([5,15,25],np.arange(5,111,10))],arr)

@pytest.mark.parametrize('value',[-1,4096,float('nan'),float('inf'),True,'3450',[3450]])
def test_bad_light_rejected(model,value):
    with pytest.raises(InputError):model.predict({**LIGHT,'K01':value},TIME)

def test_low_k02_is_explicit(model):
    r=model.predict({**LIGHT,'K02':650},TIME)
    assert r['input_processing']['corridor_floor_applied']
    assert np.min(np.array(r['light_adc'])[:,:3])>=1500

@pytest.mark.parametrize('hour',[6,9,12,13,14,17,18,20])
def test_adjusted_hourly_doorway_matches_source(model,hour):
    fixture=json.loads((ROOT/'tests/fixtures/door_reference.json').read_text())
    result=model.predict(LIGHT,f'2026-11-23T{hour:02d}:00:00-05:00','dense')
    expected=fixture['amplitude_at_0_2'][fixture['hours'].index(hour)]
    np.testing.assert_allclose(result['pir_index'][20][0],expected,rtol=1e-12)

def test_doorway_adjustment_and_correlation_metadata():
    metadata=json.loads((ROOT/'room_gam/artifacts/metadata.json').read_text())
    rule=metadata['doorway_adjustment']
    assert rule['overall_factor']==0.6
    assert rule['peak_windows']==[['12:00','14:00'],['17:30','18:30']]
    assert rule['combined_peak_factor']==0.6 and rule['combined_other_factor']==0.24
    assert np.isclose(metadata['uncertainty_index'],1-metadata['within_cell_correlation']**2)

def test_cli(tmp_path):
    target=tmp_path/'response.json'
    subprocess.run([sys.executable,'-m','room_gam.cli',str(ROOT/'examples/request.json'),'--output',str(target)],cwd=ROOT,check=True)
    assert json.loads(target.read_text())['grid']['shape']==[3,11]
