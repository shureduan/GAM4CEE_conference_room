import json
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
from room_gam.server import app

CLIENT=TestClient(app)
REQUEST=json.loads((Path(__file__).resolve().parents[1]/'examples/request.json').read_text())

def test_api_prediction_and_assets():
    assert CLIENT.get('/health').status_code==200
    assert CLIENT.get('/docs').status_code==200
    assert CLIENT.get('/demo/').status_code==200
    assert CLIENT.get('/demo/app.js').status_code==200
    response=CLIENT.post('/predict',json=REQUEST)
    assert response.status_code==200
    body=response.json();assert body['grid']['shape']==[3,11]
    assert np.isclose(np.sum(body['activity_share']),1)

@pytest.mark.parametrize('patch',[{'timestamp':'2026-11-23T13:00:00'},{'timestamp':'2026-11-23T23:00:00-05:00'},{'grid':'huge'},{'unexpected':True}])
def test_request_errors(patch):
    assert CLIENT.post('/predict',json={**REQUEST,**patch}).status_code==422

@pytest.mark.parametrize('patch',[{'unit':'lux'},{'K01':-1},{'K01':5000},{'K01':True},{'K01':'3450'},{'K05':20}])
def test_sensor_errors(patch):
    r={**REQUEST,'light':{**REQUEST['light'],**patch}}
    assert CLIENT.post('/predict',json=r).status_code==422

def test_nonfinite_json_is_rejected():
    raw=json.dumps(REQUEST).replace('3450','NaN')
    assert CLIENT.post('/predict',content=raw,headers={'Content-Type':'application/json'}).status_code==422

def test_missing_sensor_and_grid_shape():
    light=dict(REQUEST['light']);del light['K04']
    assert CLIENT.post('/predict',json={**REQUEST,'light':light}).status_code==422
    assert CLIENT.post('/predict',json={**REQUEST,'light':{'kind':'grid','values':[[1,2]]}}).status_code==422

def test_local_frontend_cors():
    r=CLIENT.options('/predict',headers={'Origin':'http://localhost:5173','Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'Content-Type'})
    assert r.status_code==200 and r.headers['access-control-allow-origin']=='http://localhost:5173'
