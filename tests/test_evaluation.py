"""Offline evaluation tests, using the earlier training package's synthetic fixture."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sustainable_building_energy_management.processing.data_preprocessing import EVALUATION, TARGETS
from sustainable_building_energy_management.evaluation.model_evaluation import classification_summary, scores, daily_scores
from sustainable_building_energy_management.evaluation.financial_enviromental_impact_evaluation import (
    build_ledger, summarize_ledger, PRIMARY, REDUCED, POINT, BOUNDARY)


def test_confusion_metrics():
    actual = [0,0,0,1,1,1,1]
    predicted = [0,1,0,0,1,1,1]
    result = classification_summary(pd.DataFrame([dict(asset='Office',TN=2,FP=1,FN=1,TP=3)]),['asset']).iloc[0]
    np.testing.assert_allclose(result[['accuracy','precision','recall','f1']].astype(float),
        [accuracy_score(actual,predicted),precision_score(actual,predicted),recall_score(actual,predicted),f1_score(actual,predicted)])


def test_forecast_missing_and_constant():
    result = scores([1.,2.,np.nan,4.],[1.,3.,100.,np.nan])
    assert result['n']==2 and result['mae']==.5 and result['coverage']==.5
    assert np.isnan(scores([2.,2.],[2.,3.])['r2'])
    for date, end, quarters in [('2023-03-26','2023-03-27',92),('2023-10-29','2023-10-30',100)]:
        index = pd.date_range(date,end,tz='Europe/Berlin',freq='15min',inclusive='left').tz_convert('UTC')
        assert len(index)==quarters
        y = pd.Series(1.,index=index)
        assert daily_scores(y,y+1)['daily_mae_kwh']==quarters/4
        assert daily_scores(y.iloc[:-1],(y+1).iloc[:-1])['complete_days']==0


def test_shared_grid_cap_and_missing_factors():
    index = EVALUATION[:4].rename('timestamp')
    grid = pd.DataFrame(dict(net_kwh=[2.,-1.,2.,2.],price_eur_kwh=[-.2,.1,np.nan,.2],
                             carbon_kg_kwh=[.4,.4,.4,.4]),index=index)
    frames = {t:pd.DataFrame({POINT:[.5]*4,BOUNDARY:[.25]*4,'accounting_eligible':True},index=index) for t in TARGETS}
    frames['pv_kw'].loc[index[-1],'accounting_eligible']=False
    ledger = build_ledger(frames,grid)
    site,annual,monthly,assets,asset_monthly,sensitivity,coverage,checks = summarize_ledger(ledger)
    main = site.loc[site.scenario.eq(PRIMARY)]
    np.testing.assert_allclose(main.capped_kwh,[2.,0.,2.,np.nan],equal_nan=True)
    np.testing.assert_allclose(main.cost_eur,[-.4,0.,np.nan,np.nan],equal_nan=True)
    pv = ledger.loc[ledger.scenario.eq(PRIMARY)&ledger.target.eq('pv_kw')]
    np.testing.assert_allclose(pv.allocated_kwh,[.5,0.,.5,np.nan],equal_nan=True)
    assert checks.passed.all()
    assert annual.set_index('scenario').loc[REDUCED,'capped_kwh'] <= main.capped_kwh.sum()


# Reuse the fixture in the existing tests/test_training.py.
from test_training import prepared, replay  # noqa: E402,F401


def test_full_evaluation(prepared, replay):
    from sustainable_building_energy_management.training.anomaly_detection import fit_anomalies
    from sustainable_building_energy_management.evaluation import evaluate_models, evaluate_impact, final_evaluation
    data = dict(prepared)
    data['corrected_panel'] = pd.DataFrame({'net_kw':8.},index=prepared['raw_panel'].index)
    prices = EVALUATION.floor('h').unique()
    data['external_tables'] = {'electricity_prices':pd.DataFrame({'timestamp':prices,'price_eur_kwh':.15}),
        'carbon_intensity':pd.DataFrame({'timestamp':EVALUATION,'carbon_kg_kwh':.4})}
    anomalies = fit_anomalies(data,replay)
    models = evaluate_models(data,{'forecasting':replay,'anomaly_detection':anomalies})
    impact = evaluate_impact(data,anomalies,models)
    tables,summary = final_evaluation(models,impact)
    assert len(models['classification_selected'])==4
    assert len(models['forecast_metrics'])==12
    assert set(tables['asset_scorecard.csv'].target)==set(TARGETS)
    assert summary['evaluated_intervals']>0 and 0<=summary['f1']<=1
    assert impact['accounting_reconciliation.csv'].passed.all()
    assert tables['verification.csv'].passed.all()
    assert set(impact['asset_summary.csv'].query('scenario == @PRIMARY').target)==set(TARGETS)
    assert np.isclose(summary['grid_associated_co2_kg'],summary['potential_grid_import_reduction_kwh']*.4)
    assert np.isclose(summary['wholesale_cost_eur'],summary['potential_grid_import_reduction_kwh']*.15)


@pytest.mark.skipif(os.environ.get('CHECK_NOTEBOOK_PARITY')!='1',reason='Optional comparison after complete local pipeline run')
def test_saved_notebook_parity():
    root = Path.cwd()/'artifacts'
    application, notebook = root/'application_runs',root/'notebook_runs'
    for a,n,keys,columns in [
        ('evaluation/forecast_metrics.csv','ml_forecasting/forecast_metrics.csv',['target','role','cohort'],['n','mae','rmse','r2','daily_mae_kwh']),
        ('evaluation/classification_selected.csv','anomaly_detection/classification_selected.csv',['asset'],['TN','FP','FN','TP','accuracy','precision','recall','f1']),
        ('financial_environmental/site_summary.csv','financial_environmental/site_summary.csv',['scenario'],['potential_kwh','capped_kwh','cost_eur','carbon_kg','eligible_quarters']),
        ('financial_environmental/asset_summary.csv','financial_environmental/asset_summary.csv',['scenario','target'],['potential_kwh','allocated_kwh','cost_eur','carbon_kg'])]:
        x = pd.read_csv(application/a).set_index(keys).sort_index()[columns]
        y = pd.read_csv(notebook/n).set_index(keys).sort_index()[columns]
        pd.testing.assert_frame_equal(x,y,check_dtype=False,rtol=1e-5,atol=2e-4)


def test_manifest_lineage(tmp_path):
    """Verify actual manifest/checksum logic without Parquet or a cloud request."""
    import hashlib
    import json
    from sustainable_building_energy_management.processing.data_preprocessing import PV_WEATHER_SCREEN, sha256
    from sustainable_building_energy_management.training import publish_stage
    from sustainable_building_energy_management.evaluation import verify_upstream
    runs = tmp_path/'artifacts/application_runs'
    data = pd.DataFrame({'value':[1]})
    p = publish_stage(runs/'processing',{'table.csv':data},{},{},
                      pv_weather_screen=PV_WEATHER_SCREEN,source_sha256={})
    p_hash = sha256(runs/'processing/manifest.json')
    fc = dict(choices={t:'reference' for t in TARGETS},feature_order={},model_params={},updates={},pv_weather_screen=PV_WEATHER_SCREEN)
    receipt = dict(choices=fc['choices'],features={},params={},updates={},pv_weather_screen=PV_WEATHER_SCREEN)
    fc['selection_sha256'] = hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()
    fm = publish_stage(runs/'forecasting',{'table.csv':data},{'forecast_configuration.json':fc},{},
                       processing_manifest_sha256=p_hash,selection_sha256=fc['selection_sha256'])
    f_hash = sha256(runs/'forecasting/manifest.json')
    cards = {t:dict(target=t,name='detector') for t in TARGETS}
    ac = dict(detector_specs=cards,impact_assets=TARGETS,forecast_choices=fc['choices'],pv_weather_screen=PV_WEATHER_SCREEN)
    ac['selection_sha256'] = hashlib.sha256(json.dumps(dict(cards=cards,impact_assets=TARGETS),sort_keys=True).encode()).hexdigest()
    am = publish_stage(runs/'anomaly_detection',{'table.csv':data},{'anomaly_configuration.json':ac},{},
                       processing_manifest_sha256=p_hash,forecast_manifest_sha256=f_hash,
                       forecast_selection_sha256=fc['selection_sha256'],selection_sha256=ac['selection_sha256'])
    prepared_result = {'manifest':p}
    trained_result = {'forecasting':dict(manifest=fm,configuration=fc),
                      'anomaly_detection':dict(manifest=am,configuration=ac,states={t:{'card':cards[t]} for t in TARGETS})}
    assert len(verify_upstream(tmp_path,prepared_result,trained_result))==3
    (runs/'processing/table.csv').write_text('changed',encoding='utf-8')
    with pytest.raises(ValueError,match='checksum mismatch'):
        verify_upstream(tmp_path,prepared_result,trained_result)
