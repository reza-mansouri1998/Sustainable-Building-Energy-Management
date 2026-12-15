"""Evaluation stage called by the application pipeline, after training."""
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..processing.data_preprocessing import TARGETS, TZ, FREQ, EVALUATION, sha256
from ..training import publish_stage
from .model_evaluation import evaluate_models
from .financial_enviromental_impact_evaluation import evaluate_impact, PRIMARY, REDUCED, MATCHED_FEEDERS


def verify_upstream(root, prepared, trained):
    """Reject mixed or incomplete application runs, including changed files."""
    runs = Path(root) / 'artifacts/application_runs'
    results = {'processing':prepared, 'forecasting':trained['forecasting'],
               'anomaly_detection':trained['anomaly_detection']}
    manifests, hashes = {}, {}
    for stage, result in results.items():
        folder = runs / stage
        path = folder / 'manifest.json'
        if not path.is_file():
            raise FileNotFoundError(f'Missing completed stage: {path}')
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if (manifest.get('status') != 'complete' or manifest.get('stage') != stage
                or set(manifest.get('targets', [])) != set(TARGETS)
                or (manifest.get('timezone'),manifest.get('local_timezone'),manifest.get('frequency')) != ('UTC',TZ,FREQ)):
            raise ValueError(f'Wrong or incomplete stage: {stage}')
        if manifest != result.get('manifest'):
            raise ValueError(f'In-memory result differs from saved {stage} manifest')
        if not manifest.get('artifacts'):
            raise ValueError(f'Missing artifact receipt: {stage}')
        for name, digest in manifest['artifacts'].items():
            file = folder / name
            if not file.is_file() or sha256(file) != digest:
                raise ValueError(f'Artifact checksum mismatch: {file}')
        manifests[stage] = manifest
        hashes[stage] = sha256(path)
    f, a = manifests['forecasting'], manifests['anomaly_detection']
    if (f.get('processing_manifest_sha256') != hashes['processing']
            or a.get('processing_manifest_sha256') != hashes['processing']
            or a.get('forecast_manifest_sha256') != hashes['forecasting']
            or a.get('forecast_selection_sha256') != f.get('selection_sha256')):
        raise ValueError('Application stages do not belong to the same run')
    fc = trained['forecasting']['configuration']
    ac = trained['anomaly_detection']['configuration']
    if (fc['selection_sha256'] != f['selection_sha256'] or ac['selection_sha256'] != a['selection_sha256']
            or ac['forecast_choices'] != fc['choices']
            or ac['pv_weather_screen'] != manifests['processing']['pv_weather_screen']):
        raise ValueError('Forecast or detector configuration mismatch')
    # Check that the selected model settings have not changed since fitting.
    for stage, name, config in [('forecasting','forecast_configuration.json',fc),
                                ('anomaly_detection','anomaly_configuration.json',ac)]:
        saved = json.loads((runs / stage / name).read_text(encoding='utf-8'))
        if json.dumps(saved,sort_keys=True) != json.dumps(config,sort_keys=True):
            raise ValueError(f'In-memory configuration differs from saved {stage} configuration')
    forecast_receipt = dict(choices=fc['choices'],features=fc['feature_order'],params=fc['model_params'],
        updates=fc['updates'],pv_weather_screen=fc['pv_weather_screen'])
    detector_receipt = dict(cards=ac['detector_specs'],impact_assets=ac['impact_assets'])
    for receipt, config in [(forecast_receipt,fc),(detector_receipt,ac)]:
        if hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest() != config['selection_sha256']:
            raise ValueError('Selected model settings have changed')
    for target in TARGETS:
        if trained['anomaly_detection']['states'][target]['card'] != ac['detector_specs'][target]:
            raise ValueError(f'Fitted detector card differs from configuration: {target}')
    return hashes


def final_evaluation(models, impact):
    """Build the final Notebook 05 scorecard and reconcile the same four systems."""
    site = impact['site_intervals.parquet']
    allocations = impact['electrical_allocations.parquet']
    annual = impact['site_summary.csv'].set_index('scenario')
    monthly = impact['site_monthly.csv']
    sensitivity = impact['ventilation_sensitivity.csv'].set_index('scenario')
    factors = impact['factor_coverage.csv']
    events = impact['event_impact.parquet']
    alerts = impact['asset_intervals.parquet']
    main = site.loc[site.scenario.eq(PRIMARY)].set_index('timestamp').sort_index()
    allowed = main.allowed
    assert main.index.equals(EVALUATION)
    a = allocations.loc[allocations.scenario.eq(PRIMARY)].copy()
    assert not a.duplicated(['timestamp','target']).any()
    assert set(a.target)==set(TARGETS)
    assert a.groupby('target').size().reindex(TARGETS).eq(len(EVALUATION)).all()
    assert impact['accounting_reconciliation.csv'].passed.all()
    for t in TARGETS:
        part = a.loc[a.target.eq(t)].set_index('timestamp').sort_index()
        source = alerts.loc[alerts.target.eq(t)].set_index('timestamp').sort_index()
        assert part.index.equals(EVALUATION) and part.allowed.equals(allowed)
        assert source.loc[allowed,'accounting_eligible'].all()
        np.testing.assert_allclose(part.potential_kwh,source.accounting_abnormal_energy_kwh.where(allowed),equal_nan=True)
    for asset_col,site_col in [('potential_kwh','potential_kwh'),('allocated_kwh','capped_kwh'),('cost_eur','cost_eur'),('carbon_kg','carbon_kg')]:
        np.testing.assert_allclose(a.groupby('timestamp')[asset_col].sum(min_count=1).reindex(EVALUATION),main[site_col],equal_nan=True,atol=1e-7)
        np.testing.assert_allclose(main[site_col].sum(min_count=1),annual.loc[PRIMARY,site_col],equal_nan=True,atol=1e-7)
        np.testing.assert_allclose(monthly.loc[monthly.scenario.eq(PRIMARY),site_col].sum(min_count=1),annual.loc[PRIMARY,site_col],equal_nan=True,atol=1e-7)
    primary, reduced, without, matched = annual.loc[PRIMARY], annual.loc[REDUCED], sensitivity.loc['without_ventilation'], annual.loc[MATCHED_FEEDERS]
    for scenario in [REDUCED,'without_ventilation',MATCHED_FEEDERS]:
        other = site.loc[site.scenario.eq(scenario)].set_index('timestamp').sort_index()
        assert other.index.equals(EVALUATION) and other.allowed.equals(allowed)
    asset_impact = a.groupby('target')[['potential_kwh','allocated_kwh','cost_eur','carbon_kg']].sum(min_count=1).reindex(TARGETS)
    np.testing.assert_allclose(primary.capped_kwh-matched.capped_kwh,asset_impact.loc['pv_kw','allocated_kwh'],equal_nan=True,atol=1e-7)
    np.testing.assert_allclose([allowed.sum(),allowed.mean()],[primary.eligible_quarters,primary.coverage])
    main_events = events.loc[events.scenario.eq(PRIMARY)].copy()
    for col in ['allocated_kwh','cost_eur','carbon_kg']:
        expected = asset_impact[col].sum(min_count=1)
        if pd.notna(expected):
            np.testing.assert_allclose(main_events[col].sum(),expected,atol=1e-7)
    priorities = main_events.loc[main_events.allocated_kwh.gt(0)].sort_values('allocated_kwh',ascending=False).head(5)
    scorecard = models['forecast_evaluation'].set_index('target').join(models['anomaly_evaluation'].set_index('target')).join(asset_impact)
    import_kwh = main.loc[allowed,'import_kwh'].sum(min_count=1)
    factor = factors.loc[factors.scenario.eq(PRIMARY)].set_index('factor')
    pooled = models['classification_overall'].query("phase == 'retrospective'").iloc[0]
    def number(x):
        return float(x) if pd.notna(x) and np.isfinite(x) else None
    summary = dict(year=2023, scenario=PRIMARY, assets=TARGETS,
        evaluated_intervals=int(pooled.TN+pooled.FP+pooled.FN+pooled.TP),
        accuracy=number(pooled.accuracy),precision=number(pooled.precision),recall=number(pooled.recall),f1=number(pooled.f1),
        potential_grid_import_reduction_kwh=number(primary.capped_kwh),wholesale_cost_eur=number(primary.cost_eur),
        grid_associated_co2_kg=number(primary.carbon_kg),coverage=number(primary.coverage),
        eligible_quarters=int(primary.eligible_quarters),eligible_grid_import_kwh=number(import_kwh),
        share_of_eligible_import=number(primary.capped_kwh/import_kwh) if import_kwh>0 else None,
        price_energy_coverage=number(factor.loc['price_eur_kwh','energy_weighted_coverage']),
        carbon_energy_coverage=number(factor.loc['carbon_kg_kwh','energy_weighted_coverage']),
        incremental_pv_kwh=number(primary.capped_kwh-matched.capped_kwh),
        note='2023 retrospective; synthetic anomaly labels, not confirmed faults. Impact is conditional, not verified savings.')
    tables = {'asset_scorecard.csv':scorecard.reset_index(),
        'electrical_scenarios.csv':pd.DataFrame([primary,reduced,without,matched]).rename_axis('scenario').reset_index(),
        'review_priorities.csv':priorities,'monthly_electrical_exposure.csv':monthly.loc[monthly.scenario.eq(PRIMARY)],
        'verification.csv':pd.DataFrame([{'check':name,'passed':True,'check_id':check_id} for check_id,name in [
            ('reference_classification_handoff','Reference metrics, classification counts and historical anomaly handoff'),
            ('accounting_reconciliation','Site, asset, event and monthly accounting reconciliation'),
            ('sensitivity_cohorts','Shared sensitivity cohorts and incremental PV')]])}
    return tables, summary


def run_evaluation(project_root, prepared, trained, *, benchmark_trace=False):
    """Pipeline entry: publish impact, metrics and final summary under application_runs.

    Call only after run_processing and run_training. No notebook execution,
    plotting, cloud requests or model refitting occurs here.
    """
    root = Path(project_root).resolve()
    runs = root / 'artifacts/application_runs'
    for stage in ['evaluation','financial_environmental']:
        (runs / stage / 'manifest.json').unlink(missing_ok=True)
    links = verify_upstream(root,prepared,trained)
    models = evaluate_models(prepared,trained,benchmark_trace=benchmark_trace)
    impact = evaluate_impact(prepared,trained['anomaly_detection'],models)
    tables, summary = final_evaluation(models,impact)
    upstream_check = pd.DataFrame([{'check':'Upstream manifests, configurations and artifact hashes',
                                    'passed':True,'check_id':'upstream_integrity'}])
    tables['verification.csv'] = pd.concat([upstream_check,tables['verification.csv']],ignore_index=True)
    selection = trained['anomaly_detection']['configuration']['selection_sha256']
    impact_manifest = publish_stage(runs/'financial_environmental',impact,{}, {},
        upstream_manifest_sha256=links,selection_sha256=selection,primary_scenario=PRIMARY,
        combined_scenario=PRIMARY,combined_matched_feeder_scenario=MATCHED_FEEDERS,
        source_sha256={k:v for k,v in prepared['manifest']['source_sha256'].items() if '/external/' in k},
        impact_assets=TARGETS,energy_definition='Conditional positive site-import reduction',
        carbon_definition='Grid-associated CO2 using supplied average factors, not marginal avoided emissions')
    # All model and final evaluation outputs are kept together for the dashboard.
    model_tables = {f'{name}.csv':table for name,table in models.items()}
    if benchmark_trace:
        model_tables['benchmark_interval_trace.parquet'] = model_tables.pop('benchmark_interval_trace.csv')
    evaluation_manifest = publish_stage(runs/'evaluation',{**model_tables,**tables},
        {'evaluation_summary.json':summary},{},upstream_manifest_sha256={**links,
        'financial_environmental':sha256(runs/'financial_environmental/manifest.json')},
        selection_sha256=selection,primary_scenario=PRIMARY,
        evaluation_note='2023 retrospective; selected methods only plus original quantile baseline')
    return {'models':models,'impact':impact,'summary':summary,'scorecard':tables['asset_scorecard.csv'],
        'manifests':{'financial_environmental':impact_manifest,'evaluation':evaluation_manifest}}


__all__ = ['run_evaluation','evaluate_models','evaluate_impact']
