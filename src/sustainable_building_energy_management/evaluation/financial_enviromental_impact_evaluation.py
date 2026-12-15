"""Combined electrical impact from notebook 04, without plots or model fitting.

The main estimate includes all four systems on a shared eligible cohort.
Consumption is allocated first, then PV uses remaining positive grid import.
Negative prices and missing factors are retained. Results are conditional
estimates, not verified savings or marginal emissions reductions.
"""
import numpy as np
import pandas as pd
from ..processing.data_preprocessing import TZ, HOURS, TARGETS, EVALUATION, align_external_factors

FEEDERS = TARGETS[:3]
PRIMARY = "all_electrical_point"
COMBINED = PRIMARY
REDUCED = "all_electrical_reduced"
MATCHED_FEEDERS = "all_feeders_pv_matched"
POINT = "accounting_abnormal_energy_kwh"
BOUNDARY = "accounting_conservative_energy_kwh"

def avoided(net_kwh, reductions):
    return np.maximum(net_kwh,0) - np.maximum(net_kwh-reductions,0)

def allocate(energy, net, valid):
    assert not (energy.lt(0) & energy.notna()).any().any()
    total = energy.sum(axis=1,min_count=len(energy.columns)).where(valid)
    capped = avoided(net,total)
    share = energy.div(total.where(total>0),axis=0).mul(capped,axis=0)
    return share.mask(total.eq(0),0.,axis=0).where(valid,axis=0), capped

def summarize_site(site, group):
    f = site.assign(month=site.index.tz_convert(TZ).strftime("%Y-%m"))
    by = f.groupby(group,dropna=False)
    totals = by[["potential_kwh","capped_kwh","cost_eur","carbon_kg"]].sum(min_count=1)
    totals["calendar_quarters"] = by.size()
    totals["eligible_quarters"] = by.allowed.sum()
    totals["coverage"] = totals.eligible_quarters/totals.calendar_quarters
    totals["assets"] = by.qualified_assets.first()
    return totals.reset_index()

def coverage(site):
    rows = []
    for scenario,g in site.groupby("scenario"):
        for factor in ["price_eur_kwh","carbon_kg_kwh"]:
            has = g[factor].notna()
            total = g.capped_kwh.sum(min_count=1)
            covered = g.loc[has,"capped_kwh"].sum(min_count=1)
            rows.append(dict(scenario=scenario,factor=factor,calendar_time_coverage=has.mean(),
                             eligible_factor_time_coverage=(has & g.allowed).sum()/g.allowed.sum() if g.allowed.any() else np.nan,
                             covered_kwh=covered, uncovered_kwh=g.capped_kwh.where(~has,0).where(g.allowed).sum(min_count=1),
                             energy_weighted_coverage=covered/total if total>0 else np.nan,
                             missing_utc=";".join(g.index[~has].astype(str))))
    return pd.DataFrame(rows)

def build_ledger(ledgers, grid):
    # All four systems share the same valid intervals in the main estimate and sensitivities.
    allowed = grid.net_kwh.notna()
    for target in TARGETS:
        allowed &= ledgers[target].accounting_eligible
    scenarios = [
        (PRIMARY, TARGETS, POINT, allowed, False),
        (REDUCED, TARGETS, BOUNDARY, allowed, False),
        ("without_ventilation", [t for t in TARGETS if t != "ventilation_kw"], POINT, allowed, True),
        (MATCHED_FEEDERS, FEEDERS, POINT, allowed, False),
    ]
    # The legacy exported column qualified_assets now simply lists the included systems.
    blocks=[]
    for name,assets,column,eligible,sensitivity in scenarios:
        energy=pd.DataFrame({target:ledgers[target][column] for target in assets},index=grid.index)
        if "pv_kw" in assets:
            # Allocate to consumption first; PV uses only the remaining positive import.
            consumption = [t for t in assets if t != "pv_kw"]
            allocated, feeder_cap = allocate(energy[consumption], grid.net_kwh, eligible)
            remaining = (grid.net_kwh.clip(lower=0) - feeder_cap).clip(lower=0)
            allocated["pv_kw"] = np.minimum(energy["pv_kw"], remaining).where(eligible)
        else:
            allocated, _ = allocate(energy, grid.net_kwh, eligible)
        for asset in energy:
            a=grid.assign(target=asset,scenario=name,allowed=eligible,technical_sensitivity=sensitivity,
                      qualified_assets=";".join(assets),potential_kwh=energy[asset].where(eligible),
                      allocated_kwh=allocated[asset],unit="kWh electrical")
            a["cost_eur"]=a.allocated_kwh*a.price_eur_kwh
            a["carbon_kg"]=a.allocated_kwh*a.carbon_kg_kwh
            a["during_export_kwh"]=a.potential_kwh.where(a.net_kwh<0,0.).where(eligible)
            blocks.append(a)
    return pd.concat(blocks)

def summarize_ledger(ledger):
    """Summaries and compatibility aliases all come from the same ledger."""
    group=ledger.groupby(['scenario',ledger.index])
    site=group[['potential_kwh','allocated_kwh','cost_eur','carbon_kg']].sum(min_count=1).rename(columns={'allocated_kwh':'capped_kwh'})
    site=site.join(group[['allowed','qualified_assets','price_eur_kwh','carbon_kg_kwh','net_kwh','technical_sensitivity']].first()).reset_index('scenario')
    site['import_kwh']=site.net_kwh.clip(lower=0)
    site['electrical_kwh']=site.capped_kwh
    site['direct_kgco2']=site.carbon_kg
    site['eligible']=site.allowed
    site['import_cap_kwh']=site.import_kwh
    main=site.loc[~site.technical_sensitivity]
    annual=summarize_site(main,['scenario']); monthly=summarize_site(main,['scenario','month'])
    for table in (annual,monthly):
        table['electrical_kwh']=table.capped_kwh; table['direct_kgco2']=table.carbon_kg
    assets=ledger.loc[~ledger.technical_sensitivity & ledger.target.ne('__none__')].groupby(['scenario','target'])[['potential_kwh','allocated_kwh','cost_eur','carbon_kg','during_export_kwh']].sum(min_count=1).reset_index()
    asset_monthly=ledger.loc[~ledger.technical_sensitivity].assign(month=lambda f:f.index.tz_convert(TZ).strftime('%Y-%m')).groupby(['scenario','target','month'])[['potential_kwh','allocated_kwh','cost_eur','carbon_kg']].sum(min_count=1).reset_index()
    assets['direct_kgco2'] = assets.carbon_kg
    asset_monthly['direct_kgco2'] = asset_monthly.carbon_kg
    sensitivity=summarize_site(site.loc[site.scenario.isin([PRIMARY,'without_ventilation'])],['scenario'])
    checks=[]
    def check(name,value):
        checks.append({'check':name,'passed':bool(value)}); assert value,name
    check('No duplicate asset/scenario intervals',not ledger.reset_index().duplicated(['timestamp','scenario','target']).any())
    check('Nonnegative capped energy',site.capped_kwh.dropna().ge(-1e-9).all())
    check('Positive import cap',(site.capped_kwh-site.import_kwh).dropna().le(1e-8).all())
    check('Missing eligibility preserved',site.loc[~site.allowed,'capped_kwh'].isna().all())
    check('Signed wholesale arithmetic',np.allclose(site.cost_eur,site.capped_kwh*site.price_eur_kwh,equal_nan=True))
    check('Carbon arithmetic',np.allclose(site.carbon_kg,site.capped_kwh*site.carbon_kg_kwh,equal_nan=True))
    for col in ['potential_kwh','capped_kwh','cost_eur','carbon_kg']:
        check(f'{col}: monthly to annual',np.allclose(annual.set_index('scenario')[col].sort_index(),monthly.groupby('scenario')[col].sum(min_count=1).sort_index(),equal_nan=True))
    for col,asset_col in [('capped_kwh','allocated_kwh'),('cost_eur','cost_eur'),('carbon_kg','carbon_kg')]:
        check(f'{col}: asset to site',np.allclose(annual.set_index('scenario')[col].sort_index(),assets.groupby('scenario')[asset_col].sum(min_count=1).reindex(annual.set_index('scenario').sort_index().index),equal_nan=True))
    primary=site.loc[site.scenario.eq(PRIMARY)]
    reduced=site.loc[site.scenario.eq('without_ventilation')]
    check('Ventilation sensitivity uses identical cohort',primary.allowed.equals(reduced.allowed))
    check('Removing ventilation cannot increase capped kWh',(reduced.capped_kwh-primary.capped_kwh).dropna().le(1e-8).all())
    check('Reduced and main estimates use identical cohort',primary.allowed.equals(site.loc[site.scenario.eq(REDUCED),'allowed']))
    check('Reduced energy does not exceed main estimate',(site.loc[site.scenario.eq(REDUCED),'capped_kwh']-primary.capped_kwh).dropna().le(1e-8).all())
    combined=site.loc[site.scenario.eq(COMBINED)]
    matched=site.loc[site.scenario.eq(MATCHED_FEEDERS)]
    pv_alloc=ledger.loc[ledger.scenario.eq(COMBINED)&ledger.target.eq('pv_kw')]
    check('Combined and matched feeder cohort identical',combined.allowed.equals(matched.allowed))
    check('Combined allocation does not exceed available deviation',(combined.capped_kwh-combined.potential_kwh).dropna().le(1e-8).all())
    check('PV uses only remaining import',np.allclose(combined.capped_kwh,matched.capped_kwh+pv_alloc.allocated_kwh,equal_nan=True))
    check('Combined cap equals joint counterfactual',np.allclose(combined.capped_kwh,avoided(combined.net_kwh,combined.potential_kwh),equal_nan=True))
    check('Combined never reduces feeder allocation',np.allclose(
        ledger.loc[ledger.scenario.eq(COMBINED)&ledger.target.isin(FEEDERS),'allocated_kwh'],
        ledger.loc[ledger.scenario.eq(MATCHED_FEEDERS),'allocated_kwh'],equal_nan=True))
    for name in (REDUCED, 'without_ventilation', MATCHED_FEEDERS):
        alternative = site.loc[site.scenario.eq(name)]
        check(f'{name}: shared eligible intervals', alternative.allowed.equals(primary.allowed))
        check(f'{name}: cap matches the combined energy', np.allclose(
            alternative.capped_kwh, avoided(alternative.net_kwh, alternative.potential_kwh), equal_nan=True))
    return site,annual,monthly,assets,asset_monthly,sensitivity,coverage(main),pd.DataFrame(checks)

def evaluate_impact(prepared, anomaly_result, model_results):
    """Use the same historical flags and factor alignment as notebook 04."""
    alerts = anomaly_result['impact']
    events = anomaly_result['events']
    config = anomaly_result['configuration']
    assert set(config['impact_assets']) == set(TARGETS)
    assert not alerts.duplicated(['timestamp','target']).any()
    assert not events.duplicated(['target','event_id']).any()
    assert set(alerts.target) == set(TARGETS)
    corrected = prepared['corrected_panel']
    quality = prepared['quality']
    index = EVALUATION.rename('timestamp')
    assert corrected.index.is_unique and str(corrected.index.tz) == 'UTC'
    assert index.isin(corrected.index).all()
    net = corrected.net_kw.reindex(index)
    assert np.isfinite(net.dropna()).all()
    frames = {t:alerts.loc[alerts.target.eq(t)].set_index('timestamp').sort_index() for t in TARGETS}
    for t,f in frames.items():
        assert f.index.equals(index), t
        assert f.detector.eq(config['choices'][t]).all()
        q = quality.loc[quality.target.eq(t)].set_index('timestamp').reindex(index)
        eligible = f.accounting_eligible
        assert not (eligible & ~q.accounting_ok).any()
        assert not (eligible & ~f.scored).any()
        assert f.loc[~eligible,[POINT,BOUNDARY]].isna().all().all()
        assert np.isfinite(f.loc[eligible,[POINT,BOUNDARY]]).all().all()
        assert f.loc[eligible,[POINT,BOUNDARY]].ge(0).all().all()
        assert (f.loc[eligible,BOUNDARY] <= f.loc[eligible,POINT]+1e-10).all()
        assert f.loc[eligible & ~f.alert,[POINT,BOUNDARY]].eq(0).all().all()
        assert not (f.alert & ~f.detector_active).any()
        np.testing.assert_allclose(f.loc[eligible & f.alert,POINT], f.loc[eligible & f.alert,'directional_excess_kw']*HOURS)
    pv_frame = frames['pv_kw']
    assert (pv_frame.loc[pv_frame.alert,'pv_weather_ok'] & pv_frame.loc[pv_frame.alert,'solar_daylight']).all()
    assert not (pv_frame.accounting_eligible & ~pv_frame.pv_weather_ok).any()
    base = align_external_factors(index,prepared['external_tables']).assign(net_kwh=net*HOURS)
    ledger = build_ledger(frames,base)
    site,annual,monthly,assets,asset_monthly,sensitivity,factor_coverage,checks = summarize_ledger(ledger)
    allocation = ledger.loc[~ledger.technical_sensitivity & ledger.target.ne('__none__')].reset_index()
    allocation['direct_kgco2'] = allocation.carbon_kg
    event_rows = allocation.merge(alerts[['timestamp','target','event_id','alert']],on=['timestamp','target'],how='left',validate='many_to_one')
    assert event_rows.alert.notna().all()
    assert event_rows.loc[~event_rows.alert,'potential_kwh'].dropna().eq(0).all()
    value_cols = ['potential_kwh','allocated_kwh','cost_eur','carbon_kg']
    event_impact = (event_rows.loc[event_rows.alert & event_rows.allowed]
        .groupby(['scenario','target','event_id'])[value_cols].sum(min_count=1).reset_index()
        .merge(events,on=['target','event_id'],how='left',validate='many_to_one'))
    assert event_impact.start.notna().all()
    event_impact['direct_kgco2'] = event_impact.carbon_kg
    for scenario in annual.scenario:
        a = annual.set_index('scenario').loc[scenario]
        e = event_impact.loc[event_impact.scenario.eq(scenario)]
        for col in value_cols:
            expected = a['capped_kwh' if col=='allocated_kwh' else col]
            if pd.notna(expected):
                np.testing.assert_allclose(e[col].sum(),expected,atol=1e-7,err_msg=f'{scenario}: {col}')
    checks = pd.concat([checks,pd.DataFrame([dict(check='Event allocations reconcile',passed=True)])],ignore_index=True)
    asset_energy = pd.DataFrame([dict(target=t,accounting_quarters=int(f.accounting_eligible.sum()),
        alert_quarters=int(f.alert.sum()),point_kwh=f[POINT].sum(min_count=1),
        boundary_kwh=f[BOUNDARY].sum(min_count=1),accounting_scope='Included') for t,f in frames.items()])
    pv = assets.loc[assets.scenario.eq(PRIMARY)&assets.target.eq('pv_kw')].copy()
    pv['monitoring_coverage'] = pv_frame.detector_active.mean()
    pv['accounting_coverage'] = pv_frame.accounting_eligible.mean()
    pv['invalid_weather_quarters'] = (~pv_frame.pv_weather_ok).sum()
    development = model_results['development_metrics']
    benchmark = model_results['test_metrics']
    assert development.set_index('target').detector.to_dict() == config['choices']
    assert benchmark.set_index('target').detector.to_dict() == config['choices']
    reliability = development[['target','detector','point_standalone_wape_pct','point_paired_wape_pct','control_ratio']].rename(columns={
        'point_standalone_wape_pct':'development_standalone_wape_pct',
        'point_paired_wape_pct':'development_paired_wape_pct','control_ratio':'development_control_ratio'})
    reliability = reliability.merge(benchmark[['target','event_f1','point_standalone_wape_pct','point_paired_wape_pct','control_ratio']],on='target',validate='one_to_one')
    return {'electrical_allocations.parquet':allocation,
        'electrical_accounting_ledger.parquet':ledger.reset_index(), 'site_intervals.parquet':site.reset_index(),
        'asset_intervals.parquet':alerts, 'event_impact.parquet':event_impact,
        'site_summary.csv':annual, 'site_monthly.csv':monthly, 'asset_summary.csv':assets,
        'electrical_summary.csv':assets, 'asset_monthly.csv':asset_monthly,
        'factor_coverage.csv':factor_coverage,
        'accounting_coverage.csv':annual[['scenario','calendar_quarters','eligible_quarters','coverage']],
        'pv_diagnostic_summary.csv':pv, 'ventilation_sensitivity.csv':sensitivity,
        'accounting_reconciliation.csv':checks, 'review_reliability.csv':reliability,
        'asset_energy_summary.csv':asset_energy,
        'combined_electrical_comparison.csv':annual.loc[annual.scenario.isin([MATCHED_FEEDERS,COMBINED])].copy()}
