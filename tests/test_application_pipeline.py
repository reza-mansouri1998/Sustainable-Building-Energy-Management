"""Offline tests of orchestration and independent application-stage loading."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from sustainable_building_energy_management.pipeline import end_to_end_pipeline as pipeline
from sustainable_building_energy_management import processing, training, evaluation
from sustainable_building_energy_management.processing.data_preprocessing import GRID, EVALUATION, TARGETS, TZ, FREQ


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(pipeline, 'setup_logging', lambda **kwargs: None)
    monkeypatch.setattr(pipeline, 'stage', lambda *args, **kwargs: nullcontext())
    return tmp_path


def test_all_order(isolated, monkeypatch):
    calls = []
    cloud = SimpleNamespace(metrics=SimpleNamespace(snapshot=lambda: dict(files_retrieved=0,records_retrieved=0,cache_hits=0,downloaded_bytes=0)))
    @contextmanager
    def scope(connection):
        yield cloud
    # Mock the cloud boundary, not the pipeline dispatch.
    fake = ModuleType('sustainable_building_energy_management.ingestion.cloud_connection')
    fake.connection_scope = scope
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setattr(pipeline, 'run_ingestion', lambda **kw: (calls.append('ingestion') or {'building-energy':{},'energy-market':{}}))
    monkeypatch.setattr(processing, 'run_processing', lambda root, **kw: (calls.append('processing') or 'prepared'))
    def train(root, prepared):
        assert prepared == 'prepared'
        calls.append('training')
        return 'trained'
    def evaluate(root, prepared, trained):
        assert (prepared, trained) == ('prepared','trained')
        calls.append('evaluation')
    monkeypatch.setattr(training,'run_training',train)
    monkeypatch.setattr(evaluation,'run_evaluation',evaluate)
    result = pipeline.run_pipeline()
    assert calls == ['ingestion','processing','training','evaluation']
    assert result['status'] == 'success'
    assert list(result['stages']) == ['building-energy','energy-market','processing','training','evaluation']


@pytest.mark.parametrize('name', ['processing','training','evaluation'])
def test_independent_stages(isolated, monkeypatch, name):
    calls = []
    def no_cloud(**kwargs):
        pytest.fail('A local stage attempted ingestion')
    monkeypatch.setattr(pipeline, 'run_ingestion', no_cloud)
    monkeypatch.setattr(pipeline, 'load_processed', lambda root: (calls.append('load_processed') or 'prepared'))
    monkeypatch.setattr(pipeline, 'load_trained', lambda root,p: (calls.append('load_trained') or 'trained'))
    monkeypatch.setattr(processing, 'run_processing', lambda root, **kw: calls.append('processing'))
    monkeypatch.setattr(training,'run_training',lambda root,p: calls.append('training'))
    monkeypatch.setattr(evaluation,'run_evaluation',lambda root,p,t: calls.append('evaluation'))
    # Existing stage receipts should be invalidated only for replaced/dependent stages.
    for stage_name in pipeline.OUTPUT_STAGES:
        folder = pipeline.application_dir(isolated)/stage_name
        folder.mkdir(parents=True)
        (folder/'manifest.json').write_text('{}')
    notebook = isolated/'artifacts/notebook_runs/keep.txt'
    notebook.parent.mkdir(parents=True)
    notebook.write_text('unchanged')
    assert pipeline.run_pipeline(selected_stage=name)['stages'] == {name:'success'}
    assert calls == {'processing':['processing'],'training':['load_processed','training'],
                     'evaluation':['load_processed','load_trained','evaluation']}[name]
    retained = [s for s in pipeline.OUTPUT_STAGES if (pipeline.application_dir(isolated)/s/'manifest.json').exists()]
    assert retained == {'processing':[], 'training':['processing'], 'evaluation':['processing','forecasting','anomaly_detection']}[name]
    assert notebook.read_text()=='unchanged'


def write_manifest(root, name, **metadata):
    folder = pipeline.application_dir(root)/name
    manifest = dict(stage=name,status='complete',targets=TARGETS,timezone='UTC',local_timezone=TZ,frequency=FREQ,
                    artifacts={p.name:pipeline.file_hash(p) for p in folder.iterdir() if p.name!='manifest.json'}, **metadata)
    (folder/'manifest.json').write_text(json.dumps(manifest))
    return manifest


def test_manifest_errors(isolated):
    with pytest.raises(pipeline.PipelineInputError, match='Run --stage processing first'):
        pipeline.checked_manifest(isolated,'processing')
    folder = pipeline.application_dir(isolated)/'processing'
    folder.mkdir(parents=True)
    (folder/'data.csv').write_text('before')
    write_manifest(isolated,'processing')
    pipeline.checked_manifest(isolated,'processing')
    (folder/'data.csv').write_text('after')
    with pytest.raises(pipeline.PipelineInputError, match='Incomplete or changed'):
        pipeline.checked_manifest(isolated,'processing')


def test_source_change_invalidates_application_only(isolated):
    source = isolated/'data/cache/sample.csv'
    source.parent.mkdir(parents=True)
    source.write_text('a')
    folder = pipeline.application_dir(isolated)/'processing'
    folder.mkdir(parents=True)
    (folder/'data.csv').write_text('data')
    write_manifest(isolated,'processing',source_sha256={'data/cache/sample.csv':pipeline.file_hash(source)})
    pipeline.check_source_changes(isolated)
    assert (folder/'manifest.json').exists()
    source.write_text('b')
    pipeline.check_source_changes(isolated)
    assert not (folder/'manifest.json').exists()
    assert (folder/'data.csv').exists()


def test_restore_processing(isolated, monkeypatch):
    """Use actual Parquet if installed; otherwise test the loader with pickle I/O."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        monkeypatch.setattr(pd, 'read_parquet', pd.read_pickle)
        def save(frame,path):
            frame.to_pickle(path)
    else:
        def save(frame,path):
            frame.to_parquet(path)
    folder = pipeline.application_dir(isolated)/'processing'
    folder.mkdir(parents=True)
    panel = pd.DataFrame({'value':1.},index=GRID)
    for name in ('raw_panel','corrected_panel','signals','actual','weather','office_features','lobby_features'):
        save(panel,folder/f'{name}.parquet')
    quality = pd.concat([pd.DataFrame({'timestamp':GRID,'target':t,'operational_ok':True}) for t in TARGETS],ignore_index=True)
    save(quality,folder/'quality.parquet')
    factors = pd.DataFrame({'price_eur_kwh':-.1,'carbon_kg_kwh':.4},index=EVALUATION.rename('timestamp'))
    factors.iloc[:4,0] = float('nan')
    factors.iloc[5,1] = float('nan')
    save(factors,folder/'external_factors.parquet')
    columns = {'features':{t:['value'] for t in TARGETS}, 'groups':{t:{'calendar':['value']} for t in ('office_kw','lobby_kw')}}
    (folder/'feature_columns.json').write_text(json.dumps(columns))
    write_manifest(isolated,'processing')
    result = pipeline.load_processed(isolated)
    assert result['features']==columns['features']
    assert result['flags']['office_kw'].index.equals(GRID)
    assert len(result['external_tables']['electricity_prices']) == 8759
    assert len(result['external_tables']['carbon_intensity']) == 35039
    assert result['external_tables']['electricity_prices'].price_eur_kwh.min()==-.1
    pd.testing.assert_frame_equal(result['feature_data']['office_kw'][0],panel,check_freq=False)


def test_load_trained_rejects_mixed_runs(isolated):
    for name in ('processing','forecasting','anomaly_detection'):
        folder = pipeline.application_dir(isolated)/name
        folder.mkdir(parents=True)
        (folder/'data.csv').write_text('data')
        manifest = write_manifest(isolated,name,processing_manifest_sha256='wrong')
        if name=='processing':
            prepared = {'manifest':manifest}
    with pytest.raises(pipeline.PipelineInputError,match='different runs'):
        pipeline.load_trained(isolated,prepared)


def test_cli_failure_and_refresh(monkeypatch, capsys):
    def fail(**kwargs):
        raise pipeline.PipelineInputError('Missing completed processing artifacts. Run --stage processing first.')
    monkeypatch.setattr(pipeline,'run_pipeline',fail)
    assert pipeline.main(['--stage','training'])==1
    assert 'Run --stage processing first' in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        pipeline.main(['--stage','training','--refresh'])
    assert exc.value.code==2
