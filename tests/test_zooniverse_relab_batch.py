"""Synthetic fixtures test software only; never enter real subject batches."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lunar_m3.zooniverse import relab_batch as batch


ROOT = Path(__file__).resolve().parents[1]


def test_missing_grain_metadata_stays_missing():
    assert batch.optional_unit(ET.fromstring('<Product/>'), 'specimen_max_size') == ''


@pytest.fixture
def diagnostic(tmp_path):
    module = batch.load_research_script(ROOT / 'scripts/apollo/test_lucey1995.py')
    module.RAW = tmp_path
    return module


def native_fixture(diagnostic, waves=(700, 750, 950, 1000), reflectance=(.3, .25, .2, .22), unit='nm'):
    records = ''.join(f'{w:9.2f}{r:10.5f}\r\n' for w, r in zip(waves, reflectance))
    (diagnostic.RAW / 'fixture.tab').write_bytes(b'HEADER\r\n' + records.encode())
    (diagnostic.RAW / 'fixture.xml').write_text(f'''<Product xmlns="test">
      <file_name>fixture.tab</file_name><measurement_segments>1</measurement_segments>
      <Table_Character><offset>8</offset><records>{len(waves)}</records>
      <Record_Character><record_length>21</record_length>
      <Field_Character><name>Wavelength</name><field_location>1</field_location>
      <field_length>9</field_length><unit>{unit}</unit></Field_Character>
      <Field_Character><name>Reflectance</name><field_location>10</field_location>
      <field_length>10</field_length></Field_Character></Record_Character>
      </Table_Character></Product>''')


def test_xml_offsets_exact_targets_and_source_unchanged(diagnostic):
    native_fixture(diagnostic)
    before = batch.sha(diagnostic.RAW / 'fixture.tab')
    _, values, targets = batch.read_native(diagnostic, 'fixture')
    np.testing.assert_array_equal(values, [[700, .3], [750, .25], [950, .2], [1000, .22]])
    assert targets == [.25, .2]
    assert batch.sha(diagnostic.RAW / 'fixture.tab') == before


@pytest.mark.parametrize('unit', ['um', '', 'unknown'])
def test_units_not_inferred_from_magnitude(diagnostic, unit):
    native_fixture(diagnostic, unit=unit)
    with pytest.raises(ValueError, match='Explicit nm'):
        batch.read_native(diagnostic, 'fixture')


@pytest.mark.parametrize('waves', [(700, 749, 950, 1000), (700, 750, 951, 1000), (750, 750, 950, 1000)])
def test_exact_targets_and_monotonicity(diagnostic, waves):
    native_fixture(diagnostic, waves=waves)
    with pytest.raises(ValueError):
        batch.read_native(diagnostic, 'fixture')


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -.1])
def test_invalid_curve_values_not_imputed(diagnostic, bad):
    native_fixture(diagnostic, reflectance=(bad, .25, .2, .22))
    with pytest.raises(ValueError):
        batch.read_native(diagnostic, 'fixture')


def test_truncation_rejected(diagnostic):
    native_fixture(diagnostic)
    path = diagnostic.RAW / 'fixture.tab'
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match='Truncated'):
        batch.read_native(diagnostic, 'fixture')


def candidate(mid, parent):
    return {'measurement_id': mid, 'apollo_parent': parent, 'incidence_deg': '30',
            'emission_deg': '0', 'phase_deg': '30'}


def test_deterministic_one_per_parent_and_shortfall():
    rows = [candidate('b', '1'), candidate('a', '1'), candidate('c', '2')]
    inventory = {r['measurement_id']: {**r, 'material_type': 'Unconsolidated Mixture'} for r in rows}
    assert [r['measurement_id'] for r in batch.select_parents(rows, inventory, [], 2)] == ['a', 'c']
    with pytest.raises(ValueError, match='Only 2'):
        batch.select_parents(rows, inventory, [], 3)
    with pytest.raises(ValueError, match='Duplicate'):
        batch.select_parents(rows + rows[:1], inventory, [], 2)
    with pytest.raises(ValueError, match='Excluded'):
        batch.select_parents(rows, inventory, [{'measurement_id': 'a'}], 2)


@pytest.mark.parametrize('change', [{'material_type': 'Rock'}, {'apollo_parent': 'other'}])
def test_identity_and_material_gates(change):
    row = candidate('a', '1')
    inventory = {'a': {**row, 'material_type': 'Unconsolidated Mixture', **change}}
    with pytest.raises(ValueError):
        batch.select_parents([row], inventory, [], 1)


def test_geometry_gate():
    row = {**candidate('a', '1'), 'phase_deg': '40'}
    with pytest.raises(ValueError, match='geometry'):
        batch.select_parents([row], {'a': {**row, 'material_type': 'Unconsolidated Mixture'}}, [], 1)


def test_renderer_preserves_dimensions_and_refuses_clipping(tmp_path):
    config = {'wavelength_limits_nm': [300, 2600], 'image_pixels': [600, 360], 'dpi': 100}
    data = np.array([[300, .2], [750, .3], [950, .1], [2600, .4]])
    path = tmp_path / 'test.png'
    batch.render(path, data, config, [0, .5], 's_0123456789abcdef')
    with Image.open(path) as image:
        assert image.size == (600, 360)
    np.testing.assert_array_equal(data[:, 1], [.2, .3, .1, .4])
    with pytest.raises(ValueError, match='Reflectance limits'):
        batch.render(path, data, config, [0, .3], 's_0123456789abcdef')


@pytest.fixture
def package(tmp_path):
    for directory in ('upload', 'research_only', 'provenance'):
        (tmp_path / directory).mkdir()
    sid = 's_0123456789abcdef'
    name = sid + '.png'
    Image.new('RGB', (600, 360), 'white').save(tmp_path / 'upload' / name)
    batch.write_csv(tmp_path / 'upload/manifest.csv', [{'image': name, '#subject_id': sid}])
    batch.write_csv(tmp_path / 'research_only/subject_index.csv', [{'subject_id': sid, 'image': name,
        'measurement_id': 'synthetic_test_only', 'apollo_parent': 'synthetic',
        'image_sha256': batch.sha(tmp_path / 'upload' / name)}])
    batch.write_json(tmp_path / 'provenance/config.json', {'image_pixels': [600, 360], 'image_max_bytes': 600000})
    return tmp_path


def test_manifest_validation_and_no_label_leakage(package):
    assert batch.validate_batch(package)['subjects'] == 1
    rows = batch.read_csv(package / 'upload/manifest.csv')
    rows[0]['predicted_feo'] = '99'
    batch.write_csv(package / 'upload/manifest.csv', rows)
    with pytest.raises(ValueError, match='only image'):
        batch.validate_batch(package)


def test_extra_upload_file_rejected(package):
    (package / 'upload/answer_key.csv').write_text('sensitive')
    with pytest.raises(ValueError, match='Unexpected upload files'):
        batch.validate_batch(package)


def test_tampered_image_rejected(package):
    image = next((package / 'upload').glob('*.png'))
    image.write_bytes(b'broken')
    with pytest.raises(ValueError, match='hash mismatch'):
        batch.validate_batch(package)


def test_existing_results_not_overwritten(tmp_path):
    with pytest.raises(FileExistsError):
        batch.build_batch(ROOT, tmp_path, ROOT / 'configs/zooniverse_relab_pilot.json')
