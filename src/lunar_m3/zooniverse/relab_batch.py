"""Bounded Tier-A pilot, reusing the November 23 parser and frozen equation.

This adapter intentionally loads the existing research scripts instead of
duplicating their scientific calculations. It requires a repository checkout
and the cached, pinned November 23 inputs, not just an installed wheel.
"""
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import platform
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_research_script(path):
    spec = importlib.util.spec_from_file_location('reused_' + Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unique(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate {key}')
    return result


def select_parents(rows, inventory, exclusions, count):
    """Select before looking at abundance; never fill a quota with duplicates."""
    unique(rows, 'measurement_id')
    if count < 1 or count > 10:
        raise ValueError('This checkpoint supports 1–10 subjects only')
    excluded = {row['measurement_id'] for row in exclusions}
    parents = {}
    for row in sorted(rows, key=lambda r: (r['apollo_parent'], r['measurement_id'])):
        mid = row['measurement_id']
        inv = inventory[mid]
        if mid in excluded:
            raise ValueError(f'Excluded measurement reintroduced: {mid}')
        if inv['material_type'] != 'Unconsolidated Mixture':
            raise ValueError(f'Unsupported material: {mid}')
        if row['apollo_parent'] != inv['apollo_parent']:
            raise ValueError(f'Parent mismatch: {mid}')
        if [float(row[k]) for k in ('incidence_deg', 'emission_deg', 'phase_deg')] != [30, 0, 30]:
            raise ValueError(f'Unsupported geometry: {mid}')
        parents.setdefault(row['apollo_parent'], row)
    if count > len(parents):
        raise ValueError(f'Only {len(parents)} eligible distinct parents; requested {count}')
    return list(parents.values())[:count]


def read_native(diagnostic, mid):
    """Use the original XML parser plus conservative full-curve checks."""
    root, values, targets = diagnostic.spectrum(mid)
    get = diagnostic.get
    if get(root, 'file_name') != mid + '.tab':
        raise ValueError('XML references a different data file')
    if get(root, 'measurement_segments') != '1':
        raise ValueError('Only single-segment spectra supported in this pilot')
    table = root.find('.//{*}Table_Character')
    required = int(get(table, 'offset')) + int(get(table, 'records')) * int(get(table, 'record_length'))
    if (diagnostic.RAW / (mid + '.tab')).stat().st_size < required:
        raise ValueError('Truncated fixed-length table')
    if (values[:, 1] < 0).any():
        raise ValueError('Negative native reflectance; no imputation or clipping')
    if root.findall('.//{*}Special_Constants'):
        raise ValueError('Special constants need explicit handling before eligibility')
    return root, values, targets


def optional_unit(root, name):
    element = root.find('.//{*}' + name)
    return element.get('unit', '') if element is not None else ''


def curve_axes(ax, values, limits, ylim, title):
    line, = ax.plot(values[:, 0], values[:, 1], color='#1764a0', linewidth=1.7)
    for wave in (750, 950):
        ax.axvline(wave, color='#666666', linestyle='--', linewidth=.8, alpha=.65)
        ax.text(wave, .975, str(wave) + ' nm', transform=ax.get_xaxis_transform(),
                rotation=90, va='top', ha='right', fontsize=9)
    ax.set(xlim=limits, ylim=ylim, xlabel='Wavelength (nm)',
           ylabel='Reflectance', title=title)
    ax.set_facecolor('white')
    ax.grid(alpha=.17)
    return line


def render(path, values, config, ylim, sid, details=None):
    limits = config['wavelength_limits_nm']
    if values[0, 0] < limits[0] or values[-1, 0] > limits[1]:
        raise ValueError('Configured wavelength range would clip native measurements')
    if values[:, 1].min() < ylim[0] or values[:, 1].max() > ylim[1]:
        raise ValueError('Reflectance limits would clip native measurements')
    width, height = config['image_pixels']
    fig, ax = plt.subplots(figsize=(width / config['dpi'], height / config['dpi']), dpi=config['dpi'])
    line = curve_axes(ax, values, limits, ylim, f'Lunar laboratory spectrum · {sid}')
    # Check the actual data handed to Matplotlib, before rasterization.
    if not np.array_equal(line.get_xydata(), values):
        raise ValueError('Plot data differ from native spectrum')
    footer = details or 'Native reflectance · no normalization, smoothing or interpolation'
    fig.text(.08, .025, footer, fontsize=9, va='bottom')
    fig.subplots_adjust(left=.09, right=.97, bottom=.25 if details else .15, top=.91)
    fig.savefig(path, facecolor='white', metadata={'Software': 'M3 RELAB pilot'})
    plt.close(fig)


def validate_batch(out):
    """Read-only offline package validation; does not claim server acceptance."""
    out = Path(out)
    config = json.loads((out / 'provenance/config.json').read_text())
    upload = out / 'upload'
    rows = read_csv(upload / 'manifest.csv')
    if not rows or set(rows[0]) != {'image', '#subject_id'}:
        raise ValueError('Upload manifest must contain only image and opaque subject ID')
    index = unique(read_csv(out / 'research_only/subject_index.csv'), 'subject_id')
    unique(rows, '#subject_id')
    unique(rows, 'image')
    unique(list(index.values()), 'measurement_id')
    unique(list(index.values()), 'apollo_parent')
    if {r['#subject_id'] for r in rows} != set(index):
        raise ValueError('Manifest/index mismatch')
    allowed = {'manifest.csv'} | {r['image'] for r in rows}
    if {p.name for p in upload.iterdir()} != allowed:
        raise ValueError('Unexpected upload files; keep research data outside upload/')
    sizes = []
    for row in rows:
        sid = row['#subject_id']
        if not re.fullmatch(r's_[0-9a-f]{16}', sid) or row['image'] != sid + '.png':
            raise ValueError('Nonopaque identifier or unsafe image path')
        path = upload / row['image']
        if sha(path) != index[sid]['image_sha256']:
            raise ValueError('Image/index hash mismatch')
        with Image.open(path) as image:
            if image.format != 'PNG' or list(image.size) != config['image_pixels']:
                raise ValueError('Invalid image type/dimensions')
            image.verify()
        sizes.append(path.stat().st_size)
    if max(sizes) > config['image_max_bytes']:
        raise ValueError('Image exceeds conservative upload size budget')
    checksums = out / 'provenance/checksums.sha256'
    if checksums.exists():
        for entry in checksums.read_text().splitlines():
            expected, name = entry.split('  ', 1)
            if sha(out / name) != expected:
                raise ValueError(f'Output checksum mismatch: {name}')
    return {'subjects': len(rows), 'unique_parents': len(index), 'manifest_validation': 'passed_offline',
            'image_dimensions': config['image_pixels'], 'maximum_png_bytes': max(sizes),
            'live_upload': 'not_attempted'}


def build_batch(repo, out, config_path, count=10):
    started = time.perf_counter()
    repo, out = Path(repo), Path(out)
    if out.exists():
        raise FileExistsError('Choose a new output directory; historical results are immutable')
    config = json.loads(Path(config_path).read_text())
    if (config['tier'] != 'A_provisional_screened_candidates'
            or config['selection'] != 'one_per_parent_lexicographic_measurement_id'
            or config['geometry_degrees'] != [30, 0, 30]
            or config['max_count'] != 10 or not 1 <= count <= 10):
        raise ValueError('This checkpoint supports only the configured Tier-A ten-parent pilot')
    if config['elemental_fe_thresholds'] is not None or config['feo_equivalent_thresholds'] is not None:
        raise ValueError('Category assignment is deferred; thresholds must remain null')
    base = repo / 'data/reference/atlas_2026-11-23'
    raw = base / 'lucey_subset'
    downloaded = json.loads((raw / 'manifest.json').read_text())
    if downloaded['commit'] != config['source_commit']:
        raise ValueError('Pinned commit mismatch')
    for entry in downloaded['files']:
        content = (raw / entry['file']).read_bytes()
        blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
        if hashlib.sha256(content).hexdigest() != entry['sha256'] or blob != entry['git_blob_sha1']:
            raise ValueError(f'Cached input integrity failure: {entry["file"]}')
    # Re-run working scripts into fresh folders, without changing their source.
    research = out / 'research_only'
    research.mkdir(parents=True)
    (out / 'upload').mkdir()
    (out / 'provenance').mkdir()
    inventory_module = load_research_script(repo / 'scripts/apollo/build_inventory.py')
    inventory_module.BASE = base
    inventory_module.OUT = research / 'inventory_reproduction'
    diagnostic = load_research_script(repo / 'scripts/apollo/test_lucey1995.py')
    diagnostic.BASE, diagnostic.RAW = base, raw
    diagnostic.OUT = research / 'lucey_reproduction'
    with contextlib.redirect_stdout(io.StringIO()):
        inventory_module.main()
        diagnostic.main()
    original_inventory = repo / 'results/apollo_inventory/2026-11-23'
    for name in ('spectrum_inventory.csv', 'apollo_parent_inventory.csv', 'chemistry_claims.csv',
                 'direct_association_review_queue.csv'):
        if sha(inventory_module.OUT / name) != sha(original_inventory / name):
            raise ValueError(f'Inventory reproduction differs: {name}')
    baseline = repo / 'results/lucey1995/2026-11-23_reviewed'
    for name in ('per_spectrum.csv', 'per_parent_common_geometry.csv', 'native_spectra.csv', 'exclusions.json', 'metrics.json'):
        if sha(diagnostic.OUT / name) != sha(baseline / name):
            raise ValueError(f'Lucey reproduction differs: {name}')
    inventory = unique(read_csv(inventory_module.OUT / 'spectrum_inventory.csv'), 'measurement_id')
    retained = read_csv(diagnostic.OUT / 'per_spectrum.csv')
    exclusions = json.loads((diagnostic.OUT / 'exclusions.json').read_text())
    selected = select_parents(retained, inventory, exclusions, count)
    curves = {}
    for row in selected:
        mid = row['measurement_id']
        root, values, targets = read_native(diagnostic, mid)
        if diagnostic.get(root, 'specimen_id') != row['specimen_id']:
            raise ValueError(f'Specimen mismatch: {mid}')
        if targets != [float(row['r750']), float(row['r950'])]:
            raise ValueError(f'Native target mismatch: {mid}')
        curves[mid] = (root, values)
    maximum = max(v[:, 1].max() for _, v in curves.values())
    ylim = [0, float(maximum * 1.08)]
    if maximum <= 0:
        raise ValueError('No positive reflectance')
    index, native = [], []
    files = {entry['file']: entry for entry in downloaded['files']}
    (research / 'graphs').mkdir()
    contact, axes = plt.subplots(5, 2, figsize=(12, 16), sharex=True, sharey=True)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, row in zip(axes.flat, selected):
        mid = row['measurement_id']
        root, values = curves[mid]
        sid = 's_' + hashlib.sha256((config['source_commit'] + ':' + mid).encode()).hexdigest()[:16]
        image_name = sid + '.png'
        render(out / 'upload' / image_name, values, config, ylim, sid)
        get = diagnostic.get
        metadata = {**row, 'subject_id': sid, 'image': image_name,
            'tier': config['tier'], 'material_type': get(root, 'material_type'),
            'material_subtypes': '|'.join(x.text for x in root.findall('.//{*}material_subtype')),
            'collection_provenance': get(root, 'specimen_collection_location'),
            'specimen_description': get(root, 'specimen_description'),
            'grain_min': get(root, 'specimen_min_size'), 'grain_max': get(root, 'specimen_max_size'),
            'grain_unit': optional_unit(root, 'specimen_max_size'),
            'latitude': '', 'longitude': '', 'coordinate_evidence_scope': 'not_supplied_in_used_records',
            'chemistry_scope_upstream': inventory[mid]['feo_scope_upstream'],
            'review_status': 'metadata_screened_provisional_not_verified_chemistry',
            'chemistry_category': 'pending', 'lucey_category': 'pending', 'volunteer_category': 'pending',
            'role': 'usability_pilot_not_training_or_holdout', 'zooniverse_subject_id': '',
            'measurement_url': 'https://pds-speclib.rsl.wustl.edu/measurement.aspx?lid=urn:nasa:pds:relab:data_reflectance:' + mid,
            'source_tab_url': files[mid + '.tab']['url'], 'source_xml_url': files[mid + '.xml']['url'],
            'source_tab_sha256': files[mid + '.tab']['sha256'], 'source_xml_sha256': files[mid + '.xml']['sha256'],
            'source_commit': config['source_commit'], 'point_count': len(values),
            'minimum_wavelength_nm': float(values[0, 0]), 'maximum_wavelength_nm': float(values[-1, 0]),
            'maximum_gap_nm': float(np.diff(values[:, 0]).max()),
            'image_sha256': sha(out / 'upload' / image_name)}
        index.append(metadata)
        native.extend({'subject_id': sid, 'measurement_id': mid, 'wavelength_nm': x, 'reflectance': y} for x, y in values)
        details = (f"RESEARCH ONLY · {mid} · specimen {row['specimen']} · {metadata['collection_provenance']}\n"
                   f"R750={float(row['r750']):.5f}; R950={float(row['r950']):.5f}; ratio={float(row['ratio_r950_r750']):.5f}; geometry 30/0/30°\n"
                   f"Fe prediction={float(row['predicted_elemental_fe_wt_percent']):.3f} wt%; conditional FeO equivalent={float(row['predicted_feo_equivalent_conditional']):.3f} wt%\n"
                   f"Upstream FeO claim={row['reference_feo_wt_percent']} wt%; chemical basis and fraction comparability UNVERIFIED")
        render(research / 'graphs' / image_name, values, config, ylim, sid, details)
        ax.set_visible(True)
        curve_axes(ax, values, config['wavelength_limits_nm'], ylim, mid + ' · Apollo ' + row['apollo_parent'])
    contact.tight_layout()
    contact.savefig(research / 'contact_sheet.png', dpi=110)
    plt.close(contact)
    write_csv(research / 'subject_index.csv', index)
    write_csv(research / 'native_spectra.csv', native)
    write_csv(out / 'upload/manifest.csv', [{'image': r['image'], '#subject_id': r['subject_id']} for r in index])
    write_csv(research / 'exclusions.csv', exclusions)
    claims = [r for r in read_csv(inventory_module.OUT / 'chemistry_claims.csv') if r['measurement_id'] in curves]
    write_csv(research / 'chemistry_associations.csv', claims)
    write_json(out / 'provenance/config.json', {**config, 'reflectance_limits': ylim})
    # Local media paths for a future client, NOT a submitted API request.
    write_json(research / 'upload_plan.json', {'status': 'local_plan_only_no_API_integration',
        'project_id': config['project_id'], 'workflow_id': config['workflow_id'],
        'subjects': [{'local_image': 'upload/' + r['image'], 'metadata': {'#subject_id': r['subject_id']}} for r in index]})
    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    ax.scatter([float(r['r750']) for r in index], [float(r['ratio_r950_r750']) for r in index], color='#1764a0')
    ax.plot(.01, 1.26, 'k*', ms=12, label='Original origin (0.01, 1.26)')
    for row in index:
        ax.annotate(row['apollo_parent'], (float(row['r750']), float(row['ratio_r950_r750'])), fontsize=8, xytext=(3, 3), textcoords='offset points')
    ax.set(xlabel='R750 (absolute reflectance)', ylabel='R950 / R750', title='Ten-parent usability subset · provisional chemistry links')
    ax.grid(alpha=.2)
    ax.legend()
    fig.text(.1, .015, 'No abundance rays: category thresholds pending. Radial distance is not calibrated maturity.', fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(research / 'lucey_plane.png')
    plt.close(fig)
    validation = validate_batch(out)
    report = {**validation, 'inventory_counts_reproduced': json.loads((inventory_module.OUT / 'summary.json').read_text()),
        'lucey_baseline_exact_file_agreement': True, 'cached_source_files_verified': len(files),
        'screened_spectra': len(retained), 'previous_exclusions_preserved': len(exclusions),
        'selection': config['selection'], 'selected_measurements': [r['measurement_id'] for r in selected],
        'not_selected_same_parent': [r['measurement_id'] for r in retained if r['measurement_id'] not in curves],
        'native_points_in_ten_graphs': len(native), 'plot_array_equality': 'exact_for_every_render',
        'category_status': 'pending_researcher_thresholds',
        'full_13_spectrum_parent_median_metrics': json.loads((diagnostic.OUT / 'metrics.json').read_text())['primary_parent_median_metrics'],
        'c2ls34': {'inventory_record': inventory['c2ls34'], 'decision': 'Rock chips: outside unconsolidated Tier A; not downloaded or parsed in this checkpoint'},
        'runtime_seconds': time.perf_counter() - started}
    write_json(out / 'provenance/batch_report.json', report)
    input_paths = [base / 'download_manifest.json', base / 'git_tree.json', raw / 'manifest.json', Path(config_path).resolve()]
    input_paths += [base / r['file'] for r in json.loads((base / 'download_manifest.json').read_text())['files']]
    input_paths += [raw / r['file'] for r in downloaded['files']]
    input_paths += list(original_inventory.glob('*.csv')) + [original_inventory / 'summary.json']
    input_paths += [baseline / name for name in ('per_spectrum.csv', 'per_parent_common_geometry.csv', 'native_spectra.csv', 'exclusions.json', 'metrics.json')]
    code_paths = [repo / 'scripts/apollo/build_inventory.py', repo / 'scripts/apollo/test_lucey1995.py',
                  repo / 'scripts/zooniverse/build_batch.py', Path(__file__).resolve()]
    provenance = {'created_utc': datetime.now(timezone.utc).isoformat(), 'source_commit': config['source_commit'],
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'command': 'PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 ' + shlex.join(sys.argv),
        'python': platform.python_version(), 'numpy': np.__version__, 'matplotlib': matplotlib.__version__,
        'pillow': Image.__version__, 'input_files': {str(p.relative_to(repo)): sha(p) for p in input_paths},
        'code_files': {str(p.relative_to(repo)): sha(p) for p in code_paths},
        'source_files': downloaded['files'], 'source_download_timestamp': 'not recorded in native subset manifest; no download this run',
        'baseline_reproduction': 'same implementation, same cached inputs; not independent validation',
        'parser': 'unchanged scripts/apollo/test_lucey1995.py:spectrum plus strict pilot checks',
        'scientific_limitations': ['FeO reporting basis unverified', 'grain-fraction chemistry comparability unresolved',
            '1995 calibration sample overlap unknown', 'no independent PDS retrieval', 'no orbital M3 transfer',
            'three upstream parent maturity claims are not exact-specimen validation'],
        'platform_reference': 'https://help.zooniverse.org/getting-started/example/',
        'platform_validation': 'CSV conventions checked against official documentation; no live upload or API validation',
        'image_budget': 'Conservative 600000-byte local cap; live project limits not queried'}
    write_json(out / 'provenance/manifest.json', provenance)
    (out / 'README.md').write_text(
        '# Ten-spectrum Apollo–RELAB usability pilot\n\n'
        'Generated from pinned native laboratory data. This is software/data reproduction, not FeO validation.\n\n'
        'Upload candidates: `upload/manifest.csv` and the ten PNGs in that folder only. '
        'Research metadata, chemistry and predictions stay in `research_only/`; do not upload them.\n\n'
        'See `provenance/batch_report.json` for counts/checks, `provenance/manifest.json` for commands/hashes, '
        'and `../../../docs/research/zooniverse_progress.md` for the complete methods, limitations and continuation instructions.\n\n'
        'All category assignments remain pending. No upload, public launch, classification retrieval or production expansion was performed.\n')
    paths = sorted(p for p in out.rglob('*') if p.is_file())
    (out / 'provenance/checksums.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in paths))
    return {**validate_batch(out), 'output': str(out), 'runtime_seconds': report['runtime_seconds']}
