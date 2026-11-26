"""Reconcile pinned ATLAS records without promoting parent chemistry to specimen truth."""
import csv
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

BASE=Path('data/reference/atlas_2026-11-23')
OUT=Path('results/apollo_inventory/2026-11-23')
COMMIT='b1d6f395339595af23064746ac6c86f3a5c1ad16'
PREFIX='M3_RELAB_Atlas_Crosswalk_v1/'

def read(name):
    with (BASE/name).open() as f: return list(csv.DictReader(f))

def unique(rows,key):
    result={r[key]:r for r in rows}
    if len(result)!=len(rows): raise ValueError('Duplicate key: '+key)
    return result

def num(s):
    try: return float(s)
    except (ValueError,TypeError): return None

def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    if OUT.exists(): raise FileExistsError('Preserve existing inventory; choose a new dated output')
    tree=json.loads((BASE/'git_tree.json').read_text());tree_by_path={x['path']:x for x in tree}
    manifest=json.loads((BASE/'download_manifest.json').read_text())
    for entry in manifest['files']:
        content=(BASE/entry['file']).read_bytes()
        assert hashlib.sha256(content).hexdigest()==entry['sha256']
        actual=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
        assert actual==tree_by_path[PREFIX+entry['upstream_path']]['sha']
    atlas=unique(read('atlas_samples.csv'),'atlas_sample_id')
    cross=unique(read('crosswalk.csv'),'measurement_id')
    spectra=unique(read('spectrum_index.csv'),'measurement_id')
    truth=unique(read('ground_truth.csv'),'relab_measurement_id')
    source=unique(read('source_chemistry.csv'),'sample_id')
    assert set(cross)==set(spectra)
    assert set(truth)<=set(spectra)
    inventory=[]; claims=[]; conflicts=[]
    for mid,s in sorted(spectra.items()):
        c=cross[mid]; g=truth.get(mid,{})
        parent=c['apollo_parent_sample'];a=atlas.get(parent,{})
        paths=[x['path'] for x in tree if Path(x['path']).name.lower()==mid.lower()+'.tab']
        path=next((p for p in paths if p.startswith('cartApollo2026/cartOrder/cartorder/')),paths[0] if paths else '')
        if g and g['i_atlas_sample']!=parent: conflicts.append({'measurement_id':mid,'crosswalk_parent':parent,'ground_truth_parent':g['i_atlas_sample']})
        low,high=num(s['data_wavelength_min_nm']),num(s['data_wavelength_max_nm'])
        covers=low is not None and high is not None and low<=750 and high>=950
        direct=num(g.get('feo_direct_wt_percent_mean')) is not None
        parentfeo=num(g.get('feo_parent_wt_percent_mean')) is not None
        maturity=num(g.get('is_feo_mean')) is not None
        scope=g.get('feo_target_scope','not_in_combined_dataset')
        review=('review_direct_association' if direct and covers else
                'parent_chemistry_only_review_fraction' if parentfeo and covers else
                'source_parent_claim_available_not_transferred' if parent in source and num(source[parent]['feo_wt_percent']) is not None and covers else
                'missing_750_950_range' if not covers else 'chemistry_link_missing_or_unreviewed')
        row={'measurement_id':mid,'relab_specimen_id':s['specimen_id'],'relab_specimen_name':s['specimen_name'],
          'apollo_parent':parent,'atlas_parent_present':int(parent in atlas),'atlas_match_type':c['match_type'],
          'crosswalk_needs_review':c['needs_review'],'material_type':s['material_type'],'material_subtypes':s['material_subtypes'],
          'atlas_lithology':a.get('lithology',''),'atlas_detail_url':a.get('detail_url',''),
          'spectral_file_in_pinned_repository':int(bool(path)),
          'spectral_file_url':f'https://github.com/zyskin/ATLAS/blob/{COMMIT}/{path}' if path else '',
          'spectrum_git_blob_sha1':tree_by_path[path]['sha'] if path else '',
          'spectrum_sha256_reported_by_index':s['measurement_data_sha256'],
          'range_min_nm':s['data_wavelength_min_nm'],'range_max_nm':s['data_wavelength_max_nm'],
          'range_brackets_750_950':int(covers),'point_count_reported':s['native_point_count'],
          'incidence_angle_deg':s['incidence_angle_deg'],'emission_angle_deg':s['emission_angle_deg'],
          'in_combined_dataset':int(bool(g)),'feo_scope_upstream':scope,
          'direct_feo_mean_wt_percent_upstream':g.get('feo_direct_wt_percent_mean',''),
          'parent_feo_mean_wt_percent_upstream':g.get('feo_parent_wt_percent_mean',''),
          'maturity_is_feo_mean_upstream':g.get('is_feo_mean',''),
          'source_index_parent_feo_available':int(parent in source and num(source[parent]['feo_wt_percent']) is not None),
          'r750_m3_band9_upstream':g.get('r750_direct_b09',''),'r950_m3_band19_upstream':g.get('r950_direct_b19',''),
          'review_queue':review,'independent_chemistry_validation':'not_performed',
          'thermal_content':'unresolved_term_not_assigned'}
        inventory.append(row)
        for analyte,field in [('FeO_direct','feo_direct_wt_percent_claims_json'),('FeO_parent','feo_parent_wt_percent_claims_json'),('Is_FeO','is_feo_claims_json')]:
            for claim in json.loads(g.get(field) or '[]'):
                claims.append({'measurement_id':mid,'apollo_parent':parent,'analyte':analyte,
                    'value':claim.get('value',''),'source_kind':claim.get('source_kind',''),
                    'scope':claim.get('scope',''),'association':claim.get('association',''),
                    'source_id':claim.get('source_id',''),'source_url':claim.get('source_url',''),
                    'reference':claim.get('reference',''),'note':claim.get('note',''),
                    'independently_reviewed':'no'})
    grouped=defaultdict(list)
    for r in inventory:
        if r['apollo_parent'] in atlas:grouped[r['apollo_parent']].append(r)
    parents=[]
    for pid,a in sorted(atlas.items()):
        rs=grouped[pid]
        parents.append({'apollo_parent':pid,'mission':a['mission'],'lithology':a['lithology'],
          'relab_measurements':len(rs),'measurement_ids':';'.join(r['measurement_id'] for r in rs),
          'range_brackets_750_950':sum(r['range_brackets_750_950'] for r in rs),
          'direct_feo_spectra_upstream':sum(num(r['direct_feo_mean_wt_percent_upstream']) is not None for r in rs),
          'maturity_spectra_upstream':sum(num(r['maturity_is_feo_mean_upstream']) is not None for r in rs),
          'source_index_parent_feo_available':int(pid in source and num(source[pid]['feo_wt_percent']) is not None),
          'atlas_url':a['detail_url'],
          'status':'spectra_in_this_RELAB_export' if rs else 'no_spectra_in_this_RELAB_export_not_global_absence'})
    summary={'date':'2026-11-23','upstream_commit':COMMIT,'downloaded_files_blob_verified':len(manifest['files']),
      'atlas_parent_records':len(atlas),'relab_measurements':len(spectra),
      'crosswalk_match_types':dict(Counter(r['atlas_match_type'] for r in inventory)),
      'atlas_parents_with_spectra':sum(p['relab_measurements']>0 for p in parents),
      'atlas_parents_without_spectra_in_this_export':sum(p['relab_measurements']==0 for p in parents),
      'spectral_files_present':sum(r['spectral_file_in_pinned_repository'] for r in inventory),
      'spectra_bracketing_750_950':sum(r['range_brackets_750_950'] for r in inventory),
      'combined_dataset_spectra':len(truth),'combined_dataset_parents':len({r['i_atlas_sample'] for r in truth.values()}),
      'feo_labelled_spectra':sum(num(r['feo_wt_percent_mean']) is not None for r in truth.values()),
      'feo_labelled_parents':len({r['i_atlas_sample'] for r in truth.values() if num(r['feo_wt_percent_mean']) is not None}),
      'direct_feo_spectra':sum(num(r['feo_direct_wt_percent_mean']) is not None for r in truth.values()),
      'direct_feo_parents':len({r['i_atlas_sample'] for r in truth.values() if num(r['feo_direct_wt_percent_mean']) is not None}),
      'maturity_spectra':sum(num(r['is_feo_mean']) is not None for r in truth.values()),
      'scope_counts':dict(Counter(r['feo_target_scope'] for r in truth.values())),
      'review_queue_counts':dict(Counter(r['review_queue'] for r in inventory)),
      'parent_id_conflicts':conflicts,'claim_rows_not_independent_assays':len(claims),
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'command':'python3 scripts/apollo/build_inventory.py',
      'limitations':['Crosswalk inherited, not independently established specimen identity',
        'Native spectral files verified in pinned tree; full curve values not yet read',
        'Wavelength extrema bracket targets but do not prove gap-free coverage or interpolation validity',
        'Upstream direct/parent claim scope retained; chemistry/maturity not independently checked against publications',
        'No matches outside this export inferred; no Lucey fit or FeO validation performed']}
    OUT.mkdir(parents=True)
    write('spectrum_inventory.csv',inventory);write('apollo_parent_inventory.csv',parents);write('chemistry_claims.csv',claims)
    direct=[r for r in inventory if r['review_queue']=='review_direct_association']
    write('direct_association_review_queue.csv',direct)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
