"""Deterministic expanded RELAB subjects with resumable source-verified retrieval."""
import concurrent.futures as futures
import hashlib
import io
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from . import relab_batch as b

COMMIT='b1d6f395339595af23064746ac6c86f3a5c1ad16'
PDS='https://pds-geosciences.wustl.edu/speclib/urn-nasa-pds-relab/data_reflectance/'


def retrieve(url, path, blob=None, retries=3):
    """Verified cache entry; partial downloads never become completed files."""
    path=Path(path);record=path.with_suffix(path.suffix+'.retrieval.json')
    def check(data):
        if blob and hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=blob:
            raise ValueError('Pinned Git blob mismatch: '+url)
    if path.exists():
        data=path.read_bytes();check(data)
        if not record.exists() or json.loads(record.read_text())['sha256']!=hashlib.sha256(data).hexdigest():
            raise ValueError('Cache provenance/checksum missing or changed: '+str(path))
        return json.loads(record.read_text())
    error=None
    for attempt in range(retries):
        try:
            data=urllib.request.urlopen(url,timeout=45).read();check(data)
            path.parent.mkdir(parents=True,exist_ok=True)
            metadata={'url':url,'sha256':hashlib.sha256(data).hexdigest(),'git_blob_sha1':blob,
                      'bytes':len(data),'retrieved_utc':datetime.now(timezone.utc).isoformat()}
            # Metadata first: an interrupted write is detected rather than trusted.
            record.write_text(json.dumps(metadata,indent=2)+'\n')
            partial=path.with_suffix(path.suffix+'.partial');partial.write_bytes(data);partial.replace(path)
            return metadata
        except Exception as exc:
            error=exc
            if attempt+1<retries:time.sleep(2**attempt)
    raise RuntimeError(str(error))


def build(repo, output, count, population='exploratory', workers=4, retries=3):
    start=time.perf_counter();repo=Path(repo);output=Path(output)
    if output.exists():raise FileExistsError(output)
    if count<1 or not 1<=workers<=16 or retries<1:raise ValueError('Invalid operational settings')
    base=repo/'data/reference/atlas_2026-11-23'
    inventory=b.read_csv(repo/'results/apollo_inventory/2026-11-23/spectrum_inventory.csv')
    b.unique(inventory,'measurement_id')
    tree={x['path']:x for x in json.loads((base/'git_tree.json').read_text())}
    excluded={x['measurement_id']:x['reason'] for x in json.loads((repo/'results/lucey1995/2026-11-23_reviewed/exclusions.json').read_text())}
    screened={x['measurement_id'] for x in b.read_csv(repo/'results/lucey1995/2026-11-23_reviewed/per_spectrum.csv')}
    cache=repo/'data/reference/relab_expanded';cache.mkdir(parents=True,exist_ok=True)
    locations={}
    for directory in ('bdr2','bdr3','ftir1','ftir2'):
        path=cache/(directory+'.html');retrieve(PDS+directory+'/',path,retries=retries)
        for name in re.findall(r'href="[^"]*/([^/"?]+\.(?:xml|tab))"',path.read_text(),re.I):
            locations.setdefault(name.lower(),[]).append(directory)
    candidates=[];eligibility=[]
    for row in sorted(inventory,key=lambda x:x['measurement_id']):
        mid=row['measurement_id'];reason=''
        if mid in excluded:reason='historical_chemistry_discrepancy: '+excluded[mid]
        elif population=='screened' and mid not in screened:reason='outside_screened_population'
        elif population=='direct' and not row['direct_feo_mean_wt_percent_upstream']:reason='no_direct_claim'
        elif row['atlas_parent_present']!='1':reason='not_matched_to_Atlas_parent'
        elif not (300<=float(row['range_min_nm'])<=750 and 950<=float(row['range_max_nm'])<=2600):reason='outside_comparable_300_2600_nm_window'
        if reason:eligibility.append({'measurement_id':mid,'status':'excluded','reason':reason})
        else:candidates.append(row)
    def inspect(row):
        mid=row['measurement_id']
        try:
            source=[]
            tabpath=row['spectral_file_url'].split('/'+COMMIT+'/',1)[1]
            for ext in ('tab','xml'):
                upstream=str(Path(tabpath).with_suffix('.'+ext));name=mid+'.'+ext
                source.append(retrieve('https://raw.githubusercontent.com/zyskin/ATLAS/'+COMMIT+'/'+upstream,cache/'atlas'/name,tree[upstream]['sha'],retries))
                dirs=locations.get(name,[])
                if len(dirs)!=1:raise ValueError('PDS source location absent or ambiguous: '+name)
                source.append(retrieve(PDS+dirs[0]+'/'+name,cache/'pds'/name,retries=retries))
            module=b.load_research_script(repo/'scripts/apollo/test_lucey1995.py');module.RAW=cache/'atlas'
            root,values,(r750,r950)=b.read_native(module,mid)
            if module.get(root,'specimen_id')!=row['relab_specimen_id'] or module.get(root,'specimen_name')!=row['relab_specimen_name']:raise ValueError('Inventory/specimen mismatch')
            pds=ET.parse(cache/'pds'/(mid+'.xml')).getroot()
            for field in ('specimen_id','specimen_name'):
                if module.get(pds,field)!=module.get(root,field):raise ValueError('PDS specimen mismatch')
            table=pds.find('.//{*}Table_Character');get=module.get
            fields=table.findall('.//{*}Field_Character')
            if [get(f,'name').lower() for f in fields[:2]]!=['wavelength','reflectance'] or get(fields[0],'unit')!='nm':raise ValueError('Unsupported independent PDS layout')
            data=(cache/'pds'/(mid+'.tab')).read_bytes()[int(get(table,'offset')):]
            independent=np.loadtxt(io.StringIO('\n'.join(data.decode().splitlines()[:int(get(table,'records'))])),usecols=(0,1))
            if not np.array_equal(values,independent):raise ValueError('PDS numerical disagreement')
            theta,fe,feo=module.predict(r750,r950)
            if values[0,0]<300 or values[-1,0]>2600:raise ValueError('Native range outside configured window')
            return {'row':row,'root':root,'values':values,'sources':source,'prediction':(r750,r950,theta,fe,feo)},None
        except Exception as exc:
            failure={'measurement_id':mid,'status':'excluded','reason':str(exc)}
            folder=cache/'failures';folder.mkdir(exist_ok=True)
            b.write_json(folder/(mid+'.json'),failure)
            return None,failure
    selected=[]
    # Bounded chunks allow resume without downloading every candidate for a small run.
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0,len(candidates),workers):
            for value,error in pool.map(inspect,candidates[offset:offset+workers]):
                if error:eligibility.append(error)
                elif len(selected)<count:selected.append(value)
            if len(selected)>=count:break
    if not selected:raise ValueError('No eligible spectra; inspect cached sources and selection policy')
    output.mkdir(parents=True);(output/'upload').mkdir();research=output/'research_only';research.mkdir();(output/'provenance').mkdir()
    config={'image_pixels':[1200,720],'dpi':120,'wavelength_limits_nm':[300,2600],'image_max_bytes':600000}
    ymax=float(max(x['values'][:,1].max() for x in selected)*1.08)
    index=[];native=[];source_records=[]
    for item in selected:
        row=item['row'];mid=row['measurement_id'];values=item['values'];root=item['root']
        sid='s_'+hashlib.sha256((COMMIT+':'+mid).encode()).hexdigest()[:16];name=sid+'.png'
        b.render(output/'upload'/name,values,config,[0,ymax],sid)
        r750,r950,theta,fe,feo=item['prediction']
        index.append({**row,'subject_id':sid,'image':name,'specimen':row['relab_specimen_name'],
          'population':population,'reference_status':'provisional_screened' if mid in screened else 'direct_claim_unreviewed' if row['direct_feo_mean_wt_percent_upstream'] else 'exploratory_not_reference',
          'collection_provenance':root.findtext('.//{*}specimen_collection_location'),
          'specimen_description':root.findtext('.//{*}specimen_description'),
          'grain_min':root.findtext('.//{*}specimen_min_size'),'grain_max':root.findtext('.//{*}specimen_max_size'),
          'phase_angle':root.findtext('.//{*}phase_angle'),
          'r750':r750,'r950':r950,'theta_radians':theta,'predicted_elemental_fe_wt_percent':fe,
          'predicted_feo_equivalent_conditional':feo,'chemistry_basis':'unverified',
          'independent_pds_max_difference':0.,'image_sha256':b.sha(output/'upload'/name)})
        native.extend({'subject_id':sid,'measurement_id':mid,'wavelength_nm':w,'reflectance':v} for w,v in values)
        source_records.append({'measurement_id':mid,'files':item['sources'],
          'source_byte_equal':{ext:b.sha(cache/'atlas'/(mid+'.'+ext))==b.sha(cache/'pds'/(mid+'.'+ext)) for ext in ('tab','xml')}})
        eligibility.append({'measurement_id':mid,'status':'generated','reason':'exact_native_750_950_and_PDS_agreement'})
    for start_page in range(0,len(selected),20):
        fig,axes=plt.subplots(5,4,figsize=(16,16))
        for ax in axes.flat:ax.set_visible(False)
        for ax,item in zip(axes.flat,selected[start_page:start_page+20]):
            ax.set_visible(True);b.curve_axes(ax,item['values'],[300,2600],[0,ymax],item['row']['measurement_id'])
        fig.tight_layout();fig.savefig(research/f'contact_{start_page//20+1:03d}.png',dpi=90);plt.close(fig)
    b.write_csv(research/'subject_index.csv',index);b.write_csv(research/'native_spectra.csv',native)
    b.write_csv(research/'eligibility.csv',eligibility)
    b.write_csv(output/'upload/manifest.csv',[{'image':r['image'],'#subject_id':r['subject_id']} for r in index])
    claims=[r for r in b.read_csv(repo/'results/apollo_inventory/2026-11-23/chemistry_claims.csv') if r['measurement_id'] in {x['measurement_id'] for x in index}]
    b.write_csv(research/'chemistry_associations.csv',claims,fields=list(claims[0]) if claims else ['measurement_id','analyte','value','scope'])
    b.write_json(output/'provenance/config.json',{**config,'reflectance_limits':[0,ymax]})
    b.write_json(output/'provenance/sources.json',source_records)
    report={'requested':count,'inventory_records':len(inventory),'catalog_candidates':len(candidates),'generated':len(index),
      'distinct_parents':len({r['apollo_parent'] for r in index}),'population':population,
      'materials':dict(Counter(r['material_type'] for r in index)),
      'geometry':dict(Counter(str((r['incidence_angle_deg'],r['emission_angle_deg'],r['phase_angle'])) for r in index)),
      'exact_native_eligible_and_independently_verified':len(index),'max_numerical_difference':0.,'native_pairs':len(native),
      'exclusion_reasons':dict(Counter(r['reason'] for r in eligibility if r['status']=='excluded')),
      'runtime_seconds':time.perf_counter()-start,'source_commit':COMMIT,
      'limitations':['No chemistry validation','Repeated parents are not independent chemical assays','Conditional FeO basis unresolved','Only exact native targets accepted; failed spectra documented separately'],
      'validation':b.validate_batch(output),'code_sha256':b.sha(__file__)}
    report['storage_bytes_before_report']=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    b.write_json(output/'provenance/report.json',report)
    (output/'provenance/checksums.sha256').write_text(''.join(f'{b.sha(p)}  {p.relative_to(output)}\n' for p in sorted(output.rglob('*')) if p.is_file() and p.name!='checksums.sha256'))
    return {'generated':len(index),'parents':report['distinct_parents'],'independent_verified':len(index),'output':str(output)}
