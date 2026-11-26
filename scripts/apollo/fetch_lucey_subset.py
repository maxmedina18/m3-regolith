"""Download the preselected 35 unconsolidated-mixture spectra and linked chemistry.
Files are pinned to the audited ATLAS commit and verified against Git blob hashes.
"""
import csv,json,hashlib,urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
BASE=Path('data/reference/atlas_2026-11-23')
OUT=BASE/'lucey_subset'
COMMIT='b1d6f395339595af23064746ac6c86f3a5c1ad16'

def main():
    rows=list(csv.DictReader(open('results/apollo_inventory/2026-11-23/direct_association_review_queue.csv')))
    selected=[r for r in rows if r['material_type']=='Unconsolidated Mixture']
    ground={r['relab_measurement_id']:r for r in csv.DictReader((BASE/'ground_truth.csv').open())}
    tree={x['path']:x for x in json.loads((BASE/'git_tree.json').read_text())}
    prefix='cartApollo2026/cartOrder/cartorder/'
    paths=set()
    for r in selected:
        mid=r['measurement_id']
        tab_path=r['spectral_file_url'].split('/'+COMMIT+'/',1)[1]
        paths.update([tab_path,str(Path(tab_path).with_suffix('.xml'))])
        for claim in json.loads(ground[mid]['feo_direct_wt_percent_claims_json']):
            if claim['source_kind']!='relab_ancillary_chemistry': raise ValueError('Unexpected direct source')
            paths.update(prefix+'ancillary/'+claim['source_id']+ext for ext in ('.csv','.xml'))
    OUT.mkdir(exist_ok=True)
    def fetch(path):
        expected=tree[path]['sha']; url=f'https://raw.githubusercontent.com/zyskin/ATLAS/{COMMIT}/{path}'
        target=OUT/Path(path).name
        data=target.read_bytes() if target.exists() else urllib.request.urlopen(url,timeout=60).read()
        actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if actual!=expected: raise ValueError('Blob mismatch: '+path)
        if not target.exists(): target.write_bytes(data)
        return {'file':target.name,'url':url,'git_blob_sha1':actual,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
    with ThreadPoolExecutor(max_workers=4) as pool: files=list(pool.map(fetch,sorted(paths)))
    (OUT/'manifest.json').write_text(json.dumps({'commit':COMMIT,'selection':'All 35 upstream direct-chemistry records with material_type Unconsolidated Mixture; selected before predictions','files':files},indent=2)+'\n')
    print('Verified files:',len(files),'Total bytes:',sum(f['bytes'] for f in files))
if __name__=='__main__':main()
