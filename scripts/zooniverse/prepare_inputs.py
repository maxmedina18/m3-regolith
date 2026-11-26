"""Restore pinned research inputs and generate local baselines from a clean checkout."""
import json, urllib.request, hashlib, contextlib, io
from pathlib import Path
from lunar_m3.zooniverse.relab_batch import load_research_script

def main():
 base=Path('data/reference/atlas_2026-11-23');base.mkdir(parents=True,exist_ok=True)
 manifest=json.loads(Path('configs/relab_source_manifest.json').read_text())
 for item in manifest['files']:
  p=base/item['file'];data=p.read_bytes() if p.exists() else urllib.request.urlopen(item['url'],timeout=90).read()
  if hashlib.sha256(data).hexdigest()!=item['sha256']:raise ValueError(item['file'])
  if not p.exists():p.write_bytes(data)
 if not (base/'download_manifest.json').exists():(base/'download_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 if not (base/'git_tree.json').exists():
  url='https://api.github.com/repos/zyskin/ATLAS/git/trees/'+manifest['commit']+'?recursive=1'
  response=json.load(urllib.request.urlopen(url,timeout=90))
  if response.get('truncated'):raise ValueError('Truncated upstream tree')
  (base/'git_tree.json').write_text(json.dumps(response['tree'],indent=2)+'\n')
 with contextlib.redirect_stdout(io.StringIO()):
  for script,destination in [('build_inventory.py','results/apollo_inventory/2026-11-23'),('fetch_lucey_subset.py',''),('test_lucey1995.py','results/lucey1995/2026-11-23_reviewed')]:
   if not destination or not Path(destination).exists():load_research_script(Path('scripts/apollo')/script).main()
 print('Pinned inputs and local baseline ready; existing results preserved.')
if __name__=='__main__':main()
