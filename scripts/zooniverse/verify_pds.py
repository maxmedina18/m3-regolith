"""Independent PDS retrieval and whitespace-parser comparison; no source edits."""
import argparse, csv, json, hashlib, urllib.request, concurrent.futures, io, math
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lunar_m3.zooniverse import relab_batch as b

def main():
 p=argparse.ArgumentParser();p.add_argument('--pilot',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 raw=Path('data/reference/pds_relab_independent');raw.mkdir(parents=True,exist_ok=True)
 rows=b.read_csv(a.pilot/'research_only/subject_index.csv'); files=[]
 def fetch(item):
  mid,ext=item;name=mid+'.'+ext;url='https://pds-geosciences.wustl.edu/speclib/urn-nasa-pds-relab/data_reflectance/bdr2/'+name
  # Always retrieve from PDS, never substitute the ATLAS cache.
  data=urllib.request.urlopen(url,timeout=90).read()
  target=raw/name
  if target.exists() and target.read_bytes()!=data:raise ValueError('PDS content changed: '+name)
  if not target.exists():target.write_bytes(data)
  return {'file':name,'url':url,'sha256':hashlib.sha256(data).hexdigest(),'retrieved_utc':datetime.now(timezone.utc).isoformat()}
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:files=list(pool.map(fetch,[(r['measurement_id'],e) for r in rows for e in ('tab','xml')]))
 a.output.mkdir(parents=True)
 diag=b.load_research_script(Path('scripts/apollo/test_lucey1995.py'))
 saved=b.read_csv(a.pilot/'research_only/native_spectra.csv');results=[];residuals=[]
 for r in rows:
  mid=r['measurement_id'];root=ET.parse(raw/(mid+'.xml')).getroot()
  # Independent line/whitespace parse, not the production fixed-byte parser.
  lines=(raw/(mid+'.tab')).read_text().splitlines();n=int(lines[0].strip())
  values=np.loadtxt(io.StringIO('\n'.join(lines[1:1+n])))
  if values.shape!=(n,2):raise ValueError('Unexpected PDS table layout')
  units=root.findtext('.//{*}Field_Character/{*}unit')
  if units!='nm':raise ValueError('Explicit nm required')
  old=np.array([[float(x['wavelength_nm']),float(x['reflectance'])] for x in saved if x['measurement_id']==mid])
  _,render_values,_=b.read_native(diag,mid)
  fig,axes=plt.subplots(2,1,figsize=(9,7),height_ratios=[3,1])
  line=b.curve_axes(axes[0],render_values,[300,2600],[0,.4],'PDS comparison: '+mid)
  rendered=line.get_xydata()
  axes[0].plot(values[:,0],values[:,1],'--',color='orange',label='Original PDS');line.set_label('Pilot renderer');axes[0].legend()
  delta=old-values;rd=rendered-values
  axes[1].plot(values[:,0],delta[:,1]);axes[1].set(xlabel='Wavelength (nm)',ylabel='Pilot − PDS')
  fig.tight_layout();fig.savefig(a.output/(mid+'_overlay.png'));plt.close(fig)
  r750=float(values[values[:,0]==750,1].item());r950=float(values[values[:,0]==950,1].item())
  theta=-math.atan((r950/r750-1.26)/(r750-.01));fe=17.83*theta-6.82;feo=fe/(55.845/(55.845+15.999))
  expected=[float(r[k]) for k in ('r750','r950','theta_radians','predicted_elemental_fe_wt_percent','predicted_feo_equivalent_conditional')]
  pred_diff=max(abs(x-y) for x,y in zip([r750,r950,theta,fe,feo],expected))
  identity=root.findtext('.//{*}specimen_id')==r['specimen_id'] and root.findtext('.//{*}specimen_name')==r['specimen']
  hashes={e:b.sha(raw/(mid+'.'+e))==b.sha(diag.RAW/(mid+'.'+e)) for e in ('tab','xml')}
  passed=identity and np.array_equal(values,old) and np.array_equal(values,rendered) and pred_diff==0
  results.append({'measurement_id':mid,'subject_id':r['subject_id'],'pairs':n,'identity_match':identity,'source_hash_matches':hashes,'max_wavelength_difference':float(abs(delta[:,0]).max()),'max_reflectance_difference':float(abs(delta[:,1]).max()),'max_renderer_difference':float(abs(rd).max()),'max_prediction_difference':pred_diff,'status':'PASS' if passed else 'FAIL'})
  residuals.extend({'measurement_id':mid,'wavelength_nm':x,'reflectance_residual':y} for x,y in zip(values[:,0],delta[:,1]))
 b.write_csv(a.output/'residuals.csv',residuals)
 b.write_json(a.output/'verification.json',{'status':'PASS' if all(r['status']=='PASS' for r in results) else 'FAIL','sources':files,'results':results,'pairs':sum(r['pairs'] for r in results),'script_sha256':b.sha(__file__),'numpy':np.__version__,'matplotlib':matplotlib.__version__})
 print(json.dumps(results,indent=2))
if __name__=='__main__':main()
