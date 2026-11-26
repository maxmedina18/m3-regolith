"""Frozen-formula, conditional FeO-equivalent diagnostic; not chemical validation.
Equation transcribed from user-supplied Lucey1995 Figures 2 and 3.
"""
import csv,json,hashlib,math,platform,subprocess,re
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path('data/reference/atlas_2026-11-23')
RAW=BASE/'lucey_subset'
OUT=Path('results/lucey1995/2026-11-23_reviewed')
FE_FRACTION=55.845/(55.845+15.999)

def get(root,name):
    return root.findtext('.//{*}'+name)

def predict(r750,r950):
    if not (math.isfinite(r750) and math.isfinite(r950) and r750>0.01 and r950>=0):
        raise ValueError('Outside chosen x>origin, positive-reflectance domain')
    theta=-math.atan((r950/r750-1.26)/(r750-0.01))
    fe=17.83*theta-6.82
    return theta,fe,fe/FE_FRACTION

def spectrum(mid):
    root=ET.parse(RAW/(mid+'.xml')).getroot()
    tab=root.find('.//{*}Table_Character')
    if tab is None:raise ValueError('Unsupported table layout')
    fields=tab.findall('.//{*}Field_Character')
    f={get(x,'name').lower():x for x in fields}
    wave=f['wavelength']; refl=f['reflectance']
    if get(wave,'unit')!='nm':raise ValueError('Explicit nm units required')
    offset=int(get(tab,'offset'));n=int(get(tab,'records'))
    length=int(get(tab,'record_length'));data=(RAW/(mid+'.tab')).read_bytes()
    vals=[]
    for i in range(n):
        rec=data[offset+i*length:offset+(i+1)*length]
        pair=[]
        for field in (wave,refl):
            start=int(get(field,'field_location'))-1
            pair.append(float(rec[start:start+int(get(field,'field_length'))]))
        vals.append(pair)
    a=np.array(vals)
    if not np.all(np.isfinite(a)) or not np.all(np.diff(a[:,0])>0):raise ValueError('Invalid or nonmonotonic source')
    targets=[]
    for w in (750.,950.):
        ii=np.flatnonzero(a[:,0]==w)
        if len(ii)!=1:raise ValueError('Exact target wavelength absent; no interpolation in this run')
        targets.append(float(a[ii[0],1]))
    return root,a,targets

def metrics(rows):
    if not rows:return {'n':0}
    true=np.array([r['reference_feo_wt_percent'] for r in rows]);pred=np.array([r['predicted_feo_equivalent_conditional'] for r in rows]);err=pred-true
    denom=float(np.sum((true-true.mean())**2))
    return {'n':len(rows),'mae_wt_percent':float(np.mean(abs(err))),'rmse_wt_percent':float(np.sqrt(np.mean(err**2))),
      'bias_predicted_minus_reference':float(err.mean()),'max_absolute_error':float(max(abs(err))),
      'r2':1-float(np.sum(err**2))/denom if denom else None,'negative_predictions':int(sum(pred<0))}

def main():
    if OUT.exists():raise FileExistsError('Use a new output directory')
    download=json.loads((RAW/'manifest.json').read_text())
    for f in download['files']:assert hashlib.sha256((RAW/f['file']).read_bytes()).hexdigest()==f['sha256']
    ground={r['relab_measurement_id']:r for r in csv.DictReader((BASE/'ground_truth.csv').open())}
    inv=list(csv.DictReader(open('results/apollo_inventory/2026-11-23/direct_association_review_queue.csv')))
    selected=[r for r in inv if r['material_type']=='Unconsolidated Mixture']
    rows=[];excluded=[];curves=[]
    for r in selected:
        mid=r['measurement_id'];g=ground[mid]
        try:
            root,a,(r750,r950)=spectrum(mid)
            assert get(root,'specimen_id')==r['relab_specimen_id']
            assert get(root,'specimen_name')==r['relab_specimen_name']
            claimlist=json.loads(g['feo_direct_wt_percent_claims_json'])
            values=[];citations=[]
            for claim in claimlist:
                lid='urn:nasa:pds:relab:data_ancillary_chemistry:'+claim['source_id']
                assert lid in [x.text for x in root.findall('.//{*}lid_reference')]
                chem=list(csv.DictReader((RAW/(claim['source_id']+'.csv')).open()))
                matched=[c for c in chem if c['Specimen_ID'].upper()==r['relab_specimen_id'].upper() and c['Phase'].strip().lower()=='bulk' and float(c['x_FeO_percent'])==float(claim['value'])]
                if not matched:raise ValueError('Chemistry specimen/bulk/value association not reproduced')
                note=matched[0]['Additional_Notes']
                explicit_parents=re.findall(r'(?:sample|soil)\s*#\s*(\d{5})',note,re.I)
                if any(pid!=r['apollo_parent'] for pid in explicit_parents):
                    raise ValueError('Chemistry notes explicitly identify parent '+','.join(explicit_parents)+' but spectrum parent is '+r['apollo_parent'])
                values.append(float(claim['value']));citations.append(matched[0]['Sources_And_Methods'].strip())
            ref=float(np.mean(values));assert abs(ref-float(g['feo_direct_wt_percent_mean']))<1e-10
            theta,fe,feoeq=predict(r750,r950)
            inc=float(get(root,'incidence_angle'));em=float(get(root,'emission_angle'));phase=float(get(root,'phase_angle'))
            rows.append({'measurement_id':mid,'apollo_parent':r['apollo_parent'],'specimen':r['relab_specimen_name'],
              'specimen_id':r['relab_specimen_id'],'measurement_date':get(root,'measurement_date_time'),
              'incidence_deg':inc,'emission_deg':em,'phase_deg':phase,
              'common_geometry_30_0_30':inc==30 and em==0 and phase==30,
              'r750':r750,'r950':r950,'ratio_r950_r750':r950/r750,'theta_radians':theta,
              'predicted_elemental_fe_wt_percent':fe,'predicted_feo_equivalent_conditional':feoeq,
              'reference_feo_wt_percent':ref,'residual_feo_equivalent':feoeq-ref,
              'maturity_is_feo_upstream_parent':g['is_feo_mean'],
              'chemistry_csv_and_lid_check':'passed','chemistry_basis_total_iron_as_feo':'unverified',
              'chemistry_references':' | '.join(citations),
              'same_parent_in_original_1995_calibration':'not_checked'})
            curves.extend({'measurement_id':mid,'wavelength_nm':x,'reflectance':y} for x,y in a)
        except (ValueError,AssertionError,KeyError) as e:excluded.append({'measurement_id':mid,'reason':str(e) or 'identity/metadata assertion failed'})
    primary=[r for r in rows if r['common_geometry_30_0_30']]
    parents=[]
    for pid in sorted({r['apollo_parent'] for r in primary}):
        rr=[r for r in primary if r['apollo_parent']==pid]
        # Parent-weighted descriptive summary; no fitted parameters or training split.
        parents.append({'apollo_parent':pid,'measurement_count':len(rr),'measurement_ids':';'.join(r['measurement_id'] for r in rr),
          'reference_feo_wt_percent':float(np.median([r['reference_feo_wt_percent'] for r in rr])),
          'predicted_feo_equivalent_conditional':float(np.median([r['predicted_feo_equivalent_conditional'] for r in rr]))})
    OUT.mkdir(parents=True)
    def save(name,rs):
        if not rs:return
        with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    save('per_spectrum.csv',rows);save('per_parent_common_geometry.csv',parents);save('native_spectra.csv',curves)
    (OUT/'exclusions.json').write_text(json.dumps(excluded,indent=2)+'\n')
    summary={'status':'exploratory_conditional_diagnostic_not_validated_chemistry','selected_records':len(selected),'evaluated_records':len(rows),
      'exclusions':excluded,'common_geometry_spectra':len(primary),'parents_common_geometry':len(parents),
      'formula':{'origin':[.01,1.26],'theta':'-atan((R950/R750-1.26)/(R750-0.01))','Fe_wt_percent':'17.83*theta-6.82','angle_unit':'radian','refit':False,'clipping':False},
      'FeO_equivalence_assumption':'Reference FeO represents total iron as FeO equivalent; not confirmed from original chemistry references. Metrics below are conditional on this assumption.',
      'Fe_mass_fraction_in_FeO':FE_FRACTION,'wavelength_sampling':'Exact native 750 and 950 nm only, no interpolation/normalization',
      'primary_parent_median_metrics':metrics(parents),'common_geometry_spectrum_metrics':metrics(primary),'all_geometry_spectrum_metrics':metrics(rows),
      'maturity_labelled_spectra':sum(bool(r['maturity_is_feo_upstream_parent']) for r in rows),
      'maturity_labelled_parents':len({r['apollo_parent'] for r in rows if r['maturity_is_feo_upstream_parent']}),
      'measurement_dates':sorted({r['measurement_date'] for r in rows}),
      'limitations':['Not an independent holdout; overlap with original calibration samples unknown',
        'PDS labels and linked chemistry CSVs checked in pinned GitHub mirror, not independently downloaded from PDS',
        'Original analytical publications and grain-fraction matching not independently audited',
        'Maturity values are upstream parent associations, not verified exact-specimen measurements',
        'No photometric correction to match 1995 reflectance convention; nominal geometry restriction only',
        'No M3 orbital predictions or geological interpretation in this test']}
    (OUT/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    prov={'upstream_commit':download['commit'],'input_manifest_sha256':hashlib.sha256((RAW/'manifest.json').read_bytes()).hexdigest(),
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__,
      'command':'PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-lucey-mpl python3 scripts/apollo/test_lucey1995.py',
      'equation_source':'User-supplied images of Lucey et al. 1995 Figures 2 and 3; full original PDF absent at former Downloads path',
      'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
    (OUT/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
    fig,axs=plt.subplots(1,2,figsize=(13,5.5),dpi=150)
    ax=axs[0];sc=ax.scatter([r['r750'] for r in primary],[r['ratio_r950_r750'] for r in primary],c=[r['reference_feo_wt_percent'] for r in primary],cmap='viridis',s=55,edgecolors='black',linewidths=.4)
    ax.plot(.01,1.26,'r*',ms=13,label='1995 origin')
    for deg in (20,40,60):
        x=np.array([.01,.45]);ax.plot(x,1.26-np.tan(np.deg2rad(deg))*(x-.01),color='gray',alpha=.4,ls='--')
    ax.set(xlabel='R750 (absolute reflectance)',ylabel='R950 / R750',title='Apollo laboratory spectra: common geometry',ylim=(.45,1.4));ax.legend(fontsize=8)
    fig.colorbar(sc,ax=ax,label='Linked FeO claim (wt%; source review incomplete)')
    ax=axs[1];ax.scatter([r['reference_feo_wt_percent'] for r in parents],[r['predicted_feo_equivalent_conditional'] for r in parents],color='#195d8a')
    for r in parents:ax.annotate(r['apollo_parent'],(r['reference_feo_wt_percent'],r['predicted_feo_equivalent_conditional']),fontsize=7,xytext=(3,3),textcoords='offset points')
    limits=[min(0,min(r['predicted_feo_equivalent_conditional'] for r in parents))-1,max(25,max(r['predicted_feo_equivalent_conditional'] for r in parents))+1]
    ax.plot(limits,limits,'k--',lw=1);ax.set(xlim=limits,ylim=limits,xlabel='Linked FeO claim (wt%)',ylabel='Predicted FeO equivalent (conditional wt%)',title='Equal parent weight: median predictions')
    for ax in axs:ax.grid(alpha=.2)
    fig.suptitle('Lucey 1995 exploratory test — chemical-basis assumption unverified',fontsize=12)
    fig.tight_layout();fig.savefig(OUT/'lucey_plane_and_predictions.png');plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
