import json
import pytest
from lunar_m3.zooniverse.feedback import classify_rows, consensus

INDEX={'s_test':{'image':'s_test.png'}}
def row(cid='1',user='test1',live=False,created='2026-11-26 07:52:38 UTC'):
 return dict(classification_id=cid,user_id=user,workflow_id='33410',workflow_version='12.15',created_at=created,
  gold_standard='',expert='',subject_ids='999',metadata=json.dumps({'live_project':live,'finished_at':'2026-11-26T07:52:38Z'}),
  annotations=json.dumps([{'task':'T0','value':'High FeO candidate'}]),subject_data=json.dumps({'999':{'#subject_id':'s_test','image':'s_test.png'}}))

def test_real_export_timestamp_format_and_test_separation():
 r=classify_rows([row()],INDEX,set())[0]
 assert r['disposition']=='accepted' and r['stream']=='test' and r['metadata_match']

def test_repeats_preserve_records_and_earliest_vote():
 later=row('2',created='2026-11-26T08:00:00Z');early=row()
 r=classify_rows([later,early,early],INDEX,set())
 assert len(r)==3
 assert [x['disposition'] for x in r]==['duplicate_voter_subject','accepted','duplicate_classification_id']

def test_conflicting_ids_quarantined():
 a=row();b=row();b['annotations']=json.dumps([{'task':'T0','value':'Low FeO candidate'}])
 assert all(x['disposition']=='missing_or_conflicting_classification_id' for x in classify_rows([a,b],INDEX,set()))

@pytest.mark.parametrize('field,value',[('workflow_id','0'),('workflow_version','12.150')])
def test_exact_workflow_filter(field,value):
 a=row();a[field]=value
 assert classify_rows([a],INDEX,set())[0]['disposition']=='other_workflow_or_version'

def test_demo_not_silently_mapped_to_known_spectrum():
 assert classify_rows([row()],INDEX,{'999'})[0]['stream']=='demonstration'

@pytest.mark.parametrize('field,value',[('annotations','oops'),('annotations','[{"task":"T1","value":"High FeO candidate"}]'),('subject_data','{"999":{"#subject_id":"s_test","image":"other.png"}}')])
def test_bad_records_quarantined(field,value):
 a=row();a[field]=value
 assert classify_rows([a],INDEX,set())[0]['disposition']=='malformed_or_incomplete'

def test_unknown_live_and_anonymous_unresolved():
 assert classify_rows([row(live=None)],INDEX,set())[0]['disposition']=='unknown_live_status'
 assert classify_rows([row(user='')],INDEX,set())[0]['disposition']=='anonymous_identity_unresolved'

def test_test_and_scientific_dedup_separate():
 assert all(r['disposition']=='accepted' for r in classify_rows([row(),row('2',live=True)],INDEX,set()))

@pytest.mark.parametrize('votes,n,threshold,expected',[([],3,.67,'pending'),(['high'],3,.67,'pending'),(['high','low'],2,.6,'pending'),(['high','high','low'],3,.67,'pending'),(['high','high','low'],3,.66,'high'),(['uncertain']*3,3,.67,'uncertain'),(['poor_quality']*3,3,.67,'poor_quality')])
def test_consensus(votes,n,threshold,expected):
 assert consensus(votes,n,threshold)[0]==expected

@pytest.mark.parametrize('size',[3,10,12])
def test_private_end_to_end_copies_and_repeatability(tmp_path,size):
 import csv,hashlib
 from lunar_m3.zooniverse.feedback import process,save_csv
 pilot=tmp_path/'pilot';(pilot/'upload').mkdir(parents=True);(pilot/'research_only').mkdir()
 index=[];votes=[]
 for i in range(size):
  sid=f's_{i}';name=sid+'.png';data=b'synthetic test fixture only'
  (pilot/'upload'/name).write_bytes(data)
  index.append(dict(subject_id=sid,image=name,image_sha256=hashlib.sha256(data).hexdigest(),measurement_id=f'm{i}',apollo_parent=str(i),specimen=str(i)))
  r=row(str(i),live=False);r['subject_data']=json.dumps({'999':{'#subject_id':sid,'image':name}});votes.append(r)
 save_csv(pilot/'research_only/subject_index.csv',index,list(index[0]))
 source=tmp_path/'export.csv';save_csv(source,votes,list(votes[0]));before=source.read_bytes()
 a=tmp_path/'a';b=tmp_path/'b'
 summary=process(source,pilot,a,minimum=1)
 assert summary['all_subjects_matched']
 assert len(list((a/'test/high').glob('*.png')))==size
 assert len(list((a/'scientific/pending').glob('*.png')))==size
 assert source.read_bytes()==before==(a/'raw_classifications.csv').read_bytes()
 process(source,pilot,b,minimum=1)
 assert (a/'consensus_results.csv').read_bytes()==(b/'consensus_results.csv').read_bytes()
 with pytest.raises(FileExistsError):process(source,pilot,a)

def test_offsets_normalized_before_deduplication():
 later=row('1',created='2026-11-26T07:00:00Z')
 earlier=row('2',created='2026-11-26T08:00:00+02:00')
 out=classify_rows([later,earlier],INDEX,set())
 assert out[0]['disposition']=='duplicate_voter_subject'
 assert out[1]['disposition']=='accepted'
 assert out[1]['created_at']=='2026-11-26T06:00:00+00:00'

def test_workflow_configuration_and_naive_time_rejection():
 a=row();a.update(workflow_id='123',workflow_version='2.1')
 a['annotations']=json.dumps([{'task':'NEW','value':'Low FeO candidate'}])
 assert classify_rows([a],INDEX,set(),'123','2.1','NEW')[0]['disposition']=='accepted'
 a['created_at']='2026-11-26T07:00:00'
 assert classify_rows([a],INDEX,set(),'123','2.1','NEW')[0]['disposition']=='malformed_or_incomplete'
