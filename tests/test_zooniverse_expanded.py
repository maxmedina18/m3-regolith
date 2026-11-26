import hashlib
import io
import pytest
from lunar_m3.zooniverse.expanded import retrieve


def test_verified_cache_and_corruption_detection(tmp_path,monkeypatch):
 payload=b'actual fixture bytes';calls=[]
 def fetch(*args,**kwargs):calls.append(args);return io.BytesIO(payload)
 monkeypatch.setattr('urllib.request.urlopen',fetch)
 p=tmp_path/'source.tab';blob=hashlib.sha1(b'blob '+str(len(payload)).encode()+b'\0'+payload).hexdigest()
 first=retrieve('https://example.invalid/source',p,blob)
 assert retrieve('https://example.invalid/source',p,blob)==first
 assert len(calls)==1
 p.write_bytes(b'changed')
 with pytest.raises(ValueError):retrieve('https://example.invalid/source',p,blob)


def test_retries_and_bad_checksum_never_published(tmp_path,monkeypatch):
 calls=[]
 def fail(*args,**kwargs):calls.append(1);raise OSError('test failure')
 monkeypatch.setattr('urllib.request.urlopen',fail)
 monkeypatch.setattr('time.sleep',lambda _:None)
 with pytest.raises(RuntimeError):retrieve('https://example.invalid',tmp_path/'a',retries=2)
 assert len(calls)==2 and not (tmp_path/'a').exists()
 monkeypatch.setattr('urllib.request.urlopen',lambda *a,**k:io.BytesIO(b'wrong'))
 with pytest.raises(RuntimeError):retrieve('https://example.invalid',tmp_path/'a',blob='wronghash',retries=1)
 assert not (tmp_path/'a').exists()


def test_screened_parent_selection_no_arbitrary_ten_cap():
 from lunar_m3.zooniverse.relab_batch import select_parents
 rows=[dict(measurement_id=str(i),apollo_parent=str(i),incidence_deg='30',emission_deg='0',phase_deg='30') for i in range(12)]
 inventory={r['measurement_id']:{**r,'material_type':'Unconsolidated Mixture'} for r in rows}
 assert len(select_parents(rows,inventory,[],12))==12
