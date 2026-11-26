"""Private, deterministic processing of manual Zooniverse exports."""
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

LABELS = {'High FeO candidate': 'high', 'Intermediate FeO candidate': 'intermediate',
          'Low FeO candidate': 'low', 'Unable to determine': 'uncertain',
          'Poor-quality spectrum': 'poor_quality'}


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_csv(path, rows, fields):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def consensus(votes, minimum, fraction):
    counts = Counter(votes)
    if not counts:
        return 'pending', 0., 'no_votes'
    ranked = counts.most_common()
    agreement = ranked[0][1] / len(votes)
    if len(votes) < minimum:
        return 'pending', agreement, 'insufficient_votes'
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return 'pending', agreement, 'tie'
    if agreement < fraction:
        return 'pending', agreement, 'insufficient_agreement'
    return ranked[0][0], agreement, 'provisional_consensus'


def classify_rows(rows, index, demo_ids, workflow_id='33410', workflow_version='12.15', task_id='T0'):
    """Keep every input row with an explicit processing disposition."""
    output = []
    signatures = defaultdict(set)
    for row in rows:
        signatures[row.get('classification_id', '')].add(json.dumps(row, sort_keys=True))
    seen_ids = set()
    for number, row in enumerate(rows, 1):
        rec = dict(source_row=number, classification_id=row.get('classification_id', ''),
                   zooniverse_subject_id='', subject_id='', stream='excluded', category='',
                   metadata_match=False, disposition='', created_at=row.get('created_at', ''), voter_key='')
        output.append(rec)
        try:
            if row['workflow_id'] != str(workflow_id) or row['workflow_version'] != str(workflow_version):
                rec['disposition'] = 'other_workflow_or_version'; continue
            meta = json.loads(row['metadata']); annotations = json.loads(row['annotations'])
            subjects = json.loads(row['subject_data'])
            if not isinstance(meta, dict) or not isinstance(annotations, list) or not isinstance(subjects, dict):
                raise ValueError('JSON structure')
            if len(subjects) != 1:
                raise ValueError('Expected one subject')
            zid, subject = next(iter(subjects.items()))
            if str(row['subject_ids']) != zid:
                raise ValueError('Subject IDs disagree')
            rec['zooniverse_subject_id'] = zid
            if zid in demo_ids:
                rec['stream'] = 'demonstration'; rec['disposition'] = 'demonstration_subject'; continue
            sid = subject.get('#subject_id', subject.get('subject_id', ''))
            rec['subject_id'] = sid
            if sid not in index:
                rec['disposition'] = 'unmatched_subject'; continue
            if subject.get('image') != index[sid]['image']:
                raise ValueError('Image and internal subject identity disagree')
            rec['metadata_match'] = True
            rec['stream'] = 'test' if meta.get('live_project') is False else 'scientific' if meta.get('live_project') is True else 'unresolved'
            if rec['stream'] == 'unresolved':
                rec['disposition'] = 'unknown_live_status'; continue
            if row.get('gold_standard','').lower() in ('true','1') or row.get('expert','').lower() in ('true','1'):
                rec['stream'] = 'test'
            answers = [a['value'] for a in annotations if a.get('task') == task_id]
            if len(answers) != 1 or answers[0] not in LABELS:
                raise ValueError('Missing, duplicate or unsupported T0 answer')
            rec['category'] = LABELS[answers[0]]
            if not meta.get('finished_at'):
                raise ValueError('Incomplete classification')
            stamp = datetime.fromisoformat(rec['created_at'].replace(' UTC', '+00:00').replace('Z', '+00:00'))
            if stamp.tzinfo is None:
                raise ValueError('Timestamp timezone required')
            rec['created_at'] = stamp.astimezone(timezone.utc).isoformat()
            cid = rec['classification_id']
            if not cid or len(signatures[cid]) != 1:
                rec['disposition'] = 'missing_or_conflicting_classification_id'; continue
            if cid in seen_ids:
                rec['disposition'] = 'duplicate_classification_id'; continue
            seen_ids.add(cid)
            if not row.get('user_id'):
                rec['disposition'] = 'anonymous_identity_unresolved'; continue
            rec['voter_key'] = hashlib.sha256(row['user_id'].encode()).hexdigest()
            rec['disposition'] = 'candidate'
        except (ValueError, KeyError, TypeError, AttributeError):
            rec['disposition'] = 'malformed_or_incomplete'
    seen_votes = set()
    for rec in sorted(output, key=lambda r: (r['created_at'], r['classification_id'], r['source_row'])):
        if rec['disposition'] != 'candidate':
            continue
        key = (rec['stream'], rec['subject_id'], rec['voter_key'])
        rec['disposition'] = 'duplicate_voter_subject' if key in seen_votes else 'accepted'
        seen_votes.add(key)
    return output


def process(export, pilot, output, minimum=3, fraction=.67, demo_ids=('127431128',), workflow_id='33410', workflow_version='12.15', task_id='T0'):
    if minimum < 1 or not .5 < fraction <= 1:
        raise ValueError('Minimum votes >=1 and agreement in (0.5, 1] required')
    export, pilot, output = map(Path, (export, pilot, output))
    if output.exists():
        raise FileExistsError('Preserve prior processing runs; choose an unused output directory')
    index_rows = read_csv(pilot/'research_only/subject_index.csv')
    index = {r['subject_id']: r for r in index_rows}
    if len(index) != len(index_rows) or not index:
        raise ValueError('Expected nonempty unique subject records')
    for sid, row in index.items():
        if row['image'] != sid+'.png':
            raise ValueError('Unsafe image name')
        if hashlib.sha256((pilot/'upload'/row['image']).read_bytes()).hexdigest() != row['image_sha256']:
            raise ValueError('Original image hash mismatch')
    records = classify_rows(read_csv(export), index, set(demo_ids), workflow_id, workflow_version, task_id)
    output.mkdir(parents=True)
    shutil.copyfile(export, output/'raw_classifications.csv')
    save_csv(output/'individual_classifications.csv', records, list(records[0]) if records else
             ['source_row','classification_id','subject_id','stream','category','disposition'])
    grouped = defaultdict(list)
    subject_links = defaultdict(set)
    for rec in records:
        if rec["disposition"] == "accepted":
            grouped[(rec["stream"], rec["subject_id"])].append(rec["category"])
        if rec["metadata_match"]:
            subject_links[rec["subject_id"]].add(rec["zooniverse_subject_id"])
    results = []
    for stream in ('scientific', 'test'):
        for bucket in (*LABELS.values(), 'pending'):
            (output/stream/bucket).mkdir(parents=True)
        for sid, row in index.items():
            votes = grouped[(stream, sid)]
            category, agreement, reason = consensus(votes, minimum, fraction)
            results.append(dict(stream=stream, subject_id=sid, measurement_id=row['measurement_id'],
                apollo_parent=row['apollo_parent'], vote_count=len(votes), category=category,
                agreement=agreement, status=reason, counts_json=json.dumps(dict(Counter(votes)),sort_keys=True)))
            shutil.copyfile(pilot/'upload'/row['image'], output/stream/category/row['image'])
    save_csv(output/'consensus_results.csv', results, list(results[0]))
    pending = [r for r in results if r['category']=='pending']
    save_csv(output/'unresolved_subjects.csv', pending, list(results[0]))
    matched = {r['subject_id'] for r in records if r['metadata_match']}
    links = [{'subject_id':sid,'measurement_id':r['measurement_id'],'apollo_parent':r['apollo_parent'],
              'specimen':r['specimen'],'image_sha256':r['image_sha256'],
              'export_subject_ids':';'.join(sorted(subject_links[sid])),
              'matched_in_export':sid in matched} for sid,r in index.items()]
    save_csv(output/'subject_join_audit.csv', links, list(links[0]))
    summary = dict(raw_rows=len(records), workflow_id=str(workflow_id),workflow_version=str(workflow_version),task=task_id,
        dispositions=dict(Counter(r['disposition'] for r in records)),streams=dict(Counter(r['stream'] for r in records)),
        matched_pilot_subjects=len(matched),expected_pilot_subjects=len(index),all_subjects_matched=len(matched)==len(index),all_ten_matched=len(index)==10 and len(matched)==10,
        minimum_votes=minimum,agreement_threshold=fraction,demonstration_subject_ids=list(demo_ids),
        export_sha256=hashlib.sha256(export.read_bytes()).hexdigest(),
        subject_index_sha256=hashlib.sha256((pilot/'research_only/subject_index.csv').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policy='Earliest complete classification per registered voter/subject/stream; exact IDs deduplicated; conflicting IDs quarantined; anonymous votes unresolved.',
        limitations='Consensus is descriptive agreement, not FeO truth. No concentration thresholds or Lucey changes. Non-live and expert/gold records are test-only; unflagged researcher activity cannot be identified from this export alone.')
    (output/'classification_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary
