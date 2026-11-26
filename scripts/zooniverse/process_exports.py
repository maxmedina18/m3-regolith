"""Process private manual exports; no API, upload or chemical calibration."""
import argparse,json
from pathlib import Path
from lunar_m3.zooniverse.feedback import process
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--classifications',type=Path,required=True)
p.add_argument('--pilot',type=Path,default=Path('results/zooniverse/2026-11-26_relab_pilot_v2'))
p.add_argument('--output',type=Path,required=True)
p.add_argument('--minimum-votes',type=int,default=3)
p.add_argument('--agreement',type=float,default=.67)
p.add_argument('--demo-subject-id',action='append',default=None)
p.add_argument('--workflow-id',default='33410')
p.add_argument('--workflow-version',default='12.15')
p.add_argument('--task-id',default='T0')
p.add_argument('--no-demo-exclusions',action='store_true')
if __name__=='__main__':
 a=p.parse_args();print(json.dumps(process(a.classifications,a.pilot,a.output,a.minimum_votes,a.agreement,([] if a.no_demo_exclusions else a.demo_subject_id if a.demo_subject_id is not None else ['127431128']),a.workflow_id,a.workflow_version,a.task_id),indent=2))
