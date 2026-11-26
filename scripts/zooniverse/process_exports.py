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
p.add_argument('--demo-subject-id',action='append',default=['127431128'])
if __name__=='__main__':
 a=p.parse_args();print(json.dumps(process(a.classifications,a.pilot,a.output,a.minimum_votes,a.agreement,a.demo_subject_id),indent=2))
