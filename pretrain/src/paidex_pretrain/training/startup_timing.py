"""Separate initialization/IO from kernel warmup and first-update latency."""
import os,time,json
from pathlib import Path
class StartupTiming:
    def __init__(self):
        self.started=float(os.environ.get('PAIDEX_START_TIME_UNIX',time.time()));self.last=self.started;self.events=[]
    def mark(self,event):
        now=time.time();self.events.append({'event':event,'seconds_since_launch':now-self.started,'seconds_since_previous':now-self.last});self.last=now
        p=Path(os.environ.get('PAIDEX_METRICS_DIR','/tmp'))/f'startup-rank-{os.environ.get("RANK","0")}.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(self.events,indent=2));print(json.dumps({'startup_timing':self.events[-1]}),flush=True)
