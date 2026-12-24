"""Process a source package with its own integrity manifest."""
import argparse,os,hashlib,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--numeric-only',action='store_true')
    a=p.parse_args()
    root=a.destination.resolve()
    root.mkdir(parents=True,exist_ok=True)
    os.environ['EGOSCALE_RUN']=str(root)
    from extract_worker import process_package,sha
    s=a.source.resolve()
    m=sha(s/'source_manifest.json')
    job=dict(key=m,manifest_sha256=m,info_sha256=sha(s/'meta/info.json'),scope='new',source=str(s))
    print(json.dumps(process_package(s,root,job,numeric_only=a.numeric_only),default=str))

if __name__=='__main__':main()
