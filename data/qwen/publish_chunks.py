import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3

def schema(db):
    db.executescript("""
    create table if not exists tasks(id integer primary key, path text not null unique, task text not null);
    create table if not exists segments(
        task_id integer not null, start_us integer not null, end_us integer not null,
        scene text not null, left_hand text not null, right_hand text not null,
        primary key(task_id,start_us)) without rowid;
    """)

def load(path):
    return json.loads(path.read_text())

def has_generation_loop(text):
    words = re.findall(r"\w+", text.casefold())
    if len(words) < 8 or max(Counter(words).values()) < 4:
        return False
    # Match consecutive copies within a field. Short, normal repetitions and
    # identical descriptions in separate time segments do not qualify.
    for width in range(1, min(32, len(words) // 4) + 1):
        required = max(3 * width, 12 - width) if width > 1 else 7
        matches = 0
        for i in range(width, len(words)):
            if words[i] == words[i - width]:
                matches += 1
                if matches >= required:
                    return True
            else:
                matches = 0
    return False

def clean_timeline(segments):
    boundaries = []
    for i, (first, last, *fields) in enumerate(segments):
        if first < last and not any(has_generation_loop(field) for field in fields):
            boundaries.extend(((first, i, True), (last, i, False)))
    active = set()
    previous = None
    timeline = []
    for time, i, opening in sorted(boundaries):
        if previous is not None and previous < time and len(active) == 1:
            owner, = active
            timeline.append((previous, time, *segments[owner][2:]))
        if opening:
            active.add(i)
        else:
            active.remove(i)
        previous = time
    return timeline

def chunk_coverage(timeline, chunks):
    starts = [s[0] for s in timeline]
    covered = 0
    kept = set()
    for start, last in chunks:
        end = last + 1
        i = bisect_right(starts, start) - 1
        if i < 0 or timeline[i][1] <= start:
            continue
        begin = i
        cursor = timeline[i][1]
        while cursor < end and i + 1 < len(timeline) and timeline[i + 1][0] == cursor:
            i += 1
            cursor = timeline[i][1]
        if cursor >= end:
            covered += 1
            kept.update(range(begin, i + 1))
    return covered, kept

def collect(row, *, allow_partial=False, drop_noisy=False):
    output=Path(row['output'])
    selection=output/'training_selection.json'
    metrics=load(selection) if selection.exists() else {}
    annotation=output/'annotation.json'
    overview = output/'overview_context.json'
    if annotation.is_file():
        task = load(annotation)['description'].strip()
    elif allow_partial and overview.is_file():
        task = load(overview)['overview_description'].strip()
    else:
        return None,[],0,metrics
    if not task or (drop_noisy and has_generation_loop(task)):
        return None,[],0,metrics
    timeline=[]
    for path in sorted((output/'windows').glob('w*.json')):
        w=load(path)
        first,last=round(w['start_time']*1e6),round(w['end_time']*1e6)
        cursor=first
        window=[]
        for event in w['final']['subtasks']:
            start,end=round(event['start_time']*1e6),round(event['end_time']*1e6)
            fields=tuple(event[key].strip() for key in ('scene','left_hand','right_hand'))
            if drop_noisy:
                if first <= start < end <= last and all(fields):
                    timeline.append((start,end,*fields))
                continue
            # Older direct annotations can include a redundant [t,t) at a seam.
            if start == end == cursor:
                continue
            if start!=cursor or not start<end<=last or not all(fields):
                break
            window.append((start,end,*fields))
            cursor=end
        else:
            if cursor==last:
                timeline.extend(window)
    if drop_noisy:
        timeline = clean_timeline(timeline)
    covered, kept = chunk_coverage(timeline, row['training_chunks_us'])
    if drop_noisy:
        return task,timeline,covered,metrics
    return task,[timeline[i] for i in sorted(kept)],covered,metrics

def insert(db,key,task,segments):
    pid=db.execute('insert into tasks(path,task) values (?,?)',(key,task)).lastrowid
    db.executemany('insert into segments values (?,?,?,?,?,?)',((pid,*segment) for segment in segments))

def build(jobs,destination):
    temporary=destination.with_suffix('.tmp')
    if destination.exists() or temporary.exists():
        raise FileExistsError(destination)
    db=sqlite3.connect(temporary)
    schema(db)
    totals=Counter()
    unresolved=[]
    for job in sorted(jobs.glob('rank_*.jsonl')):
        for line in job.read_text().splitlines():
            row=json.loads(line)
            task,segments,covered,metrics=collect(row)
            if segments:
                insert(db,row['source_package'],task,segments)
            totals.update({k:v for k,v in metrics.items() if k in (
                'local_requests_total','local_requests_selected','local_images_total','local_images_selected','overview_images')})
            count=len(row['training_chunks_us'])
            totals.update(videos=1,videos_with_labels=bool(segments),segments=len(segments),chunks=count,covered=covered)
            if covered<count:
                unresolved.append(dict(package=row['source_package'],chunks=count,covered=covered,output=row['output']))
    db.commit()
    assert db.execute('pragma quick_check').fetchone()==('ok',)
    db.close()
    if not totals['covered']:
        raise RuntimeError('No structurally valid chunk labels')
    temporary.replace(destination)
    totals['sqlite_bytes']=destination.stat().st_size
    destination.with_suffix('.json').write_text(json.dumps(dict(totals=totals,unresolved=unresolved),indent=2)+'\n')
    print(json.dumps(totals),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('jobs',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    build(args.jobs,args.destination)
