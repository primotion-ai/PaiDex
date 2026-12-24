"""Conservative format inventory; never mutates training data."""
import re,unicodedata,json
SIDE=re.compile(r'\b(left|right)\s+hands?\s*:',re.I)
NA=re.compile(r'^(?:(?:the\s+)?(?:left|right)\s+hands?\s*(?::|is|are)?\s*)?(?:n\s*/?\s*a|not applicable|none|null)\s*[.!]?$',re.I)
def parse(value):
 def out(fmt,status,left=None,right=None,notes=None):return dict(format=fmt,status=status,left=left,right=right,notes=notes or [])
 if value is None:return out('null','empty')
 if not isinstance(value,str):return out('non_string_'+type(value).__name__,'review')
 s=unicodedata.normalize('NFKC',value).strip()
 if not s:return out('blank','empty')
 # Typographic hints are preserved for review, not silently fixed.
 if re.search(r'\b(?:left|right)\s+(?:and|had|hnad)\s*:',s,re.I):return out('hand_label_typo','review',notes=['possible hand label typo'])
 if s.startswith(('{','[')):
  try:json.loads(s);return out('serialized_json','review')
  except ValueError:pass
 def finish(fmt,l,r):
  if l is None or r is None:return out(fmt,'single_side',l,r)
  if not l.strip() or not r.strip():return out(fmt,'empty_side',l,r)
  if NA.fullmatch(l.strip()) or NA.fullmatch(r.strip()):return out(fmt,'explicit_na',l,r)
  return out(fmt,'both_described',l,r)
 if '+' in s:
  parts=s.split('+')
  if len(parts)!=2:return out('multiple_plus','review')
  # Bare positional parts retain order, without inferring physical handedness.
  labels=[]
  for part in parts:
   m=re.match(r'\s*(?:the\s+)?(left|right)\s+hands?\b',part,re.I);labels.append(m.group(1).lower() if m else None)
  if labels==['right','left']:return finish('plus_explicit_reverse',parts[1],parts[0])
  if labels[0] and labels[0]==labels[1]:return out('plus_duplicate_side_label','review')
  if labels[0]=='right' or labels[1]=='left':return out('plus_side_order_conflict','review')
  return finish('plus_explicit' if labels==['left','right'] else 'plus_positional',*parts)
 matches=list(SIDE.finditer(s))
 if matches:
  if len(matches)>2 or len({m.group(1).lower() for m in matches})!=len(matches):return out('repeated_side_headers','review')
  pieces={m.group(1).lower():s[m.end():matches[i+1].start() if i+1<len(matches) else len(s)].strip() for i,m in enumerate(matches)}
  if len(matches)==1:
   other='right' if 'left'in pieces else 'left'
   if re.search(r'\b'+other+r'\s+hands?\b',s,re.I):return out('mixed_header_prose','review')
   if re.search(r'\bboth\s+hands?\b',s,re.I):return out('mixed_both_single','review')
  return finish('headers_'+('_'.join(m.group(1).lower() for m in matches)),pieces.get('left'),pieces.get('right'))
 if re.search(r'\bboth\s+hands?\b',s,re.I):return out('both_hands_joint','both_described',s,s)
 # Free prose: recognize only leading hand subjects, not object references.
 m=re.match(r'(?:the\s+)?(left|right)\s+hands?\b',s,re.I)
 if m:
  side=m.group(1).lower();other='right' if side=='left' else 'left'
  split=re.search(r'[.;]\s*(?:the\s+)?'+other+r'\s+hands?\b',s,re.I)
  if split:
   p={side:s[:split.start()],other:s[split.end()-len(other+' hand'):]} # content bounds fixed below
   start=re.search(r'\b'+other+r'\s+hands?\b',s[split.start():],re.I).start()+split.start();p[other]=s[start:]
   return finish('prose_two_sides',p['left'],p['right'])
  return out('single_subject_prose','review',notes=['hand mentions do not establish missing field'])
 if NA.fullmatch(s):return out('whole_na','review')
 return out('unstructured_description','review')
