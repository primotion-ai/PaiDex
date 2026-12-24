import re,unicodedata
from old_subtask_parser import parse as base,NA
VERSION='old-format-v2'
def parse(raw):
 if not isinstance(raw,str):return base(raw)
 s=unicodedata.normalize('NFKC',raw).strip();notes=[]
 # Correct only explicit header spelling, never arbitrary content.
 replacements=[(r'\b(left|right)\s+(?:hnad|had|and)\s*:',r'\1 hand:'),(r'\beft\s+hand\s*:',r'left hand:'),(r'\b(left|right)\s+hands?\s*;',r'\1 hand:')]
 for pattern,repl in replacements:
  t=re.sub(pattern,repl,s,flags=re.I)
  if t!=s:notes.append('normalized_explicit_header_typo');s=t
 # Collapse adjacent redundant labels, but leave contradictory labels for review.
 s=re.sub(r'\b(left|right)\s+hand\s*:\s*\1\s+hand\s*:',r'\1 hand:',s,flags=re.I)
 # A plus embedded within an object (black+red) is not a hand separator.
 if '+' in s and not re.search(r'\s\+\s',s) and re.search(r'left\s+hand\s*:',s,re.I) and re.search(r'right\s+hand\s*:',s,re.I):s=s.replace('+',' / ');notes.append('embedded_plus_not_separator')
 # Missing colons after sentence-boundary hand subjects are syntactic variants.
 s=re.sub(r'(^|[.\n;])\s*((?:the\s+)?(?:left|right)\s+hands?)\s+(?!:)',lambda m:m.group(1)+m.group(2)+': ',s,flags=re.I)
 p=base(s);p['notes']+=notes
 if notes:p['format']='normalized_'+p['format']
 # Explicit statements of both hands in narrative establish coverage, not field order.
 if p['status']=='review' and p['format'].endswith('unstructured_description'):
  if re.search(r'\bleft\s+hand\b',s,re.I) and re.search(r'\b(?:right\s+hand|with the right|with their right)\b',s,re.I):
   p.update(format='narrative_both_hands',status='both_described',left=None,right=None)
  elif re.search(r'\bone\s+hand\b',s,re.I) and re.search(r'\b(?:the\s+)?other\s+hand\b',s,re.I):p.update(format='narrative_one_other_hand',status='both_described',left=None,right=None)
 # Remaining repeated/contradictory labels stay unresolved, not missing-hand.
 return p

def flags(raw,p):
 phone=bool(re.search(r'\b(?:smartphone|cellphone|phone|cell\s+phone|mobile\s+phone)\b|手机',raw or '',re.I)) if isinstance(raw,str) else False
 na=p['status']=='explicit_na' or any(NA.fullmatch(v.strip()) for v in [p.get('left'),p.get('right')] if isinstance(v,str))
 return dict(empty=p['status']=='empty',missing_hand=p['status'] in ('single_side','empty_side'),na=bool(na),phone=phone)
