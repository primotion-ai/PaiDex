import re
FIELD = re.compile(r'(left\s*hand|right\s*hand)\s*:',re.I)
def parse_old(text):
    matches=list(FIELD.finditer(text or '')); fields={}
    for i,m in enumerate(matches):
        key='left_hand' if m.group(1).lower().startswith('left') else 'right_hand'
        if key in fields: raise ValueError('Duplicate hand label')
        fields[key]=text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip(' \n\r,;.')
    if set(fields)!={'left_hand','right_hand'} or not all(fields.values()): raise ValueError('Incomplete two-hand labels')
    return dict(scene='',**fields)
def format_fields(fields):
    if not fields['left_hand'].strip() or not fields['right_hand'].strip(): raise ValueError('Empty hand label')
    return f"scene: {fields['scene'].strip()}, left hand: {fields['left_hand'].strip()}, right hand: {fields['right_hand'].strip()}"
