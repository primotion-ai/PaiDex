"""Bound conditioned text without cutting visual or chat-template tokens."""
VISUAL_TOKENS = ('<|vision_start|>', '<|image_pad|>', '<|vision_end|>')

def visual_token_ids(processor):
    return {processor.tokenizer.convert_tokens_to_ids(t) for t in VISUAL_TOKENS}

def render_with_text_budget(processor, sample, limit):
    from .collate import messages
    if type(limit) is not int or limit<=0:raise ValueError('max_text_tokens must be positive')
    options={'enable_thinking':False} if 'enable_thinking' in str(processor.chat_template) else {}
    retained=sample.get('_keep_subtask',True) and bool(sample.get('subtask'))
    visual=visual_token_ids(processor)
    def render(s):
        text=processor.apply_chat_template(messages(s,answer=retained,without_subtask=not retained),tokenize=False,add_generation_prompt=False,**options)
        if retained:
            text+=processor.apply_chat_template([messages(s,condition=True)[-1]],tokenize=False,add_generation_prompt=False,**options)
        return text
    def fits(text):
        return sum(i not in visual for i in processor.tokenizer(text,add_special_tokens=False)['input_ids'])<=limit
    original=render(sample)
    if fits(original):return original
    s=dict(sample)
    if retained:s['subtask']=''
    # Preserve the task first; only shorten it if it alone exceeds the budget.
    field='subtask' if retained and fits(render(s)) else 'instruction'
    source=sample.get(field,'')
    if field=='instruction':s['instruction']=''
    if not fits(render(s)):raise ValueError('Text budget is smaller than fixed prompt/template')
    low,high=0,len(source)
    while low<high:
        mid=(low+high+1)//2;s[field]=source[:mid]
        if fits(render(s)):low=mid
        else:high=mid-1
    s[field]=source[:low];result=render(s)
    if not fits(result):raise AssertionError('Text truncation exceeded budget')
    return result
