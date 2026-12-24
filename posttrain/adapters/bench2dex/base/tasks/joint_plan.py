"""Task-by-task review of commanded finger axes in the 100-replay snapshot."""
import math
RULE = dict(version='rare_command_v1', reference='unweighted_median_over_valid_frames',
            tolerance_rad=0.001, max_fraction=0.01, tiny_span_deg=0.5,
            state='zero', target='masked', decode='native_median')
# Approved slot identities are task-local. Recheck them from the raw commands when fitting.
# A change in the snapshot or a slot mapping must trigger a fresh review before dispatch.
REVIEW = {
    '03':([], '酒杯平衡的手指动作均需要保留。'),
    '06':([], '双手抓取水果的各手指均有明确动作。'),
    '07':([15,44,48], '左食指、右中指 PIP 仅各一条示范明显动作，右食指 PIP 恒定。'),
    '08':([26], '左手指间张开指令恒定。'),
    '09':([10,11,12], '左手 LEAP 13、14、15 三个控制量均恒定。'),
    '12':([], '保留夹持和敲击时的所有手指动作。'),
    '21':([], '右手末节虽有观测峰值，指令在全部 50 组示范中均有变化。'),
    '22':([], '左右拇指外展有明显幅度，保留两侧外展和两侧腕轴。'),
    '24':([], '文具分类的指令变化分布于各示范。'),
    '26':([], '右小指末节观测峰值集中在起始帧，指令仍有变化。'),
    '27':([], '右手食指等末节指令在 50 组示范中均变化，保留控制。'),
    '32':([], '保留工具抓取时的所有手指指令。'),
    '34':([], '右食指 PIP 在 1.475% 帧内偏离中位数，跨度 11.89°，保留。'),
    '42':([], '全部手指都有明显动作。'),
    '43':([], '拇指存在观测极值，但整段有真实指令变化。'),
    '44':([26], '左手指间张开指令恒定。'),
    '51':([10,11,12], '左手 LEAP 13、14、15 只有数值级微动。'),
    '60':([], '左拇指末节有明确控制变化。'),
    '61':([9,38], '左拇指外展只在起始 32 帧有偏离，右侧恒定，保留两腕。'),
    '62':([10,11], '左手 LEAP 13 恒定，14 仅一条原始示范明显动作，跨度 18.74°。'),
    '64':([], '保留彩球操作涉及的全部关节。'),
    '67':([], '双手均有持续变化。'),
    '73':([25,28], '左小指 MCP 屈伸与 DIP 的偏离全部集中在起始 32 帧内。'),
    '76':([], '左拇指虽有初始动作峰值，后续控制有变化。'),
    '79':([], '保留完整 12 个手指关节，包括偶尔击键的小指。'),
    '80':([18,47], '左 f_joint3_1 恒定，右侧全程跨度仅 0.229°。'),
}

def measure(t,key,commands,hand,names):
    import numpy as np
    # One command per valid frame, before any horizon repetition, sign in native coordinates.
    axes=[]
    for idx,slot,sign in sorted(zip(hand.idx,hand.slot,hand.sign),key=lambda x:int(x[1])):
        j=int(slot)
        u=commands[:,j].astype('d')*float(sign)
        assert np.isfinite(u).all()
        value=float(np.median(u))
        delta=np.abs(u-value)
        count=int((delta>RULE['tolerance_rad']).sum())
        span=float(np.ptp(u))
        kind=('constant' if span==0 else 'tiny' if math.degrees(span)<=RULE['tiny_span_deg']
              else 'rare' if count/len(u)<=RULE['max_fraction'] else 'active')
        axes.append(dict(slot=j,native_index=int(idx),name=names[j],sign=int(sign),
                         native_value=value,span_deg=math.degrees(span),peak_delta_deg=math.degrees(float(delta.max())),
                         count=count,frames=len(u),fraction=count/len(u),kind=kind))
    fixed=[x for x in axes if x['kind']!='active']
    slots=[x['slot'] for x in fixed]
    if sorted(REVIEW[t][0])!=slots:
        raise ValueError(f'{t} changed task profile, expected {REVIEW[t][0]}, measured {slots}')
    assert not set(slots).intersection([58,59,60,61])
    mask=hand.mask.copy()
    mask[slots]=False
    assert mask[:9].all() and mask[29:38].all() and int(mask.sum())>18
    policy=dict(task=t,robot=key,rule=RULE,fixed=fixed,active_mask=mask.tolist())
    return policy,axes

def verify_policy(job,policy):
    t,=job['task_ids']
    slots=[x['slot'] for x in policy['fixed']]
    if (policy['task']!=t or policy['robot']!=job['robot'] or policy['rule']!=RULE
        or slots!=sorted(REVIEW[t][0]) or slots!=job['masked_slots']
        or len(policy['active_mask'])!=67 or any(policy['active_mask'][j] for j in slots)
        or sum(policy['active_mask'])!=job['active_dimensions']
        or not all(math.isfinite(x['native_value']) for x in policy['fixed'])):
        raise ValueError('Task joint plan mismatch for '+t)

