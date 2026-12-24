# Zero-based Wuji finger slots. Duplicate sources are cloned, never tied.
def slots(h,b,action):
 f=[4,8,12] if b or action else [12,8,4]
 if h=='wuji':return list(range(20))
 if h in ('leap','allegro'):
  return [i+j for i in f for j in ([0,1,2,3] if h=='leap' and not action else [1,0,2,3])]+[0,1,2,3]
 if h=='inspire':return [1,0,4,8,12,16] if action else [1,0,2,3,4,6,8,10,12,14,16,18]
 if h=='linkerhand_l20':
  return ([0,1,0,2] if action else [0,1,0,2,3])+[i+j for i in (4,8,12,16) for j in ([1,0,2] if action else [1,0,2,3])]
 if h=='sharpa_wave':return [0,1,2,1,3]+list(range(4,16))+[16,16,17,18,19]
 if h=='xhand':return [1,0,2,5,4,6,8,10,12,14,16,18]
 raise KeyError(h)
def state_order(h,b):
 a=slots(h,b,True);s=slots(h,b,False)
 if h not in ('leap','allegro'):return list(range(len(s)))
 return [a.index(i) for i in s]
def indices(h,action):
 return [29*b+i for b in (0,1) for i in [*range(9),*[9+j for j in slots(h,b,action)]]]
