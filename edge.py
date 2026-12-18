from pathlib import Path
import numpy as np
import os
os.chdir(Path(__file__).resolve().parent)
def finalizer(name):
    s=Path('vesuvius/ink_detection/stos/'+name+'.py').read_text()
    a=s.index('    prob_DHW = np.zeros' if name=='infer' else '    # The accumulators')
    b=s.index('\n\n',a)
    ns={'np':np}
    exec('def f(total_DHW,weight_DHW):\n    shape_3=total_DHW.shape\n'+s[a:b],ns)
    return ns['f']
old,new=map(finalizer,['infer','fast'])
r=np.random.default_rng(987)
for n in (31,1048575,1048576,1048577,2097163):
    for coverage in (0,.05,.5,1):
        a=r.standard_normal((1,1,n),dtype=np.float32)*40
        w=r.random(a.shape,dtype=np.float32)
        w[w>coverage]=0
        ref=old(a,w)
        out=new(a,w)
        assert out.tobytes()==ref.tobytes(),(n,coverage)
        assert np.all(out[w==0]==0)
print('PASS: 20 boundary and coverage cases')
