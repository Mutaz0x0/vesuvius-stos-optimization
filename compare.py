from pathlib import Path
import os,sys,types,hashlib,time,inspect,tracemalloc
os.chdir(Path(__file__).resolve().parent)

os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1'
import torch,numpy as np
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
print(torch.__version__,np.__version__,flush=True)
def sha(b):return hashlib.sha256(b).hexdigest()
assert sha(Path('teacher.pt').read_bytes())=='6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba'
# Only read_regions is used for an already-open array.
def unused(*a,**kw): raise RuntimeError('unexpected open')
vc=types.ModuleType('vc_reader.reader')
vc.load_basic_auth=vc.open_node=unused
sys.modules['vc_reader.reader']=vc
from vesuvius.ink_detection.stos import infer,fast as patched
class Volume:
    def __init__(self):
        self.raw=np.empty((128,256,256),dtype='u1')
        for y in range(2):
            for x in range(2):
                p=Path(f'ct144_{59+y}_{59+x}')
                self.raw[:,128*y:128*(y+1),128*x:128*(x+1)]=np.fromfile(p,'u1').reshape((128,)*3)
        self.shape,self.dtype=self.raw.shape,self.raw.dtype
    def read_regions(self,regions,out):
        for (start,size),dst in zip(regions,out,strict=True):
            dst[:]=self.raw[tuple(slice(s,s+n) for s,n in zip(start,size))]
v=Volume()
print('CT',sha(v.raw),v.raw.shape,v.raw.mean(),flush=True)
model,_=infer.load_checkpoint(Path('teacher.pt'))
model.eval()
print('model',model.config.view_side,model.config.field_stride,flush=True)
cases=[(0,0,0,125,125,125),(0,128,128,125,253,253),(0,0,0,125,245,245)]
def predict(mod,box,stride=1):
    return mod.infer_bbox(model,v,box,batch_size=1,step=64,device=torch.device('cpu'),use_autocast=False,output_stride=stride)
def finish(mod):
    source=inspect.getsource(mod.infer_bbox)
    tail=source[source.index('    # The accumulators' if mod is patched else '    prob_DHW = np.zeros'):]
    ns={'np':np}
    exec('def run(total_DHW,weight_DHW):\n    shape_3=total_DHW.shape\n'+tail,ns)
    return ns['run']
def capture(frame,event,arg):
    if event=='return' and frame.f_code is infer.infer_bbox.__code__:
        global inputs
        inputs=frame.f_locals['total_DHW'],frame.f_locals['weight_DHW']
def quant(mod):
    src=inspect.getsource(mod.main)
    lines=[s.strip() for s in src.splitlines() if s.strip().startswith(('out_u8_DHW =','np.clip(prob_DHW','np.rint(prob_DHW','np.multiply(prob_DHW'))]
    ns={'np':np}
    exec('def f(prob_DHW):\n    '+'\n    '.join(lines)+'\n    return out_u8_DHW',ns)
    return ns['f']
if len(sys.argv)>1:
    import ctypes as c
    class Counters(c.Structure):
        _fields_=[('cb',c.c_uint32),('faults',c.c_uint32),('peak',c.c_size_t),('current',c.c_size_t),('other',c.c_size_t*6)]
    mod={'base':infer,'fast':patched}[sys.argv[1]]
    t=time.perf_counter()
    result=predict(mod,cases[-1])
    dt=time.perf_counter()-t
    counts=Counters()
    assert c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1),c.byref(counts),c.sizeof(counts))
    print('Windows peak working set MiB',counts.peak/2**20, 'seconds', dt, 'variant',sys.argv[1],sha(result))
    sys.exit()
for i,box in enumerate(cases):
    sys.setprofile(capture)
    ref=predict(infer,box)
    sys.setprofile(None)
    new=predict(patched,box)
    assert np.isfinite(ref).all() and np.ptp(ref)>0 and ref.tobytes()==new.tobytes()
    assert np.array_equal(quant(infer)(ref.copy()),quant(patched)(new.copy()))
    print('PASS',box,sha(ref),ref.min(),ref.max(),np.count_nonzero(ref),flush=True)
    for mod in (infer,patched):
        fn=finish(mod)
        runs=[]
        for rep in range(5):
            a,b=inputs[0].copy(),inputs[1]
            tracemalloc.start()
            start=time.perf_counter()
            res=fn(a,b)
            elapsed=time.perf_counter()-start
            peak=tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            assert res.tobytes()==ref.tobytes()
            runs.append((peak/2**20,elapsed*1000))
        print(mod.__name__, 'median MiB and ms', np.median(runs,axis=0),flush=True)
    del inputs
