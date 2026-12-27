"""STORYPORT. Same QUICKSTEP CUDA source and launch, with portable library selection.

Uses only the NVRTC supplied with the installed torch runtime and the system
CUDA driver. No compiler installation, model changes or other file inputs.
The parallelism is between lanes. Each lane keeps serial time order.
"""
from pathlib import Path
import sys
import ctypes as C
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import book_scan

REFERENCE=book_scan.serial
PTR=C.c_void_p
CODE=br'''
extern "C" __global__ void run(const float *a,const float *b,const float *init,
                                float *y,int n,int t,int w) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=n*w) return;
    int pos=(p/w)*t*w+p%w;
    float x=init[p];
    for (int i=0;i<t;i++,pos+=w) {
        x=__fadd_rn(__fmul_rn(a[pos],x),b[pos]);
        y[pos]=x;
    }
}
extern "C" __global__ void grad(const float *a,const float *y,const float *init,
                                const float *g,float *da,float *db,float *di,
                                int n,int t,int w) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=n*w) return;
    int pos=(p/w*t+t-1)*w+p%w;
    float x=0.0f;
    for (int i=t-1;i>=0;i--,pos-=w) {
        x=__fadd_rn(x,g[pos]);
        da[pos]=__fmul_rn(x,(i?y[pos-w]:init[p]));
        db[pos]=x;
        x=__fmul_rn(x,a[pos]);
    }
    di[p]=x;
}
'''


def call(f,*args):
    status=f(*args)
    if status:raise RuntimeError(f.__name__,status)


class Kernels:
    def __init__(self):
        assert sys.platform in ("win32","linux") and torch.cuda.device_count()==1
        torch.cuda.init()
        # Establish the active context before loading local code.
        torch.zeros(1,device="cuda")
        torch.cuda.synchronize()
        if sys.platform=="linux":
            root=Path(torch.__file__).resolve().parent
            major=int(torch.version.cuda.split(".")[0])
            assert major in (12,13)
            name=f"libnvrtc.so.{major}"
            options=[root.parent/"nvidia"/kind/"lib"/name for kind in ("cuda_nvrtc",f"cu{major}")]
            options.append(root/"lib"/name)
            lib=C.CDLL(next((str(p)for p in options if p.is_file()),name))
            driver=C.CDLL("libcuda.so.1")
        else:
            loc=Path(torch.__file__).resolve().parent/"lib"/"nvrtc64_130_0.dll"
            assert loc.is_file()
            lib=C.WinDLL(str(loc))
            driver=C.WinDLL("nvcuda.dll",winmode=0x800)
        program=PTR()
        call(lib.nvrtcCreateProgram,C.byref(program),CODE,b"lane.cu",0,None,None)
        major,minor=torch.cuda.get_device_capability()
        options=[f"--gpu-architecture=compute_{major}{minor}".encode(),"--fmad=false".encode(),
                 b"--ftz=false",b"--std=c++17"]
        args=(C.c_char_p*len(options))(*options)
        try:
            call(lib.nvrtcCompileProgram,program,len(options),args)
            n=C.c_size_t()
            call(lib.nvrtcGetPTXSize,program,C.byref(n))
            image=C.create_string_buffer(n.value)
            call(lib.nvrtcGetPTX,program,image)
        finally:
            call(lib.nvrtcDestroyProgram,C.byref(program))
        context=PTR()
        call(driver.cuCtxGetCurrent,C.byref(context))
        assert context.value
        self.mod=PTR()
        self.driver=driver
        call(driver.cuModuleLoadData,C.byref(self.mod),image)
        for name in ("run","grad"):
            k=PTR()
            call(driver.cuModuleGetFunction,C.byref(k),self.mod,name.encode())
            setattr(self,name,k)

    def launch(self,k,*arrays):
        n,t,w=arrays[0].shape
        assert 0<n*t*w<2**31
        assert all(a.is_contiguous() and a.dtype==torch.float32 and a.device==arrays[0].device
                   for a in arrays)
        vals=[PTR(a.data_ptr()) for a in arrays]+[C.c_int(s)for s in (n,t,w)]
        params=(PTR*len(vals))(*(C.addressof(v)for v in vals))
        stream=PTR(torch.cuda.current_stream().cuda_stream)
        call(self.driver.cuLaunchKernel,k,(n*w+127)//128,1,1,128,1,1,0,stream,params,None)


class Serial(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,b,v):
        y=torch.empty_like(a)
        kernels.launch(kernels.run,a,b,v,y)
        ctx.save_for_backward(a,y,v)
        return y

    @staticmethod
    def backward(ctx,dy):
        a,y,v=ctx.saved_tensors
        da,db,dv=torch.empty_like(a),torch.empty_like(y),torch.empty_like(v)
        assert dy.shape==y.shape
        kernels.launch(kernels.grad,a,y,v,dy.contiguous(),da,db,dv)
        return da,db,dv


def integrated(a,b,start):
    if (not a.is_cuda or a.dtype!=torch.float32 or b.dtype!=a.dtype or start.dtype!=a.dtype
        or a.ndim!=3 or b.shape!=a.shape or start.shape!=a.shape[::2] or a.size(1)<=1):
        return REFERENCE(a,b,start)
    return Serial.apply(a.contiguous(),b.contiguous(),start.contiguous())


kernels=None


def enable(mode=True):
    global kernels
    if mode and kernels is None:kernels=Kernels()
    book_scan.serial=integrated if mode else REFERENCE


def check():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.manual_seed(64903)
    torch.use_deterministic_algorithms(True)
    enable()
    tests=0
    for n,t,w in ((12,256,1),(12,256,128),(5,193,768),(3,257,6144),(1,19,17)):
        a=torch.rand(n,t,w,device="cuda")
        b=torch.randn(n,t,w,device="cuda")
        v=torch.randn(n,w,device="cuda")
        a[:,::19]=0.
        a[:,3::5]=1.
        g=torch.randn(n,t,w,device="cuda")
        args=[a.requires_grad_(),b.requires_grad_(),v.requires_grad_()]
        y=REFERENCE(*args)
        z=integrated(*args)
        assert torch.equal(y,z)
        left=torch.autograd.grad(y,args,g)
        right=torch.autograd.grad(z,args,g)
        assert all(torch.equal(u,r)for u,r in zip(left,right))
        tests+=1
    enable(False)
    print("QUICKSTEP",tests,"shapes with outputs and all three derivatives equal")


if __name__=="__main__":check()
