"""PyTorch-owned CUDA tensors. Parallelise cells, keep temporal arithmetic serial.

Windows development option for hosts without the optional Triton package.
The only compiled source is the constant below. Use CUDA float32 storage
and round the product before the addition in each direction. There is
no action, training target, duration estimate or input parsing here.
"""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import os
import torch

KERNEL=r"""
extern "C" __global__ void advance(const float *a, const float *b, const float *x,
                                    float *y, int n, int t, int d) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n*d) return;
    const int start=(i/d)*t*d+i%d;
    float h=x[i];
    for (int j=0;j<t;++j) {
        const int at=start+j*d;
        h=__fadd_rn(__fmul_rn(a[at],h),b[at]);
        y[at]=h;
    }
}
extern "C" __global__ void differentiate(const float *a, const float *y, const float *x,
                                          const float *e, float *da, float *db, float *dx,
                                          int n, int t, int d) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n*d) return;
    const int start=(i/d)*t*d+i%d;
    float h=0.f;
    for (int j=t-1;j>=0;--j) {
        const int at=start+j*d;
        const float v=j>0 ? y[at-d] : x[i];
        float g=__fadd_rn(e[at],h);
        da[at]=__fmul_rn(g,v);
        db[at]=g;
        h=__fmul_rn(g,a[at]);
    }
    dx[i]=h;
}
"""
P=c.c_void_p
I=c.c_int
S=c.c_char_p
U=c.c_uint
B=c.byref


def check(status,method):
    if status:
        raise RuntimeError(f"{method} failed, status {status}")


def compiler():
    fp=Path(torch.__file__).resolve().parent/"lib"
    candidates=[p for p in fp.glob("nvrtc64_*_0.dll") if p.is_file()]
    if len(candidates)!=1:
        raise RuntimeError("One PyTorch NVRTC library is required")
    return c.WinDLL(str(candidates[0]))


def create(major,minor):
    rtc=compiler()
    program=P()
    code=KERNEL.encode("ascii")
    name=b"sequential.cu"
    check(rtc.nvrtcCreateProgram(B(program),S(code),S(name),0,None,None),"create")
    try:
        options=(S*3)(f"--gpu-architecture=compute_{major}{minor}".encode(),
                      b"--fmad=false",b"--ftz=false")
        check(rtc.nvrtcCompileProgram(program,len(options),options),"compile")
        length=c.c_size_t()
        check(rtc.nvrtcGetPTXSize(program,B(length)),"code size")
        image=c.create_string_buffer(length.value)
        check(rtc.nvrtcGetPTX(program,image),"code")
        return image
    finally:
        check(rtc.nvrtcDestroyProgram(B(program)),"destroy program")


@lru_cache(None)
def kernel(device):
    """One module per device for the duration of this training process."""
    if os.name!="nt" or not torch.cuda.is_available():
        raise RuntimeError("This path requires local Windows CUDA")
    with torch.cuda.device(device):
        torch.cuda.current_stream(device)
        image=create(*torch.cuda.get_device_capability(device))
        drv=c.WinDLL("nvcuda.dll",winmode=0x800)  # Windows system directory
        mod=P()
        check(drv.cuModuleLoadData(B(mod),image),"load")
        functions=[]
        for name in (b"advance",b"differentiate"):
            fn=P()
            check(drv.cuModuleGetFunction(B(fn),mod,S(name)),"lookup")
            functions.append(fn)
        drv.cuLaunchKernel.argtypes=[P,U,U,U,U,U,U,U,P,c.POINTER(P),P]
        return drv,mod,functions


def run(reverse,shape,*tensors):
    n,t,d=shape
    assert len(tensors)==(7 if reverse else 4)
    assert min(shape)>0 and n*t*d<2**31
    device=tensors[0].device
    assert device.type=="cuda"
    for j,x in enumerate(tensors):
        assert x.is_contiguous() and x.dtype==torch.float32 and x.device==device
        assert x.shape==((n,d) if j==2 or (reverse and j==6) else (n,t,d))
    with torch.cuda.device(device):
        drv,mod,funcs=kernel(device)
        stream=torch.cuda.current_stream(device)
        params=[P(x.data_ptr()) for x in tensors]+[I(n),I(t),I(d)]
        argv=(P*len(params))(*map(c.addressof,params))
        check(drv.cuLaunchKernel(funcs[int(reverse)],(n*d+127)//128,1,1,128,1,1,0,
                                 P(stream.cuda_stream),argv,None),"launch")
        for x in tensors:
            x.record_stream(stream)


class _Cell(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,b,x):
        y=torch.empty_like(a)
        run(False,a.shape,a,b,x,y)
        ctx.save_for_backward(a,y,x)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,dy):
        a,y,x=ctx.saved_tensors
        da,db,dx=torch.empty_like(a),torch.empty_like(y),torch.empty_like(x)
        run(True,a.shape,a,y,x,dy.contiguous(),da,db,dx)
        return da,db,dx


def native(a,b,x,fast=True):
    if not a.is_cuda or a.dtype!=torch.float32 or b.dtype!=a.dtype or x.dtype!=a.dtype:
        from book_scan import serial
        return serial(a,b,x)
    return _Cell.apply(a.contiguous(),b.contiguous(),x.contiguous())


def enable():
    # Only in this isolated training interpreter. The reference implementation
    # used by other runs, the seed weights and source files stay intact.
    import book_cell
    import book_rivet
    import refrain_cell
    book_cell.scan=book_rivet.scan=native
    if hasattr(refrain_cell,"scan"):
        refrain_cell.scan=native
