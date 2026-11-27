"""Compile a .cu file to a cubin with nvcc and launch its kernels through the CUDA driver API (ctypes).

No host code is compiled or linked, so this needs neither a C++ extension build nor nvlink. PyTorch owns the context:
the cubin is loaded into the primary context PyTorch already made current, and kernels run on PyTorch's current stream.
"""
import ctypes, hashlib, os, pathlib, shutil, subprocess, sys

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"

# CUfunction_attribute values (cuda.h)
_ATTR = {"max_threads": 0, "shared_bytes": 1, "local_bytes": 3, "num_regs": 4}


def _nvcc_env():
    env = dict(os.environ)
    if os.name == "nt" and shutil.which("cl") is None:  # nvcc needs MSVC's cl.exe as the host preprocessor
        cl = os.environ.get("ATTNLAB_CL_DIR") or (
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64")
        env["PATH"] = cl + os.pathsep + env["PATH"]
    return env


def arch():
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}"


def build(src: pathlib.Path, sm: str, extra=()) -> pathlib.Path:
    """nvcc -cubin, cached by (source, arch, flags)."""
    flags = ["-O3", "--use_fast_math", "-lineinfo", "-std=c++17", *extra]
    key = hashlib.sha1(src.read_bytes() + " ".join([sm, *flags]).encode()).hexdigest()[:12]
    out = BUILD / f"{src.stem}-{sm}-{key}.cubin"
    if not out.exists():
        BUILD.mkdir(exist_ok=True)
        cmd = ["nvcc", "-cubin", f"-arch={sm}", *flags, "-o", str(out), str(src)]
        r = subprocess.run(cmd, capture_output=True, text=True, env=_nvcc_env())
        if r.returncode:
            sys.stderr.write(r.stdout + r.stderr)
            raise RuntimeError("nvcc failed: " + " ".join(cmd))
    return out


class _Driver:
    def __init__(self):
        self.lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")

    def __call__(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            msg = ctypes.c_char_p()
            self.lib.cuGetErrorString(rc, ctypes.byref(msg))
            raise RuntimeError(f"{name} -> {rc} {msg.value.decode() if msg.value else ''}")


class Module:
    """Kernels of one cubin. Arguments: torch tensors become device pointers, Python ints become int32 and floats
    become float32 (that is all the kernels here take)."""

    def __init__(self, cubin):
        """cubin: a path, or the image bytes."""
        torch.cuda.init()
        torch.empty(1, device="cuda")  # make PyTorch's primary context current on this thread
        self.drv = _Driver()
        self._image = cubin if isinstance(cubin, bytes) else cubin.read_bytes()
        self.mod = ctypes.c_void_p()
        self.drv("cuModuleLoadData", ctypes.byref(self.mod), ctypes.c_char_p(self._image))
        self.funcs = {}

    def func(self, name):
        if name not in self.funcs:
            f = ctypes.c_void_p()
            self.drv("cuModuleGetFunction", ctypes.byref(f), self.mod, name.encode())
            self.funcs[name] = f
        return self.funcs[name]

    def attrs(self, name):
        out = {}
        for k, a in _ATTR.items():
            v = ctypes.c_int()
            self.drv("cuFuncGetAttribute", ctypes.byref(v), a, self.func(name))
            out[k] = v.value
        return out

    def launch(self, name, grid, block, *args, shared=0):
        vals = []
        for a in args:
            if isinstance(a, torch.Tensor):
                vals.append(ctypes.c_uint64(a.data_ptr()))
            elif isinstance(a, bool) or isinstance(a, int):
                vals.append(ctypes.c_int(int(a)))
            elif isinstance(a, float):
                vals.append(ctypes.c_float(a))
            else:
                raise TypeError(type(a))
        params = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        g = tuple(grid) + (1,) * (3 - len(grid))
        b = tuple(block) + (1,) * (3 - len(block))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.drv("cuLaunchKernel", self.func(name), *[ctypes.c_uint(x) for x in g], *[ctypes.c_uint(x) for x in b],
                 ctypes.c_uint(shared), stream, params, None)
