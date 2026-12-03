import os
from importlib.metadata import version
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

source_dir = Path("gemx_detector_cuda/csrc")
cutlass = Path(os.environ["GEMX_CUTLASS_INCLUDE_DIR"]).resolve()

setup(
    name="gemx-detector-cuda",
    version="0.1.0",
    packages=["gemx_detector_cuda"],
    python_requires=">=3.10",
    install_requires=[f"torch=={version('torch')}"],
    ext_modules=[
        CUDAExtension(
            "gemx_detector_cuda.libgemx_detector",
            sources=[str(source_dir / name) for name in ("ops.cpp", "qkv.cu")],
            include_dirs=[str(cutlass)],
            extra_compile_args={"nvcc": ["--expt-relaxed-constexpr"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
