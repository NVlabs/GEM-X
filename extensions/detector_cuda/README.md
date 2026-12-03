# GEM-X detector CUDA extension

Build the companion wheel in an environment with the target PyTorch CUDA
build, a matching CUDA toolkit, setuptools, wheel and Ninja. Use the CUTLASS
headers at NVIDIA/cutlass commit `7127592069c2fe01b041e174ba4345ef9b279671`.
Set the CUDA architectures to the GPUs covered by the wheel.

```sh
GEMX_CUTLASS_INCLUDE_DIR=/path/to/cutlass/include \
  TORCH_CUDA_ARCH_LIST="8.0;8.6" \
  python -m pip wheel --no-build-isolation --no-deps extensions/detector_cuda -w dist
```

The wheel declares the exact PyTorch build used for compilation. An index
serving the main package and its matching extension wheel can install both via
`pip install 'gem[cuda]'`. On supported CUDA devices the native77 loader uses
the extension automatically. Pass `fused_qkv=False` to use the PyTorch path.
