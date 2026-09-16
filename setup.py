"""Install GraphGym and build the native SLG2/stat extensions."""

import sys
from pathlib import Path

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

ROOT = Path(__file__).resolve().parent

README = (ROOT / "README.md").read_text(encoding="utf-8")

if sys.platform == "win32":
    COMPILE_ARGS = ["/std:c++17", "/O2"]
else:
    COMPILE_ARGS = ["-std=c++17", "-O3"]


def cpp_extension(name, source):
    """Describe one PyTorch C++ extension relative to the repository root."""
    return CppExtension(
        name=name,
        sources=[str(ROOT / source)],
        extra_compile_args=COMPILE_ARGS,
    )


setup(
    name="graphgym",
    version="0.4.0",
    author="Jiaxuan You",
    author_email="jiaxuan@cs.stanford.edu",
    description="GraphGym experiments for super line graph neural networks",
    long_description=README,
    long_description_content_type="text/markdown",
    url="https://github.com/snap-stanford/graphgym",
    license="MIT",
    packages=find_packages(include=("graphgym", "graphgym.*")),
    ext_modules=[
        cpp_extension(
            "slg2lib",
            "graphgym/contrib/slg2/slg2lib.cpp",
        ),
        cpp_extension(
            "stat.tools._l2_direct_dense",
            "stat/tools/direct_dense_only.cpp",
        ),
        cpp_extension(
            "stat.tools._l3_direct_dense",
            "stat/tools/direct_dense_l3_only.cpp",
        ),
        cpp_extension(
            "stat.tools._wl_direct_dense",
            "stat/tools/direct_dense_wl.cpp",
        ),
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.7",
)
