# SPDX-License-Identifier: Apache-2.0
"""Optional native backend for the Ascend Store libaio comparison."""

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    name="ascend-store-libaio",
    version="0.1.0",
    packages=[],
    ext_modules=[
        Pybind11Extension(
            "ascend_store_libaio",
            ["libaio.cpp"],
            libraries=["aio", "ascendcl"],
            cxx_std=17,
        )
    ],
)
