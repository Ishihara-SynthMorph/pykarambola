"""Build script for Cython accelerator extension (optional)."""

import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

try:
    from setuptools.errors import (
        CCompilerError,
        CompileError,
        ExecError,
        LinkError,
        PlatformError,
    )
    _BUILD_ERRORS = (
        CompileError,
        LinkError,
        ExecError,
        PlatformError,
        CCompilerError,
        OSError,
        ValueError,
    )
except ImportError:
    _BUILD_ERRORS = (Exception,)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


DISABLE_ACCEL = _env_flag("PYKARAMBOLA_DISABLE_ACCEL")
REQUIRE_ACCEL = _env_flag("PYKARAMBOLA_REQUIRE_ACCEL")


class _OptionalBuildExt(build_ext):
    """Build Cython extension, falling back to pure Python on failure."""

    def run(self):
        try:
            super().run()
        except _BUILD_ERRORS as exc:
            if REQUIRE_ACCEL:
                raise
            print(
                f"WARNING: Could not build optional Cython extension "
                f"pykarambola._accel ({exc}); falling back to pure-Python "
                f"implementation.",
                file=sys.stderr,
            )

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except _BUILD_ERRORS as exc:
            if REQUIRE_ACCEL:
                raise
            print(
                f"WARNING: Could not build optional Cython extension "
                f"pykarambola._accel ({exc}); falling back to pure-Python "
                f"implementation.",
                file=sys.stderr,
            )


if DISABLE_ACCEL:
    extensions = []
else:
    try:
        import numpy as np
        from Cython.Build import cythonize

        extensions = cythonize(
            [
                Extension(
                    "pykarambola._accel",
                    ["pykarambola/_accel.pyx"],
                    include_dirs=[np.get_include()],
                    define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
                )
            ],
            language_level=3,
        )
    except ImportError as exc:
        if REQUIRE_ACCEL:
            raise
        print(
            f"WARNING: Could not build optional Cython extension "
            f"pykarambola._accel ({exc}); falling back to pure-Python "
            f"implementation.",
            file=sys.stderr,
        )
        extensions = []

setup(
    ext_modules=extensions,
    cmdclass={"build_ext": _OptionalBuildExt},
)
