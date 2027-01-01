#!/usr/bin/env python3
# Copyright 2025 Birkbeck College. All rights reserved.
#
# Licensed under the MIT license. See file LICENSE for details.
#
# Author(s): J.S. Pons, Alex Noble and George Roussos
# -*- coding: utf-8 -*-
"""Build hook for optional native C voice-feature libraries (libeemd, libclose_ret).

All package metadata and dependencies are declared in ``pyproject.toml`` (PEP 621).
Native C extensions are strictly optional and never bundled into PyPI sdists:
when CMake or GNU GSL is unavailable (or ``PDKIT_SKIP_NATIVE=1`` is set), the
build continues cleanly and PDkit uses its pure-Python fallbacks.
"""

import glob
import os
import platform
import re
import shutil
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext as _build_ext
from setuptools.command.install import install


def _get_version():
    with open(os.path.join("pdkit", "_version.py"), encoding="utf-8") as f:
        return re.search(r'__version__ = "([^"]+)"', f.read()).group(1)


class VerifyVersionCommand(install):
    """Custom command to verify that the git tag matches our version."""

    description = "verify that the git tag matches our version"

    def run(self):
        version = _get_version()
        if os.getenv("GITHUB_REF_TYPE") == "tag":
            tag = os.getenv("GITHUB_REF_NAME")
        else:
            tag = os.getenv("GIT_TAG")
        if not tag:
            sys.exit("No git tag found in environment (expected GITHUB_REF_NAME or GIT_TAG)")
        normalized_tag = tag[1:] if tag.startswith("v") else tag
        if normalized_tag != version:
            sys.exit(f"Git tag: {tag} does not match the version of this app: {version}")


class BuildExtOptional(_build_ext):
    """Attempt to build optional native C libraries via CMake; continue if unavailable."""

    def run(self):
        if os.getenv("PDKIT_SKIP_NATIVE") == "1":
            print("PDKIT_SKIP_NATIVE=1: skipping optional CMake native builds")
            return

        for label, builder, fallback in (
            ("libeemd", self.build_libeemd, "pure Python EMD"),
            ("libclose_ret", self.build_libclose_ret, "pure Python RPDE"),
        ):
            try:
                builder()
                print(f"{label} C extension built successfully")
            except Exception as e:
                print(f"Warning: Could not build {label}: {e}", file=sys.stderr)
                print(f"Falling back to {fallback} (slower)", file=sys.stderr)

        try:
            super().run()
        except Exception:
            pass

    @staticmethod
    def _shared_lib_ext():
        sysname = platform.system()
        if sysname == "Windows":
            return ".dll"
        if sysname == "Darwin":
            return ".dylib"
        return ".so"

    def _build_cmake_lib(self, name, source_rel, target_stem):
        try:
            subprocess.check_call(
                ["cmake", "--version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError("CMake not found") from exc

        source_dir = os.path.abspath(source_rel)
        build_temp = os.path.abspath(os.path.join(self.build_temp, f"{name}_build"))
        os.makedirs(build_temp, exist_ok=True)

        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={build_temp}",
            f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={build_temp}",
            "-DBUILD_SHARED_LIBS=ON",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        subprocess.check_call(["cmake", source_dir] + cmake_args, cwd=build_temp)
        subprocess.check_call(["cmake", "--build", ".", "--config", "Release"], cwd=build_temp)

        ext = self._shared_lib_ext()
        expected_name = f"lib{target_stem}{ext}"
        patterns = [f"**/{expected_name}", f"**/{target_stem}{ext}"]
        libs = []
        for pat in patterns:
            libs = glob.glob(os.path.join(build_temp, pat), recursive=True)
            if libs:
                break

        if not libs:
            raise RuntimeError(f"Built library {expected_name} not found in {build_temp}")

        bin_dir = os.path.join("pdkit", "voice_features", "_bin")
        os.makedirs(bin_dir, exist_ok=True)
        dest = os.path.join(bin_dir, expected_name)
        shutil.copy2(libs[0], dest)
        print(f"Copied {os.path.basename(libs[0])} -> {dest}")

    def build_libeemd(self):
        """Build optional libeemd shared library (requires GNU GSL)."""
        self._build_cmake_lib(
            "libeemd",
            os.path.join("pdkit", "voice_features", "native", "libeemd"),
            "eemd",
        )

    def build_libclose_ret(self):
        """Build optional libclose_ret shared library."""
        self._build_cmake_lib(
            "libclose_ret",
            os.path.join("pdkit", "voice_features", "native", "close_ret"),
            "close_ret",
        )


setup(
    ext_modules=[
        Extension("pdkit.voice_features._libeemd_stub", sources=[]),
    ],
    cmdclass={
        "build_ext": BuildExtOptional,
        "verify": VerifyVersionCommand,
    },
)
