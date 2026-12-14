"""Build the platform-specific Rust library for a binary wheel."""

import subprocess
import sysconfig
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class NativeWheel(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return
        crate = Path(self.root) / "rust/principia_kernel"
        target = crate / "target"
        subprocess.run(
            ["cargo", "build", "--release", "--locked", "--offline", "--manifest-path",
             str(crate / "Cargo.toml"), "--target-dir", str(target)],
            check=True,
        )
        lib = target / "release/libprincipia_kernel.so"
        build_data["force_include"][str(lib)] = "principia/_principia_kernel.so"
        # ctypes uses the platform C ABI and has no CPython extension ABI.
        platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        build_data.update(tag=f"py3-none-{platform}", pure_python=False)
