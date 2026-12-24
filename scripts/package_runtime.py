# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Export a relocatable, checksum-verified runtime from one complete native stage."""

import argparse
import hashlib
import io
import json
import runpy
from pathlib import Path
import tarfile
import tempfile

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def package(stage: Path, output: Path) -> None:
    """Publish only recorded runtime files and notices. Reject stale, missing or redirected resources."""
    project = Path(__file__).resolve().parents[1]
    root = stage / "hyper_multicore"
    info_file = root / "build_info.json"
    if root.is_symlink() or info_file.is_symlink() or output.resolve().is_relative_to(stage.resolve()):
        raise ValueError("Use an independent output and a real runtime directory")
    identity = info_file.read_bytes()
    info = json.loads(identity)
    if not info.get("complete_package") or not info.get("payload_sha256"):
        raise ValueError("A complete assembled native package is required")
    manifest_api = runpy.run_path(str(project / "sdk/runtime/python/_native_manifest.py"))
    expected = {**info["payload_sha256"], "build_info.json": hashlib.sha256(identity).hexdigest()}
    files = _inventory(root)
    if files.keys() != expected.keys():
        raise ValueError(f"Unexpected runtime file set: {sorted(files.keys() ^ expected.keys())}")
    product = _expected_product(project, files, expected, info)
    manifest_api["validate_deployment_metadata"](info, expected=product)
    sources = {f"runtime/hyper_multicore/{name}": (path, expected[name]) for name, path in files.items()}
    for name in ("LICENSE", "Third_Party_Open_Source_Software_Notice"):
        sources[name] = (project / name, None)
    sources["README.md"] = (project / "docs/runtime.md", None)
    _publish(sources, output)


def _expected_product(project: Path, files: dict, expected: dict, info: dict) -> dict:
    """Read the SDK contract and the inventory for the selected package format."""
    # The full adapter format has no component list. Its inventory is owned
    # by the release catalog, while external selections bind their own list.
    adapter_path = "adapters/manifest.json"
    if adapter_path not in files:
        raise ValueError("Missing adapter manifest for deployment identity")
    data = files[adapter_path].read_bytes()
    if hashlib.sha256(data).hexdigest() != expected[adapter_path]:
        raise ValueError("Changed adapter manifest for deployment identity")
    adapter = json.loads(data)
    if adapter.get("schema_version") == 2 and "components" not in adapter and "components" not in info:
        with (project / "packaging/product.toml").open("rb") as catalog:
            components = tomllib.load(catalog)["components"]
    elif adapter.get("schema_version") == 3 and adapter.get("components") == info.get("components"):
        components = adapter.get("components")
    else:
        raise ValueError("Inconsistent adapter and deployment identity")
    version = json.loads((project / "sdk/docs/api.json").read_bytes())["version"]
    product = {"components": components, "sdk_api": str(version)}
    if "product" in adapter and adapter["product"] != product:
        raise ValueError("Adapter identity differs from the deployment contract")
    return product


def _inventory(root: Path) -> dict[str, Path]:
    """Reject redirected runtime files before creating an archive."""
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Redirected runtime entry: {path}")
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(root).as_posix()] = path
    return files


def _publish(sources: dict[str, tuple[Path, str | None]], output: Path) -> None:
    """Check each file while packing and replace the destination only on success."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        candidate = Path(work) / "runtime.tar.gz"
        checks = []
        with tarfile.open(candidate, "w:gz") as archive:
            for name, (path, digest) in sorted(sources.items()):
                if any(char in name for char in ("\n", "\r", "\\")):
                    raise ValueError(f"Unsupported archive name: {name!r}")
                data = path.read_bytes()
                actual = hashlib.sha256(data).hexdigest()
                if digest is not None and actual != digest:
                    raise ValueError(f"Changed runtime resource: {name}")
                entry = tarfile.TarInfo(name)
                entry.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
                checks.append(f"{actual}  {name}\n")
            manifest = "".join(checks).encode()
            entry = tarfile.TarInfo("SHA256SUMS")
            entry.size = len(manifest)
            archive.addfile(entry, io.BytesIO(manifest))
        candidate.replace(output)


def main() -> None:
    """Accept a stage directory from a local or standalone build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination .tar.gz outside the stage")
    parser.add_argument("--stage", type=Path, default=Path("build/stage"))
    args = parser.parse_args()
    package(args.stage, args.output)


if __name__ == "__main__":
    main()
