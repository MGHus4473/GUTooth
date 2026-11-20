"""Build the CPU kernels using fixed and verified header sources."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from urllib.request import urlopen

SOURCES = {
    "eigen_geometry": {
        "url": "https://gitlab.com/libeigen/eigen/-/archive/3147391d946bb4b6c68edd901f2add6ac1f31f8c/eigen-3147391d946bb4b6c68edd901f2add6ac1f31f8c.tar.gz",
        "sha256": "0c8c490764f9c2a793133491adca0cd073b73e0bde965c68cbe58d91b5ed4261",
    },
    "eigen_qem": {
        "url": "https://gitlab.com/libeigen/eigen/-/archive/0fd6b4f71dd85b2009ee4d1aeb296e2c11fc9d68/eigen-0fd6b4f71dd85b2009ee4d1aeb296e2c11fc9d68.tar.gz",
        "sha256": "0fa24d921e5ead2d5fe405fff2ac9bb167b155cd767ba42a9f613ddb44d7e4ae",
    },
    "libigl": {
        "url": "https://codeload.github.com/libigl/libigl/tar.gz/7100764c2a2833284a8bdfa9b948d2b3bf124624",
        "sha256": "d9ff0704c04d720a7317f67008cfcec2110c2fab49389622c3107bf7b5da9a13",
    },
}


def obtain(name, cache):
    spec = SOURCES[name]
    destination = cache / name
    if (destination / ".verified").is_file() and (
        destination / ".verified"
    ).read_text() == spec["sha256"]:
        return destination
    archive = cache / (name + ".tar.gz")
    if (
        not archive.exists()
        or hashlib.sha256(archive.read_bytes()).hexdigest() != spec["sha256"]
    ):
        with urlopen(spec["url"], timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != spec["sha256"]:
            raise RuntimeError(f"Archive checksum mismatch: {name}")
        archive.write_bytes(content)
    temporary = cache / (name + ".unpack")
    temporary.mkdir(exist_ok=True)
    with tarfile.open(archive) as source:
        source.extractall(temporary, filter="data")
    roots = list(temporary.iterdir())
    if len(roots) != 1 or not roots[0].is_dir():
        raise RuntimeError("Unexpected header archive layout")
    if destination.exists():
        shutil.rmtree(destination)
    roots[0].replace(destination)
    temporary.rmdir()
    (destination / ".verified").write_text(spec["sha256"])
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir", type=Path, default=Path.home() / ".cache/gutooth-build"
    )
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (args.cache_dir / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        include = {name: obtain(name, args.cache_dir) for name in SOURCES}
        package = Path(__file__).resolve().parent
        source = package.parent / "cpp"
        output = package / "_native"
        output.mkdir(exist_ok=True)
        common = [
            args.cxx,
            "-O3",
            "-DNDEBUG",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-static-libgcc",
            "-static-libstdc++",
        ]
        commands = [
            (
                "kernels",
                common
                + [
                    "-ffp-contract=off",
                    "-fopenmp",
                    "-DIGL_PARALLEL_FOR_FORCE_SERIAL",
                    "-I",
                    str(include["eigen_geometry"]),
                    "-I",
                    str(include["libigl"] / "include"),
                    str(source / "kernels.cpp"),
                ],
            ),
            (
                "qem_native",
                common
                + [
                    "-DFAST=1",
                    "-DPROFILE=0",
                    "-DDEDUP=1",
                    "-I",
                    str(include["eigen_qem"]),
                    str(source / "qem_compact.cpp"),
                ],
            ),
        ]
        for name, command in commands:
            temporary = output / (name + ".so.tmp")
            subprocess.run(command + ["-o", str(temporary)], check=True)
            temporary.replace(output / (name + ".so"))
        print("Built CPU preprocessing libraries:", output)


if __name__ == "__main__":
    main()
