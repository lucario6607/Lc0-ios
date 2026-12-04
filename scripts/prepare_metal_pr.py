"""Add the pinned PR Metal sources alongside the existing iOS backend."""

import argparse
from pathlib import Path
import re


ROOT = Path("src/neural/backends")
FILES = (
    "metal_common.h",
    "network_metal.cc",
    "network_metal.h",
    "mps/MetalNetworkBuilder.h",
    "mps/MetalNetworkBuilder.mm",
    "mps/NetworkGraph.h",
    "mps/NetworkGraph.mm",
)
COMPILED = ("network_metal.cc", "mps/NetworkGraph.mm", "mps/MetalNetworkBuilder.mm")
BASELINE = "".join(f"      '{ROOT.as_posix()}/metal/{name}',\n" for name in COMPILED)
EXPERIMENT = "".join(f"      '{ROOT.as_posix()}/metal_pr2531/{name}',\n" for name in COMPILED)


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected exactly one match for {before!r}")
    return source.replace(before, after, 1)


def install(lc0, pr):
    meson = lc0 / "meson.build"
    build = meson.read_text(encoding="utf-8").replace(EXPERIMENT, "")
    if pr is not None:
        for name in FILES:
            source = (pr / ROOT / "metal" / name).read_text(encoding="utf-8")
            # Objective-C class and category names are global even though
            # the C++ classes live in a separate namespace.
            source = re.sub(r"\bmetal_backend\b", "metal_pr2531_backend", source)
            source = re.sub(r"\bLc0NetworkGraph\b", "Lc0PR2531NetworkGraph", source)
            source = re.sub(r"\bLc0Extensions\b", "Lc0PR2531Extensions", source)
            # Category names alone do not keep their selectors separate.
            source = re.sub(r"\bsizeOfDimensions(From)?\b", r"pr2531_sizeOfDimensions\1", source)
            source = source.replace("-(NSUInteger) size", "-(NSUInteger) pr2531_size")
            if name == "network_metal.cc":
                source = replace_once(source, 'REGISTER_NETWORK("metal", MakeMetalNetwork, 105)',
                                      'REGISTER_NETWORK("metal-pr2531", MakeMetalNetwork, 104)')
            if name == "mps/MetalNetworkBuilder.mm":
                source = replace_once(
                    source, "    NSArray<id<MTLDevice>> * devices = MTLCopyAllDevices();",
                    """#if TARGET_OS_OSX
    NSArray<id<MTLDevice>> * devices = MTLCopyAllDevices();
#else
    id<MTLDevice> systemDevice = MTLCreateSystemDefaultDevice();
    NSArray<id<MTLDevice>> * devices = systemDevice ? @[systemDevice] : @[];
#endif""")
            dest = lc0 / ROOT / "metal_pr2531" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(source, encoding="utf-8")
        build = replace_once(build, BASELINE, BASELINE + EXPERIMENT)
    meson.write_text(build, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lc0", type=Path)
    parser.add_argument("pr", nargs="?", type=Path)
    args = parser.parse_args()
    install(args.lc0, args.pr)
