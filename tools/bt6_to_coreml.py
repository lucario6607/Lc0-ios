#!/usr/bin/env python3
"""Convert native BT6 using its checkpoint-specific INT8 calibration and D1 head."""

import argparse
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import coremltools as ct
import numpy as np
import torch
from torch import nn
from coremltools.converters.mil.frontend.torch.ops import logical_and, logical_not, logical_or
from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY
from coremltools.converters.mil.mil import types


def register_relation_ops():
    # TorchScript spells the boolean operators in BT6Relations as dunders.
    for name, op in (("and", logical_and), ("or", logical_or), ("invert", logical_not)):
        if _TORCH_OPS_REGISTRY.get_func(name) is None:
            _TORCH_OPS_REGISTRY.set_func_by_name(op, name)


def read_buffers(path):
    dtypes = {1: "<f4", 2: "i1", 6: "<i4", 10: "<f2"}
    tensors = {}
    with path.open("rb") as stream:
        eps, triplet_path = stream.readline().split()
        for line in stream:
            name, dtype, rank, *tail = line.decode("ascii").split()
            *shape, size = map(int, tail)
            if len(shape) != int(rank):
                raise ValueError(f"Invalid buffer header for {name}")
            tensors[name] = np.frombuffer(stream.read(size), dtype=dtypes[int(dtype)]).reshape(shape)
    return tensors, dict(norm_eps=float(eps), triplet_contraction="path" if triplet_path == b"1" else "ag")


class CalibratedLinear(nn.Module):
    def __init__(self, tensors, stem, reciprocal, ane):
        super().__init__()
        self.ane = ane
        dtype = np.float16 if ane else np.float32
        self.weight = nn.Parameter(torch.from_numpy(tensors[stem + "/w"].astype(dtype)),
                                   requires_grad=False)
        for name, key in (("reciprocal", reciprocal), ("scale", stem + "/scale"),
                          ("bias", stem + "/bias")):
            self.register_buffer(name, torch.tensor(tensors[key], dtype=torch.float32))
        # Core ML stores the exact signed byte codes with a unit scale. The
        # calibrated output scales are applied after the dot product.
        for name, value in (("compression_type", [3]), ("quantization_n_bits", 8),
                            ("quantization_scale", [[1.0]]), ("zero_point", [[0]])):
            metadata = torch.tensor(value, dtype=self.weight.dtype if name == "quantization_scale" else None)
            self.register_buffer("_COREML_/weight/" + name, metadata)

    def forward(self, x):
        codes = torch.floor(x * self.reciprocal + 0.5).clamp(-127, 127)
        if self.ane:
            # The signed codes fit exactly in FP16 after division by 128.
            # Scale before the projection to keep its FP16 output in range.
            accum = nn.functional.linear((codes / 128).half(), self.weight).float() * 128
        else:
            accum = nn.functional.linear(codes, self.weight.float())
        return accum * self.scale + self.bias


def make_model(exporter, tensors, config, ane=False):
    cfg = exporter.BT6Config.from_served(tensors, **config)
    projections = {}
    for block in range(cfg.layers):
        p = f"/encoder{block}"
        for suffix, stem, reciprocal in (
            ("/mha/qkvg", "/mha/qkv/i8", "/ln1/quant/r"),
            ("/mha/out", "/mha/out/i8", "/mha/out/i8/r"),
            ("/ffn/dense1", "/ffn/dense1/i8", "/ln2/quant/r"),
            ("/ffn/dense2", "/ffn/dense2/i8", "/ffn/mid/i8/r"),
        ):
            projections[p + suffix] = CalibratedLinear(tensors, p + stem, p + reciprocal, ane)

    floats = {key: value for key, value in tensors.items()
              if "/i8/" not in key and "/quant/" not in key and
              not key.endswith("_d1") and key.rsplit("/", 1)[0] not in projections}
    floats["/value/dense2/w"] = tensors["/value/dense2/w_d1"]
    floats["/value/dense2/b"] = tensors["/value/dense2/b_d1"]
    # Kovax's buffers already fold residual alpha into the INT8 out
    # projections. The inherited forward method still multiplies by alpha.
    for block in range(cfg.layers):
        for branch in ("mha", "ffn"):
            floats[f"/encoder{block}/{branch}/alpha/w"] = np.ones(1, dtype=np.float32)

    class Model(exporter.BT6Served):
        def __init__(self):
            super().__init__(floats, cfg, torch.float32)
            self.gather = torch.tensor(tensors["/policy/map/w"], dtype=torch.int64)
            self.projections = nn.ModuleList(projections.values())
            self.lookup = {key: i for i, key in enumerate(projections)}
            self.register_buffer("_COREML_/metadata_version", torch.tensor(2))

        def dense(self, x, prefix):
            if prefix in self.lookup:
                return self.projections[self.lookup[prefix]](x)
            return super().dense(x, prefix)

        def glu(self, x, prefix):
            if prefix + "/dense1" not in self.lookup:
                return super().glu(x, prefix)
            pairs = self.dense(x, prefix + "/dense1").reshape(*x.shape[:-1], -1, 2)
            return self.dense(torch.sigmoid(pairs[..., 0]) * pairs[..., 1], prefix + "/dense2")

        def forward(self, planes):
            return super().forward(planes)[:3]

    return Model().eval()


def check_int8_weights(program, model):
    def digest(codes):
        return (codes.shape, hashlib.sha256(codes.tobytes()).digest())

    expected = Counter(digest(layer.weight.detach().numpy().astype(np.int8))
                       for layer in model.projections)
    actual = Counter(digest(op.data.val) for op in program.functions["main"].operations
                     if op.op_type == "constexpr_blockwise_shift_scale" and op.data.val.dtype == np.int8)
    if actual != expected:
        raise ValueError("MIL did not preserve the checkpoint's signed INT8 weight codes")
    if model.projections[0].ane:
        fp16_projections = sum(op.op_type == "linear" and op.x.dtype == types.fp16
                               and op.weight.op.op_type == "constexpr_blockwise_shift_scale"
                               for op in program.functions["main"].operations)
        if fp16_projections != len(model.projections):
            raise ValueError(f"Expected {len(model.projections)} FP16 linear ops, found {fp16_projections}")
    return sum(actual.values())


def validation_planes(exporter, batch):
    planes = exporter.startpos_planes(batch)
    # Sample different opening boards in larger batches to catch mixups
    # between positions. Both colors make the corresponding opening move.
    moves = ((0, 1, 4, 3, 4), (1, 0, 6, 2, 5), (0, 1, 3, 3, 3))
    for position, (piece, row, col, dest_row, dest_col) in zip(planes[1:], moves):
        position[piece, row, col] = position[piece + 6, 7 - row, col] = 0
        position[piece, dest_row, dest_col] = position[piece + 6, 7 - dest_row, dest_col] = 1
    return torch.from_numpy(planes)


def check_predictions(got, reference, batch):
    policy, wdl, mlh = (np.asarray(got[key]) for key in ("policy", "wdl", "mlh"))
    for output, expected in zip((policy, wdl, mlh), reference):
        if output.shape != tuple(expected.shape) or not np.isfinite(output).all():
            raise ValueError("Core ML returned invalid BT6 output")

    policy_ref = torch.log_softmax(reference[0], dim=-1)
    policy_got = torch.log_softmax(torch.from_numpy(policy), dim=-1)
    kl = (policy_ref.exp() * (policy_ref - policy_got)).sum(dim=-1).max().item()
    wdl_error = (reference[1].softmax(dim=-1) -
                 torch.from_numpy(wdl).softmax(dim=-1)).abs().max().item()
    mlh_error = np.max(np.abs(reference[2].numpy() - mlh))
    print(f"BT6 batch {batch}: max policy KL {kl:.5f}, WDL probability error {wdl_error:.4f}, "
          f"moves-left error {mlh_error:.3f}", flush=True)
    if kl > 0.01 or wdl_error > 0.03 or mlh_error > 2:
        raise ValueError("Core ML predictions differ from the calibrated BT6 reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", required=True, type=Path)
    parser.add_argument("--extractor", required=True, type=Path)
    parser.add_argument("--cerestrain", required=True, type=Path,
                        help="CeresTrain src/CeresTrainPy directory")
    parser.add_argument("--exporter", required=True, type=Path, help="Lepned's bt6_export_onnx.py")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--policy-head", default="vanilla")
    parser.add_argument("--value-head", default="winner")
    parser.add_argument("--batch-sizes", default="1")
    parser.add_argument("--ane", action="store_true", help="Use FP16 on the large INT8-weight projections")
    parser.add_argument("--build-only", action="store_true",
                        help="Validate the MIL graph on hosts without Core ML")
    args = parser.parse_args()
    register_relation_ops()
    sizes = sorted({int(s) for s in args.batch_sizes.split(",")})
    if sizes[0] < 1:
        parser.error("batch sizes must be positive")
    sys.path.insert(0, str(args.cerestrain.resolve()))
    spec = importlib.util.spec_from_file_location("bt6_plain_export", args.exporter)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    args.out.mkdir(parents=True, exist_ok=True)
    output_names = ("policy", "wdl", "mlh")
    with tempfile.TemporaryDirectory(dir=args.out) as tmp, torch.no_grad():
        tmp = Path(tmp)
        raw, packed = tmp / "net.pb", tmp / "buffers.bin"
        with gzip.open(args.net, "rb") as src, raw.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        subprocess.run([args.extractor.resolve(), raw, packed, args.policy_head, args.value_head],
                       check=True)
        raw.unlink()
        tensors, config = read_buffers(packed)
        model = make_model(exporter, tensors, config, args.ane)
        del tensors
        packed.unlink()
        descriptor = ct.utils.MultiFunctionDescriptor()
        for batch in sizes:
            print(f"BT6 batch {batch}: tracing", flush=True)
            planes = validation_planes(exporter, batch)
            for layer in model.projections:
                layer.ane = False
            reference = model(planes)
            for layer in model.projections:
                layer.ane = args.ane
            if not all(torch.isfinite(output).all() for output in reference):
                raise ValueError("BT6 reference produced non-finite outputs")
            trace = torch.jit.trace(model, planes, check_trace=False)
            converted = ct.convert(
                trace, convert_to="milinternal" if args.build_only else "mlprogram",
                inputs=[ct.TensorType(name="planes", shape=planes.shape, dtype=np.float32)],
                outputs=[ct.TensorType(name=name, dtype=np.float32) for name in output_names],
                compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.iOS18,
                skip_model_load=True,
            )
            if args.build_only:
                compressed = check_int8_weights(converted, model)
                print(f"BT6 batch {batch}: MIL built with {compressed} INT8 matrices", flush=True)
            else:
                # The accessor deep-copies the whole graph and can hit Python's
                # recursion limit on BT6. This check only reads the program.
                check_int8_weights(converted._mil_program, model)
                package = tmp / f"b{batch}.mlpackage"
                converted.save(str(package))
                units = ct.ComputeUnit.CPU_AND_NE if args.ane else ct.ComputeUnit.CPU_ONLY
                loaded = ct.models.MLModel(str(package), compute_units=units)
                got = loaded.predict({"planes": planes.numpy()})
                check_predictions(got, reference, batch)
                descriptor.add_function(str(package), "main", f"b{batch}")
                del loaded
            del trace, converted
        if args.build_only:
            return
        name = args.net.name.removesuffix(".pb.gz") + ("-int8-ane" if args.ane else "-int8")
        descriptor.default_function_name = f"b{sizes[0]}"
        ct.utils.save_multifunction(descriptor, str(args.out / f"{name}.mlpackage"))
    # The extractor validates the BT6 architecture. Pass the original input
    # encoding to lc0, which still handles position encoding on the phone.
    from lc0_to_coreml import network_format
    meta = dict(name=name, batch_sizes=sizes, precision="int8-ane" if args.ane else "int8", input="planes",
                outputs={name: name for name in output_names}, format=network_format(args.net))
    (args.out / "lc0coreml.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
