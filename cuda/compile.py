"""Lower a standalone Blood kernel module to NVPTX, retaining device bounds traps."""

import os
from pathlib import Path
import re
import subprocess
import tempfile

from llvmlite import binding as llvm


def entry(ir, name):
    # Blood slices lower to (ptr, len) and a final mutable slice is passed by reference.
    # Flatten that last descriptor for cuLaunchKernel, injecting the row/column index.
    func = re.search(
        rf"^define [^\n]*?i8 (@blood\$xgkern_xgkern\.{name}\$\w+)\(([^\n]*)\)[^\n]*\n(.*?)^}}",
        ir, re.M | re.S,
    )
    if not func:
        raise ValueError(f"No Blood IR for {name}")
    fn, params, body = func.groups()
    args = [p.split(" ")[0] for p in params.split(", ")]
    if args[0] != "i64" or args[-1] != "ptr" or "dereferenceable(16)" not in params:
        raise ValueError(f"Unexpected Blood calling convention for {name}")
    body = re.sub(r"call void @__blood_trap_.*", "call void @llvm.trap()", body)
    body = re.sub(r", !prof !\d+", "", body)
    inputs = ", ".join(f"{t} %a{i}" for i, t in enumerate(args[1:-1]))
    return f"""
define internal fastcc i8 {fn}({params}) alwaysinline {{
{body}}}

define ptx_kernel void @{name}({inputs}, ptr %dst, i64 %len) {{
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %dim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %start = mul i32 %bid, %dim
  %idx = add i32 %start, %tid
  %lane = zext i32 %idx to i64
  %out = alloca {{ptr,i64}}, align 8
  store ptr %dst, ptr %out
  %size = getelementptr {{ptr,i64}}, ptr %out, i64 0, i32 1
  store i64 %len, ptr %size
  call fastcc i8 {fn}(i64 %lane, {inputs}, ptr %out)
  ret void
}}
"""


PRODUCTION = ("predict_row", "histogram_column", "explain_row", "histogram_reduce", "leaf_cache")


def compile_ptx(ir, kernels=PRODUCTION):
    types = sorted(set(re.findall(r"^%S_\w+ = type .*", ir, re.M)))
    source = """
target triple = "nvptx64-nvidia-cuda"
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare void @llvm.assume(i1)
declare void @llvm.trap()
declare i64 @llvm.fptoui.sat.i64.f32(float)
declare i64 @llvm.fptosi.sat.i64.f64(double)

define internal i64 @xgb_atomic_add(ptr %dst, i64 %len, i64 %idx, i64 %v) alwaysinline {
  %valid = icmp ult i64 %idx, %len
  br i1 %valid, label %ok, label %trap
trap:
  call void @llvm.trap()
  unreachable
ok:
  %p = getelementptr i64, ptr %dst, i64 %idx
  %old = atomicrmw add ptr %p, i64 %v monotonic, align 8
  ret i64 %old
}
""" + "\n".join(types)
    for kernel in kernels:
        source += entry(ir, kernel)
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    target = llvm.Target.from_triple("nvptx64-nvidia-cuda")
    machine = target.create_target_machine(cpu="sm_75", features="+ptx70", opt=3)
    module = llvm.parse_assembly(source)
    module.data_layout = str(machine.target_data)
    module.verify()
    tuning = llvm.create_pipeline_tuning_options(speed_level=3)
    builder = llvm.create_pass_builder(machine, tuning)
    builder.getModulePassManager().run(module, builder)
    module.verify()
    ptx = machine.emit_assembly(module)
    if ".extern" in ptx or ptx.count(".visible .entry") != len(kernels):
        raise ValueError("Incomplete device code")
    return ptx


def build(directory, blood, kernels=PRODUCTION):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([blood, "build", "xgkern.main", "--emit", "ir", "-o", tmp],
                       cwd=directory, check=True)
        ir = "\n".join(f.read_text() for f in sorted(Path(tmp).glob("*-shard_*.ll")))
        return compile_ptx(ir, kernels)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    ptx = build(root / "kernels", os.environ.get("BLOOD", "blood"))
    output = root.parent / "build/cuda"
    output.mkdir(exist_ok=True, parents=True)
    (output / "kernels.ptx").write_text(ptx)
    (output / "kernels.inc").write_text('R"PTX(' + ptx + ')PTX"\n')
