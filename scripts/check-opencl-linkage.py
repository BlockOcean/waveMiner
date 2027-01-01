#!/usr/bin/env python3
"""Finds helper functions of the OpenCL source that have no definition if the compiler does not inline functions.

The script compiles the source offline with Clang for gfx1010 and examines the intermediate code (LLVM IR). It does not
test the installed AMD driver or measure the speed. Built-in functions can stay declarations, but each function of our
source must have a definition.
"""
import argparse
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--clang', required=True)
parser.add_argument('--output-dir', required=True, type=Path)
parser.add_argument('--source-dir', type=Path, default=Path(__file__).resolve().parent.parent)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
source = '\n'.join((args.source_dir / 'opencl' / name).read_text()
                   for name in ('fermat.cl', 'arithmetic.cl', 'pipeline.cl', 'pool.cl', 'sieve_bucket.cl', 'sieve_deep.cl'))
source_file = args.output_dir / 'combined.cl'
source_file.write_text(source)
helpers = set(re.findall(r'^[^\n;{}]*\b(?:void|int|uint|ulong)\s+(\w+)\s*\(', source, re.M))
assert 'construct_factor' in helpers
cases = 0
# Programs with 128 limbs use the 32-bit Fips code. The others use the digits of Fips29.
for limbs in (1, 36, 37, 128):
    ir_path = args.output_dir / f'limbs-{limbs}.ll'
    subprocess.run([args.clang, '-x', 'cl', '--target=amdgcn-amd-amdhsa', '-mcpu=gfx1010',
                    '-nogpulib', '-cl-std=CL1.2', f'-DLIMBS={limbs}', '-O0', '-fno-inline',
                    '-S', '-emit-llvm', str(source_file), '-o', str(ir_path)], check=True)
    ir = ir_path.read_text()
    declared = set(re.findall(r'^declare\b[^\n@]*@([\w.$]+)\(', ir, re.M))
    defined = set(re.findall(r'^define\b(?![^\n@]*\bavailable_externally\b)[^\n@]*@([\w.$]+)\(', ir, re.M))
    missing = (helpers & declared) - defined
    if missing:
        raise SystemExit(f'FAIL linkage limbs={limbs}: source-defined helpers have no emitted definition: {sorted(missing)}')
    cases += 1
    print(f'PASS linkage gfx1010 limbs={limbs}: no unresolved source-defined helper', flush=True)
print(f'PASS: {cases} offline kernel-linkage cases; runtime driver validation is still required.')
