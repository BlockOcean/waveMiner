Third-party code in the Windows package of waveMiner, and its licenses

waveMiner itself has the GNU GPL version 3 or later. See the files COPYRIGHT and LICENSE, next to waveMiner.exe.
The package includes this code from other authors:

- GMP 6.3.0 (libgmp-10.dll, libgmpxx-4.dll): GNU LGPL v3 or GNU GPL v2.
  GMP-COPYING.LESSERv3.txt, GMP-COPYINGv3.txt, GMP-COPYINGv2.txt.
  We built it from https://gmplib.org/download/gmp/gmp-6.3.0.tar.xz and did not change the source code.
  You can replace the two DLLs with a different build of GMP 6.
- curl 8.14.1 (linked into waveMiner.exe): curl license. curl-COPYING.txt.
- nlohmann/json 3.12.0 (compiled in): MIT. nlohmann-json-LICENSE.MIT.txt.
- Khronos OpenCL headers 2024.10.24 (compiled in): Apache 2.0. OpenCL-Headers-LICENSE.txt.
- LLVM libc++ and libunwind (libc++.dll, libunwind.dll) and compiler runtime: Apache 2.0 with LLVM exceptions.
  LLVM-LICENSE.txt.
- MinGW-w64 runtime (linked in): MinGW-w64-runtime-COPYING.txt.
- AMD Display Library (ADL) SDK declarations (compiled in): MIT. AMD-ADL-SDK-LICENSE.txt.

The package does not include atiadlxx.dll and OpenCL.dll. They are a part of the AMD driver.
