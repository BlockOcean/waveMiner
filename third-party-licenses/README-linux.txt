Third-party code in the Linux package of waveMiner, and its licenses

waveMiner itself has the GNU GPL version 3 or later. See the files COPYRIGHT and LICENSE, next to waveMiner.
The package includes this code from other authors:

- GMP 6.3.0 (libgmp.so.10, with its C++ part linked into waveMiner): GNU LGPL v3 or GNU GPL v2.
  GMP-COPYING.LESSERv3.txt, GMP-COPYINGv3.txt, GMP-COPYINGv2.txt.
  We built it from https://gmplib.org/download/gmp/gmp-6.3.0.tar.xz and did not change the source code.
  You can replace libgmp.so.10 with a different build of GMP 6. You can also build waveMiner from its source code with
  a different GMP.
- curl 8.14.1 (linked in): curl license. curl-COPYING.txt.
- Mbed TLS 3.6.8 (linked in): Apache 2.0 or GNU GPL v2 or later. MbedTLS-LICENSE.txt.
- nlohmann/json 3.12.0 (compiled in): MIT. nlohmann-json-LICENSE.MIT.txt.
- Khronos OpenCL headers 2024.10.24 (compiled in): Apache 2.0. OpenCL-Headers-LICENSE.txt.
- GCC's runtime libraries libstdc++ and libgcc (linked in): GNU GPL v3 with the GCC Runtime Library Exception.
  GCC-runtime-copyright.txt.
- AMD Display Library (ADL) SDK declarations (compiled in): MIT. AMD-ADL-SDK-LICENSE.txt.

The package does not include libOpenCL.so.1. It is a part of your system or of the AMD driver.
