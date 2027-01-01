cmake_minimum_required(VERSION 3.24)
project(waveMiner LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(CTest)
set(WAVEMINER_POCL_THREADS 4 CACHE STRING "CPU OpenCL test workers (use 1 for the PoCL 5 mixed-grid multi-queue cache defect)")
if(NOT WAVEMINER_POCL_THREADS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "WAVEMINER_POCL_THREADS must be a positive integer")
endif()
find_package(Threads REQUIRED)
find_path(GMP_INCLUDE_DIR gmpxx.h REQUIRED)
find_library(GMP_LIBRARY gmp REQUIRED)
find_library(GMPXX_LIBRARY gmpxx REQUIRED)
find_path(OPENCL_INCLUDE_DIR CL/cl.h REQUIRED)
find_path(JSON_INCLUDE_DIR nlohmann/json.hpp REQUIRED)
find_package(CURL REQUIRED)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/opencl/fermat.cl" WAVEMINER_OPENCL_KERNEL)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/opencl/arithmetic.cl" WAVEMINER_ARITHMETIC_KERNEL)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/opencl/lanes.cl" WAVEMINER_LANES_KERNEL)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/opencl/pipeline.cl" WAVEMINER_PIPELINE_KERNEL)
string(APPEND WAVEMINER_OPENCL_KERNEL "\n${WAVEMINER_ARITHMETIC_KERNEL}\n${WAVEMINER_LANES_KERNEL}\n${WAVEMINER_PIPELINE_KERNEL}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS opencl/fermat.cl opencl/arithmetic.cl opencl/lanes.cl opencl/pipeline.cl)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/opencl/pool.cl" WAVEMINER_POOL_KERNEL)
string(APPEND WAVEMINER_OPENCL_KERNEL "\n${WAVEMINER_POOL_KERNEL}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS opencl/pool.cl)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/opencl/sieve_bucket.cl" WAVEMINER_SIEVE_BUCKET_KERNEL)
string(APPEND WAVEMINER_OPENCL_KERNEL "\n${WAVEMINER_SIEVE_BUCKET_KERNEL}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS opencl/sieve_bucket.cl)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/opencl/sieve_deep.cl" WAVEMINER_SIEVE_DEEP_KERNEL)
string(APPEND WAVEMINER_OPENCL_KERNEL "\n${WAVEMINER_SIEVE_DEEP_KERNEL}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS opencl/sieve_deep.cl)
configure_file(opencl/kernel_source.hpp.in generated/kernel_source.hpp @ONLY)
# Writes the same source to a file, for compilers outside the miner.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/kernel_source.cl" "${WAVEMINER_OPENCL_KERNEL}")
add_library(waveminer-opencl src/OpenCL.cpp src/OpenCLDeepTable.cpp src/OpenCLSieve.cpp src/OpenCLPools.cpp)
target_include_directories(waveminer-opencl PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src" "${GMP_INCLUDE_DIR}"
    PRIVATE "${OPENCL_INCLUDE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(waveminer-opencl PUBLIC "${GMPXX_LIBRARY}" "${GMP_LIBRARY}" Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(waveminer-opencl PRIVATE -Wall -Wextra)

set(miner_sources src/Core.cpp src/Format.cpp src/PrimeTable.cpp src/PrimorialOffsets.cpp src/SysInfo.cpp src/CPUMiner.cpp src/CPUFermat.cpp src/CPUFermatIFMA.cpp src/CPUSieve.cpp)
add_library(waveminer-core ${miner_sources} src/GPUSettings.cpp src/GPUSensors.cpp src/GPUTuning.cpp src/ADL.cpp src/AmdgpuTuning.cpp)
target_compile_definitions(waveminer-core PUBLIC WAVEMINER_ENABLE_OPENCL)
target_link_libraries(waveminer-core PUBLIC waveminer-opencl)
add_executable(waveMiner src/main.cpp src/Startup.cpp src/Settings.cpp src/GPUs.cpp src/Mining.cpp src/OfflineMining.cpp src/Benchmark.cpp src/Stratum.cpp src/Pools.cpp src/Solo.cpp src/Connection.cpp src/Riecoin.cpp src/DevFee.cpp src/API.cpp src/HTTPServer.cpp src/tools.cpp src/Display.cpp)
target_include_directories(waveMiner PRIVATE "${JSON_INCLUDE_DIR}")
target_link_libraries(waveMiner PRIVATE waveminer-core CURL::libcurl)
# The version of the release. The miner shows it, adds it to the coinbase of solo blocks (/waveMiner1.0.1/) and
# sends it to the pools (waveMiner/1.0.1).
set(WAVEMINER_VERSION 1.0.1)
target_compile_definitions(waveMiner PRIVATE versionShort="${WAVEMINER_VERSION}" versionString="waveMiner\ ${WAVEMINER_VERSION}")
if(WIN32)
    target_compile_definitions(waveMiner PRIVATE CURL_STATICLIB)
    target_link_libraries(waveMiner PRIVATE ws2_32 bcrypt crypt32 psapi)
endif()

add_executable(opencl-check tests/opencl_check.cpp)
target_link_libraries(opencl-check PRIVATE waveminer-opencl)
add_executable(opencl-bench tests/opencl_bench.cpp)
target_link_libraries(opencl-bench PRIVATE waveminer-opencl)
add_executable(pools-check tests/pools_check.cpp)
target_link_libraries(pools-check PRIVATE waveminer-opencl)
install(TARGETS pools-check RUNTIME DESTINATION .)
add_executable(limits-check tests/limits_check.cpp)
target_link_libraries(limits-check PRIVATE waveminer-opencl)
install(TARGETS limits-check RUNTIME DESTINATION .)
add_executable(completion-check tests/completion_check.cpp)
target_link_libraries(completion-check PRIVATE waveminer-opencl)
add_executable(sieve-ring-check tests/sieve_ring_check.cpp)
target_link_libraries(sieve-ring-check PRIVATE waveminer-opencl)
add_executable(sieve-check tests/sieve_check.cpp)
target_link_libraries(sieve-check PRIVATE waveminer-opencl)
add_executable(program-cache-check tests/program_cache_check.cpp)
target_link_libraries(program-cache-check PRIVATE waveminer-opencl)
install(TARGETS program-cache-check RUNTIME DESTINATION .)
install(TARGETS completion-check RUNTIME DESTINATION .)
# Compares the engines for the Fermat test on the CPU with GMP. An emulation in plain C++ runs the IFMA kernel on all
# CPUs. The AVX-512 kernel runs only if the CPU (or Intel SDE) supports IFMA. With --bench, the program measures the
# speed of the engines.
add_executable(cpu-fermat-check tests/cpu_fermat_check.cpp src/CPUFermat.cpp src/CPUFermatIFMA.cpp)
target_include_directories(cpu-fermat-check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${GMP_INCLUDE_DIR}")
target_link_libraries(cpu-fermat-check PRIVATE "${GMPXX_LIBRARY}" "${GMP_LIBRARY}" Threads::Threads)
add_test(NAME cpu-fermat COMMAND cpu-fermat-check --quick)
install(TARGETS cpu-fermat-check RUNTIME DESTINATION .)
# Compares each position of the CPU sieve with GMP. With --bench, the program measures the speed of the sieve.
add_executable(cpu-sieve-check tests/cpu_sieve_check.cpp src/CPUSieve.cpp)
target_include_directories(cpu-sieve-check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${GMP_INCLUDE_DIR}")
target_link_libraries(cpu-sieve-check PRIVATE "${GMPXX_LIBRARY}" "${GMP_LIBRARY}" Threads::Threads)
add_test(NAME cpu-sieve COMMAND cpu-sieve-check --quick)
install(TARGETS cpu-sieve-check RUNTIME DESTINATION .)
# Tests the scheduler of the CPU miner with the sieve and the Fermat test. The results must be equal to those of GMP.
# The scheduler must not stop responding with consecutive jobs, with new blocks at random times, and with stops and
# restarts.
add_executable(cpu-miner-check tests/cpu_miner_check.cpp src/CPUMiner.cpp src/CPUSieve.cpp src/CPUFermat.cpp src/CPUFermatIFMA.cpp)
target_include_directories(cpu-miner-check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${GMP_INCLUDE_DIR}")
target_link_libraries(cpu-miner-check PRIVATE "${GMPXX_LIBRARY}" "${GMP_LIBRARY}" Threads::Threads)
add_test(NAME cpu-miner COMMAND cpu-miner-check)
if(BUILD_TESTING)
    add_executable(core-opencl-check tests/core_opencl_check.cpp)
    target_link_libraries(core-opencl-check PRIVATE waveminer-core)
    add_executable(startup-check tests/startup_check.cpp)
    target_link_libraries(startup-check PRIVATE waveminer-core)
    add_test(NAME startup-numbers COMMAND startup-check)
    add_executable(telemetry-check tests/telemetry_check.cpp)
    target_link_libraries(telemetry-check PRIVATE waveminer-core)
    add_test(NAME telemetry-discards COMMAND telemetry-check)
    add_executable(gpu-settings-check tests/gpu_settings_check.cpp)
    target_link_libraries(gpu-settings-check PRIVATE waveminer-core)
    add_test(NAME gpu-settings COMMAND gpu-settings-check)
    add_executable(gpu-sensors-check tests/gpu_sensors_check.cpp)
    target_link_libraries(gpu-sensors-check PRIVATE waveminer-core)
    add_test(NAME gpu-sensors COMMAND gpu-sensors-check)
    add_executable(gpu-tuning-check tests/gpu_tuning_check.cpp)
    target_link_libraries(gpu-tuning-check PRIVATE waveminer-core)
    add_test(NAME gpu-tuning COMMAND gpu-tuning-check)
    if(NOT WIN32) # On Linux, GPU tuning uses the files of the amdgpu driver. The test simulates /sys
        add_executable(amdgpu-tuning-check tests/amdgpu_tuning_check.cpp)
        target_link_libraries(amdgpu-tuning-check PRIVATE waveminer-core)
        add_test(NAME amdgpu-tuning COMMAND amdgpu-tuning-check)
    endif()
    add_executable(share-replies-check tests/share_replies_check.cpp src/Display.cpp)
    target_include_directories(share-replies-check PRIVATE "${JSON_INCLUDE_DIR}")
    target_link_libraries(share-replies-check PRIVATE waveminer-core CURL::libcurl)
    add_test(NAME share-replies COMMAND share-replies-check)
    add_executable(dev-fee-check tests/dev_fee_check.cpp src/DevFee.cpp)
    target_include_directories(dev-fee-check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(dev-fee-check PRIVATE CURL::libcurl)
    add_test(NAME dev-fee COMMAND dev-fee-check)
    add_executable(sha256-check tests/sha256_check.cpp)
    target_include_directories(sha256-check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME sha256 COMMAND sha256-check)
    add_executable(solo-coinbase-check tests/solo_coinbase_check.cpp src/Riecoin.cpp src/DevFee.cpp)
    target_link_libraries(solo-coinbase-check PRIVATE waveminer-core CURL::libcurl)
    add_test(NAME solo-coinbase COMMAND solo-coinbase-check)
    add_executable(block-golden-check tests/block_golden_check.cpp src/Riecoin.cpp src/DevFee.cpp)
    target_link_libraries(block-golden-check PRIVATE waveminer-core CURL::libcurl)
    add_test(NAME block-golden COMMAND block-golden-check)
    add_executable(offline-clients-check tests/offline_clients_check.cpp src/Benchmark.cpp src/DevFee.cpp src/tools.cpp src/Display.cpp)
    target_include_directories(offline-clients-check PRIVATE "${JSON_INCLUDE_DIR}")
    target_link_libraries(offline-clients-check PRIVATE waveminer-core CURL::libcurl)
    add_test(NAME offline-clients COMMAND offline-clients-check)
    add_executable(settings-check tests/settings_check.cpp src/Settings.cpp src/DevFee.cpp src/tools.cpp src/Display.cpp)
    target_include_directories(settings-check PRIVATE "${JSON_INCLUDE_DIR}")
    target_link_libraries(settings-check PRIVATE waveminer-core CURL::libcurl)
    add_test(NAME settings COMMAND settings-check "${CMAKE_CURRENT_SOURCE_DIR}")
    add_executable(display-check tests/display_check.cpp src/Display.cpp)
    target_link_libraries(display-check PRIVATE waveminer-core)
    add_test(NAME display COMMAND display-check)
    install(TARGETS core-opencl-check RUNTIME DESTINATION .)
endif()
foreach(check arithmetic queues)
    add_executable(${check}-check tests/${check}_check.cpp)
    target_link_libraries(${check}-check PRIVATE waveminer-opencl)
    install(TARGETS ${check}-check RUNTIME DESTINATION .)
endforeach()
if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    # The cache for the binaries of the programs. Starts with the cache are compared with builds from the source, and
    # damaged files are built again. In core-lifecycle-program-cache, the later starts of the miner must use the
    # programs of the first start.
    add_test(NAME program-cache COMMAND program-cache-check --allow-cpu --folder program-cache-fips29)
    # If several engines start at the same time, each program key is built only once. Four engines on one device share
    # one build. Two PoCL devices have different keys, so each device builds its own program.
    add_test(NAME program-cache-together COMMAND program-cache-check --allow-cpu --folder program-cache-together --together 4)
    add_test(NAME program-cache-two-devices COMMAND program-cache-check --allow-cpu --folder program-cache-two-devices --together 2 --spread)
    # The programs for the next smaller and larger widths are built once in advance, and then loaded at these widths.
    add_test(NAME program-cache-ahead COMMAND program-cache-check --allow-cpu --folder program-cache-ahead --ahead)
    # The same test at the width where Auto changes to 2 lanes (1795 bits)
    add_test(NAME program-cache-ahead-lanes COMMAND program-cache-check --allow-cpu --folder program-cache-ahead-lanes --ahead-lanes)
    add_test(NAME core-lifecycle-program-cache COMMAND core-opencl-check --program-cache program-cache-lifecycle)
    # Tests the program binaries of opencl-bench, which use the cache. The first test saves the program for 1153 bits,
    # and the second test runs it from this file. The third test uses a file that is not a program, so it must fail.
    set(fips29_1153 --allow-cpu --diagnostic --bits 1153 --slice-bits 128
        --count 64 --chunk 64 --density dense --repeats 1 --max-launch-ms 0)
    add_test(NAME program-binary-save COMMAND opencl-bench ${fips29_1153} --save-program-binary program-fips29-1153.bin)
    add_test(NAME program-binary-load COMMAND opencl-bench ${fips29_1153} --program-binary program-fips29-1153.bin)
    add_test(NAME program-binary-refused COMMAND opencl-bench ${fips29_1153} --program-binary "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
    set_tests_properties(program-binary-save PROPERTIES FIXTURES_SETUP program-binary)
    set_tests_properties(program-binary-load PROPERTIES FIXTURES_REQUIRED program-binary)
    set_tests_properties(program-binary-refused PROPERTIES PASS_REGULAR_EXPRESSION "was not used")
    add_test(NAME core-sieve-lifecycle COMMAND core-opencl-check --sieve-lifecycle)
    # The sieve on the GPU. The tests use GMP, the consumers of the sieve and the ring of segments. They also compare
    # complete sets of candidates with the reference sieve on the CPU. This includes the limits of slices, windows,
    # epochs and tiles, and overflows.
    add_test(NAME sieve-exact COMMAND sieve-check --allow-cpu --suite exact)
    add_test(NAME sieve-integration COMMAND sieve-check --allow-cpu --suite integration)
    add_test(NAME sieve-ring COMMAND sieve-ring-check --allow-cpu)
    add_test(NAME sieve-selected-geometry COMMAND sieve-check --allow-cpu --suite selected --bits 65 --batch-size 7 --pipeline-depth 3 --pool-capacity 28 --pool-target-fill 7 --segment-bits 5 --sieve-window-segments 3)
    add_test(NAME sieve-segment24 COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 40000000 --factor-count 58720263 --segment-bits 24 --sieve-window-segments 2)
    add_test(NAME sieve-tiles COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 75000000 --factor-count 2000000 --segment-bits 20 --sieve-window-segments 3 --factor-origin 12345678901)
    add_test(NAME sieve-segment5 COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 200000 --factor-count 100003 --segment-bits 5 --sieve-window-segments 3 --sieve-epoch-segments 7
        --factor-origin 4294967329 --sieve-slice-prime-limit 31)
    add_test(NAME sieve-overflow COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 2000000 --factor-count 3000000 --segment-bits 18 --sieve-window-segments 2 --sieve-bucket-capacity 1000 --queue-capacity 1)
    add_test(NAME sieve-slice16 COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 3000000 --factor-count 3000017 --segment-bits 20 --sieve-window-segments 2 --sieve-slice-bits 16
        --sieve-far-rounds 1)
    # Slice primes larger than a slice. Each of them has at most one hit for each member in a slice.
    add_test(NAME sieve-slice-primes COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 3000000 --factor-count 2700000 --segment-bits 18 --sieve-window-segments 1 --factor-origin 4294967329
        --sieve-slice-bits 12 --sieve-slice-prime-limit 200000 --sieve-far-prime-limit 1000000 --sieve-far-rounds 3)
    add_test(NAME sieve-slice-primes-exact COMMAND sieve-check --allow-cpu --suite exact
        --sieve-slice-prime-limit 300)
    # The far primes. Each epoch has several far passes, and the last pass is not complete. The far primes have
    # several hits in each pass, and each work-group of the fill processes three batches of primes.
    add_test(NAME sieve-far COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 3000000 --factor-count 2700000 --segment-bits 18 --sieve-window-segments 1 --factor-origin 4294967329
        --sieve-slice-prime-limit 50000 --sieve-far-prime-limit 100000 --sieve-far-rounds 3 --sieve-far-batches 3)
    # The fill of the far primes above 10^6 collects its hits in local memory. PoCL has sufficient local memory for a
    # large value. Each epoch has several far passes.
    add_test(NAME sieve-far-stage COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 3000000 --factor-count 2700000 --segment-bits 18 --sieve-window-segments 1 --factor-origin 4294967329
        --sieve-slice-prime-limit 50000 --sieve-far-prime-limit 1000000 --sieve-far-rounds 3 --sieve-far-stage 65536)
    # The complete prime table is on the GPU, and the test changes the primorial. The first test uses two tiles. In
    # the second test, some primes of the primorial are above the limits for small and far primes. The plan must not
    # include these primes in its sums.
    add_test(NAME sieve-retune COMMAND sieve-check --allow-cpu --suite retune
        --prime-table-limit 75000000 --factor-count 2000000 --segment-bits 20 --sieve-window-segments 3 --factor-origin 12345678901)
    add_test(NAME sieve-retune-cuts COMMAND sieve-check --allow-cpu --suite retune
        --prime-table-limit 3000000 --factor-count 2700000 --segment-bits 18 --sieve-window-segments 1 --factor-origin 4294967329
        --sieve-slice-prime-limit 31 --sieve-far-prime-limit 400 --sieve-far-rounds 3)
    add_test(NAME sieve-epochs COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 2000000 --factor-count 3000000 --segment-bits 16 --sieve-window-segments 1 --sieve-bucket-capacity 3 --sieve-epoch-segments 5)
    # Slice primes larger than a slice, with several epochs, several far rounds and far hits in local memory
    add_test(NAME sieve-far-epochs COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 3000000 --factor-count 2700000 --segment-bits 18 --sieve-window-segments 1 --factor-origin 4294967329
        --sieve-slice-bits 12 --sieve-slice-prime-limit 20000 --sieve-far-prime-limit 1000000 --sieve-far-rounds 3 --sieve-far-stage 4096
        --sieve-epoch-segments 3)
    # Split fills. The fills first store the near and far hits in coarse buckets of several slices. They collect the
    # far hits in rows in local memory. Then bucket_split sorts the hits into the buckets of the slices.
    add_test(NAME sieve-split COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 3000000 --factor-count 2700000 --segment-bits 18 --sieve-window-segments 1 --factor-origin 4294967329
        --sieve-slice-prime-limit 2000 --sieve-slice-bits 12 --sieve-far-prime-limit 1000000 --sieve-far-rounds 3 --sieve-far-stage 4096
        --sieve-near-split 8 --sieve-far-split 32)
    add_test(NAME sieve-split-exact COMMAND sieve-check --allow-cpu --suite exact
        --sieve-near-split 4 --sieve-far-split 8)
    # Overflows of coarse buckets, first only with near primes and then only with far primes. Each coarse bucket
    # covers several segments. If it overflows, all its slice buckets must report an overflow, also in segments whose
    # own buckets have fewer hits.
    add_test(NAME sieve-split-overflow COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 2000000 --factor-count 3000000 --segment-bits 13 --sieve-slice-bits 12 --sieve-window-segments 8
        --sieve-bucket-capacity 300 --sieve-far-rounds 1 --sieve-near-split 8)
    add_test(NAME sieve-split-far-overflow COMMAND sieve-check --allow-cpu --suite production
        --prime-table-limit 2000000 --factor-count 3000000 --segment-bits 13 --sieve-slice-bits 12 --sieve-window-segments 8
        --sieve-bucket-capacity 300 --sieve-slice-prime-limit 4096 --sieve-far-prime-limit 4096 --sieve-far-rounds 3 --sieve-far-split 16)
    # The dead-word map (--sieve-dead-cut). A dead word is a group of 32 positions in which no candidate survives the
    # primes up to a limit. This is the limit of the slice primes or of the far primes. The fills ignore their hits on
    # these words, and the sets of candidates must stay exact. With a map that marks all words as dead, the sets must
    # change.
    # The tests cover near fills and far fills that visit each prime twice, far fills that collect the hits in rows,
    # and split fills. In one test, the limit of the far primes is the size of a far pass. Each far prime then has at
    # most one hit for each member in a pass. The last test measures several sets of options, which must find the same
    # number of candidates.
    set(dead --allow-cpu --suite production --prime-table-limit 3000000 --factor-count 2700000 --segment-bits 18
        --sieve-window-segments 1 --factor-origin 4294967329)
    add_test(NAME sieve-dead-far COMMAND sieve-check ${dead} --sieve-slice-prime-limit 50000 --sieve-far-prime-limit 100000
        --sieve-far-rounds 3 --sieve-far-batches 3 --sieve-dead-cut 100000)
    add_test(NAME sieve-dead-near COMMAND sieve-check ${dead} --sieve-slice-prime-limit 50000 --sieve-far-prime-limit 100000
        --sieve-far-rounds 3 --sieve-dead-cut 50000)
    add_test(NAME sieve-dead-single COMMAND sieve-check --allow-cpu --suite production --prime-table-limit 20000000
        --factor-count 1000003 --segment-bits 16 --sieve-window-segments 1 --sieve-slice-bits 12 --sieve-slice-prime-limit 2000
        --sieve-far-prime-limit 131072 --sieve-far-rounds 2 --sieve-dead-cut 131072)
    add_test(NAME sieve-dead-direct COMMAND sieve-check ${dead} --sieve-slice-prime-limit 50000 --sieve-far-prime-limit 100000
        --sieve-far-rounds 3 --sieve-far-stage 1 --sieve-dead-cut 100000)
    add_test(NAME sieve-dead-split COMMAND sieve-check ${dead} --sieve-slice-prime-limit 2000 --sieve-slice-bits 12
        --sieve-far-prime-limit 1000000 --sieve-far-rounds 3 --sieve-far-stage 4096 --sieve-near-split 8 --sieve-far-split 32
        --sieve-dead-cut 1000000)
    add_test(NAME sieve-dead-sets COMMAND sieve-check ${dead} --sieve-only --sieve-slice-prime-limit 50000
        --sieve-far-prime-limit 100000 --sieve-far-rounds 3
        --then --sieve-dead-cut 100000 --then --sieve-far-split 2 --then --sieve-dead-cut 50000)
    # OpenCLSieveDeadWords. The GPU creates the map from the slice primes for each far pass, or for each round if
    # there are no far primes. The sets of candidates must be exact, and the map of the last pass must be equal to the
    # map from the host.
    # The tests cover far fills with rows, a sieve without far primes, and the default limit of the slice primes. They
    # also cover split fills with several epochs, the big-prime sieve, and overflows.
    add_test(NAME sieve-dead-words-far COMMAND sieve-check ${dead} --sieve-slice-prime-limit 50000 --sieve-far-prime-limit 100000
        --sieve-far-rounds 3 --sieve-dead-words Yes)
    add_test(NAME sieve-dead-words-near COMMAND sieve-check ${dead} --sieve-slice-prime-limit 50000 --sieve-far-rounds 1
        --sieve-dead-words Yes)
    add_test(NAME sieve-dead-words-slices COMMAND sieve-check ${dead} --sieve-far-rounds 3 --sieve-dead-words Yes)
    add_test(NAME sieve-dead-words-split COMMAND sieve-check ${dead} --sieve-slice-prime-limit 50000 --sieve-slice-bits 12
        --sieve-far-prime-limit 1000000 --sieve-far-rounds 3 --sieve-far-stage 4096 --sieve-near-split 8 --sieve-far-split 32
        --sieve-epoch-segments 3 --sieve-dead-words Yes)
    add_test(NAME sieve-dead-words-deep COMMAND sieve-check ${dead} --sieve-deep-prime-limit 1000000 --sieve-deep-chunk 64
        --sieve-slice-prime-limit 50000 --sieve-far-prime-limit 100000 --sieve-far-rounds 3 --sieve-dead-words Yes)
    add_test(NAME sieve-dead-words-overflow COMMAND sieve-check ${dead} --sieve-slice-prime-limit 50000 --sieve-far-prime-limit 100000
        --sieve-far-rounds 3 --sieve-bucket-capacity 3000 --queue-capacity 1 --sieve-dead-words Yes)
    # The big-prime sieve with the primes of the table above 10^6. Its entries are in chunks of 64, and its rings have
    # buckets of 2^18 positions, three for each far pass.
    # The other tests cover split fills with the hits of the big primes in the coarse buckets. They also cover a sieve
    # without far primes, buckets of 2^16 positions with several epochs, and overflows, after which the passes are
    # calculated again. In one test, a work-group always writes entries to the spill list if their chunk belongs to a
    # different work-group. The exact suite uses big primes in (4096, 8191], also with this spill test and split
    # fills.
    set(deep --allow-cpu --suite production --prime-table-limit 3000000 --factor-count 2700000
        --segment-bits 18 --sieve-window-segments 1 --factor-origin 4294967329 --sieve-deep-prime-limit 1000000 --sieve-deep-chunk 64)
    add_test(NAME sieve-deep COMMAND sieve-check ${deep} --sieve-slice-prime-limit 50000 --sieve-far-prime-limit 100000
        --sieve-far-rounds 3)
    add_test(NAME sieve-deep-split COMMAND sieve-check ${deep} --sieve-slice-prime-limit 2000 --sieve-slice-bits 12
        --sieve-far-prime-limit 100000 --sieve-far-rounds 3 --sieve-far-stage 4096 --sieve-near-split 8 --sieve-far-split 32)
    add_test(NAME sieve-deep-near COMMAND sieve-check ${deep} --sieve-slice-prime-limit 50000 --sieve-far-rounds 1)
    add_test(NAME sieve-deep-epochs COMMAND sieve-check ${deep} --sieve-slice-bits 12 --sieve-slice-prime-limit 2000
        --sieve-far-prime-limit 100000 --sieve-far-rounds 3 --sieve-epoch-segments 3 --sieve-deep-bucket-bits 16)
    add_test(NAME sieve-deep-overflow COMMAND sieve-check ${deep} --sieve-bucket-capacity 3000 --queue-capacity 1
        --sieve-far-rounds 3)
    add_test(NAME sieve-deep-spill COMMAND sieve-check ${deep} --sieve-far-rounds 3 --sieve-deep-chunk 16 --sieve-deep-stage 64
        --sieve-deep-spill-test Yes)
    # Consecutive reservations with the big-prime sieve. The sieve of the next reservation runs during the present
    # reservation (OpenCLReservationOverlap). In the second test, each segment has an overflow and is sieved again,
    # also at the change to the next reservation.
    set(overlap ${deep} --suite overlap --bits 256 --sieve-far-rounds 3)
    add_test(NAME sieve-overlap COMMAND sieve-check ${overlap})
    add_test(NAME sieve-overlap-overflow COMMAND sieve-check ${overlap} --sieve-bucket-capacity 3000 --queue-capacity 1)
    set(deep_exact --allow-cpu --suite exact --sieve-deep-prime-limit 4096 --sieve-deep-table-limit 8191 --sieve-deep-chunk 16)
    add_test(NAME sieve-deep-exact COMMAND sieve-check ${deep_exact})
    add_test(NAME sieve-deep-exact-spill COMMAND sieve-check ${deep_exact} --sieve-deep-spill-test Yes
        --sieve-near-split 4 --sieve-far-split 8)
    # The big-prime sieve with the complete prime table on the GPU and three different primorials. The first test uses
    # the primes of the table above 1.5 * 10^6.
    # The other tests also use generated primes above the table (octaves 32 and 33). These primes are around 2^33 and
    # at the end of the range up to 2^34. GMP removes the hits of these primes from the reference. There are two far
    # passes of 2^25 positions. The rings for octave 33 then have 514 slots, which fit in 32 KiB of local memory.
    set(deep_retune --allow-cpu --suite retune --prime-table-limit 3000000 --factor-origin 4294967329
        --sieve-deep-prime-limit 1500000)
    add_test(NAME sieve-deep-retune COMMAND sieve-check ${deep_retune} --factor-count 2700000 --segment-bits 18
        --sieve-window-segments 1 --sieve-slice-prime-limit 31 --sieve-far-prime-limit 400 --sieve-far-rounds 3 --sieve-deep-chunk 256)
    set(deep_generated ${deep_retune} --factor-count 67108864 --segment-bits 23 --sieve-window-segments 2 --sieve-far-rounds 2
        --sieve-far-prime-limit 1000000 --sieve-deep-chunk 1024)
    add_test(NAME sieve-deep-generated COMMAND sieve-check ${deep_generated}
        --sieve-deep-generate-from 8581545984 --sieve-deep-table-limit 8598323200)
    add_test(NAME sieve-deep-generated-top COMMAND sieve-check ${deep_generated}
        --sieve-deep-generate-from 17163091968 --sieve-deep-table-limit 17179869183)
    # The same primes from the sieve on the host that several GPUs share. It calculates complete blocks around these
    # primes.
    add_test(NAME sieve-deep-generated-shared COMMAND sieve-check ${deep_generated}
        --sieve-deep-generate-from 8581545984 --sieve-deep-table-limit 8598323200 --shared-deep-sieve Yes)
    add_test(NAME sieve-deep-generated-top-shared COMMAND sieve-check ${deep_generated}
        --sieve-deep-generate-from 17163091968 --sieve-deep-table-limit 17179869183 --shared-deep-sieve Yes)
    # These tests include OpenCL.cpp to replace functions of its library loader. The other OpenCL sources are compiled
    # without changes.
    set(opencl_sources src/OpenCLDeepTable.cpp src/OpenCLSieve.cpp src/OpenCLPools.cpp)
    add_executable(resource-failure-check tests/resource_failure_check.cpp ${opencl_sources})
    target_include_directories(resource-failure-check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${GMP_INCLUDE_DIR}" "${OPENCL_INCLUDE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(resource-failure-check PRIVATE "${GMPXX_LIBRARY}" "${GMP_LIBRARY}" Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME resource-failures COMMAND resource-failure-check)
    # The miner (Core.cpp) uses the copy of OpenCL.cpp in the test, with the replaced functions.
    add_executable(data-error-check tests/data_error_check.cpp ${miner_sources} ${opencl_sources})
    target_compile_definitions(data-error-check PRIVATE WAVEMINER_ENABLE_OPENCL)
    target_include_directories(data-error-check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${GMP_INCLUDE_DIR}" "${OPENCL_INCLUDE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(data-error-check PRIVATE "${GMPXX_LIBRARY}" "${GMP_LIBRARY}" Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME data-errors COMMAND data-error-check)
    # One of two GPUs fails (data errors, allocation, launch) while the other GPU continues to mine.
    add_executable(gpu-faults-check tests/gpu_faults_check.cpp ${miner_sources} ${opencl_sources})
    target_compile_definitions(gpu-faults-check PRIVATE WAVEMINER_ENABLE_OPENCL)
    target_include_directories(gpu-faults-check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${GMP_INCLUDE_DIR}" "${OPENCL_INCLUDE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(gpu-faults-check PRIVATE "${GMPXX_LIBRARY}" "${GMP_LIBRARY}" Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME gpu-faults COMMAND gpu-faults-check)
    find_program(WAVEMINER_KERNEL_CLANG NAMES clang-18 clang)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    add_test(NAME core-reservation-config COMMAND core-opencl-check --configuration-only)
    add_test(NAME pipeline-limits COMMAND limits-check --allow-cpu)
    add_test(NAME completion-races COMMAND completion-check)
    # The survivor pools with 1 and 2 queues, and then with an age limit of 0 for the pools from the third member on
    foreach(depth 1 2)
        add_test(NAME pools-depth-${depth} COMMAND pools-check --allow-cpu --batch-size 65 --pipeline-depth ${depth})
        add_test(NAME pools-depth-${depth}-late-age-0 COMMAND pools-check --allow-cpu --batch-size 65 --pipeline-depth ${depth}
            --pool-late-age-ms 0)
    endforeach()
    if(WAVEMINER_KERNEL_CLANG AND Python3_Interpreter_FOUND)
        add_test(NAME opencl-kernel-linkage COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check-opencl-linkage.py" --clang "${WAVEMINER_KERNEL_CLANG}"
            --output-dir "${CMAKE_CURRENT_BINARY_DIR}/kernel-linkage")
    endif()
    add_test(NAME cpu-sieve-reference COMMAND core-opencl-check --cpu-only)
    add_test(NAME cpu-sieve-overflow-regression COMMAND waveMiner "${CMAKE_CURRENT_SOURCE_DIR}/tests/sieve-smoke.conf")
    # The API with real connections: pages, commands, access, and requests that are invalid, large or slow, or whose
    # reply the client never reads
    add_executable(api-check tests/api_check.cpp src/API.cpp src/HTTPServer.cpp src/GPUs.cpp src/Settings.cpp src/Pools.cpp src/Stratum.cpp src/Solo.cpp src/Connection.cpp src/Riecoin.cpp src/DevFee.cpp src/tools.cpp src/Display.cpp)
    target_include_directories(api-check PRIVATE "${JSON_INCLUDE_DIR}")
    target_link_libraries(api-check PRIVATE waveminer-core CURL::libcurl)
    foreach(part networks pages commands access requests stuck)
        add_test(NAME api-${part} COMMAND api-check ${part})
    endforeach()
    # The dev fee in pool mode. waveMiner mines on the CPU with two local test pools, one for the user and one for the
    # dev fee.
    add_executable(dev-fee-pool-check tests/dev_fee_pool_check.cpp)
    target_include_directories(dev-fee-pool-check PRIVATE "${JSON_INCLUDE_DIR}")
    foreach(scenario stretch unreachable silent lost off userlost)
        add_test(NAME dev-fee-pool-${scenario} COMMAND dev-fee-pool-check $<TARGET_FILE:waveMiner> ${scenario})
    endforeach()
    # The clients for pools and nodes. waveMiner mines on the CPU with local test pools, which verify each share
    # independently, and with Riecoin Core nodes in regtest mode. Without riecoind, the solo scenarios are skipped.
    find_program(WAVEMINER_RIECOIND riecoind DOC "Riecoin Core's riecoind, for the solo tests in regtest mode")
    if(Python3_Interpreter_FOUND)
        foreach(scenario pool-shares pool-split pool-long-line pool-reconnect pool-tls pool-tls-refused pool-tls-pinned pool-tls-wrong-pin
                pool-tls-unchecked pool-restart pool-failover pool-failback pool-login-refused pool-login-closed pool-silent-failover pool-all-down solo-regtest
                solo-two-nodes solo-node-failover solo-unanswered solo-wrong-network pool-solo-fallback)
            add_test(NAME clients-${scenario} COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/clients_check.py"
                $<TARGET_FILE:waveMiner> ${scenario} "${WAVEMINER_RIECOIND}")
            set_tests_properties(clients-${scenario} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
        foreach(scenario pools gpus solo solo-quiet off)
            add_test(NAME api-miner-${scenario} COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/api_miner_check.py"
                $<TARGET_FILE:waveMiner> ${scenario} "${WAVEMINER_RIECOIND}")
            set_tests_properties(api-miner-${scenario} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
    endif()
    add_executable(gpus-check tests/gpus_check.cpp src/GPUs.cpp src/DevFee.cpp src/tools.cpp src/Display.cpp)
    target_link_libraries(gpus-check PRIVATE waveminer-core CURL::libcurl)
    add_test(NAME gpus-changed COMMAND gpus-check)
    # waveMiner from its start to its exit code: errors at the start, the Benchmark and Search modes, retunes, and Ctrl+C
    if(Python3_Interpreter_FOUND)
        foreach(scenario start benchmark gpus search retune signals)
            add_test(NAME mining-${scenario} COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/mining_check.py"
                $<TARGET_FILE:waveMiner> ${scenario})
        endforeach()
    endif()
    add_test(NAME opencl-arithmetic COMMAND opencl-check --allow-cpu)
    add_test(NAME core-lifecycle-local-128 COMMAND core-opencl-check --local-size 128)
    add_test(NAME core-lifecycle-batch-8192 COMMAND core-opencl-check --local-size 32 --batch-size 8192 --pipeline-depth 2)
    add_test(NAME opencl-large-residues COMMAND opencl-bench --allow-cpu --diagnostic --bits 33 --count 16383 --chunk 16384
        --slice-bits 64 --density all --local-size 32 --repeats 1)
    add_test(NAME queues-independent COMMAND queues-check --allow-cpu)
    # The product-scanning arithmetic. It is plain OpenCL C, so these tests run the same code as the GPU.
    foreach(bits 1153 1156 1157 1184 1185 1186 1214 1216 1533 1794 1795 4096)
        add_test(NAME arithmetic-Fips29-residues-${bits} COMMAND opencl-bench --allow-cpu --diagnostic
            --bits ${bits} --slice-bits 128 --count 256 --chunk 256 --density dense --repeats 1 --max-launch-ms 0)
    endforeach()
    add_test(NAME arithmetic-Fips29-prp-waves COMMAND opencl-bench --allow-cpu --diagnostic
        --prp-waves 7 --bits 1153 --slice-bits 128 --count 256 --chunk 256 --density dense --repeats 1 --max-launch-ms 0)
    add_test(NAME arithmetic-Fips29-padded COMMAND opencl-bench --allow-cpu --diagnostic
        --bits 1153 --limbs 38 --slice-bits 128 --count 256 --chunk 256 --density all --local-size 32 --repeats 1 --max-launch-ms 0)
    add_test(NAME arithmetic-packed COMMAND arithmetic-check --allow-cpu)
    # The Fermat test with several lanes (lanes.cl). On PoCL, one work-item calculates all lanes of a candidate in
    # order.
    foreach(lanes 2 4 8)
        add_test(NAME arithmetic-lanes-${lanes} COMMAND arithmetic-check --allow-cpu --lanes ${lanes})
    endforeach()
    add_test(NAME arithmetic-lanes-auto COMMAND arithmetic-check --allow-cpu --auto-lanes)
    add_test(NAME arithmetic-lanes-diagnostic COMMAND opencl-bench --allow-cpu --diagnostic --bits 1792 --lanes 4 --lanes-reuse 2
        --slice-bits 128 --count 64 --chunk 64 --density all --repeats 1 --max-launch-ms 0)
    add_test(NAME pools-lanes COMMAND pools-check --allow-cpu --batch-size 65 --prp-lanes 2 --prp-lanes-from 1)
    add_test(NAME pools-lanes-2048 COMMAND pools-check --allow-cpu --batch-size 65 --bits 2048 --prp-lanes 2 --prp-lanes-from 1533)
    add_test(NAME core-lifecycle-lanes COMMAND core-opencl-check --prp-lanes-from 1 --bits 1152 --timeout-seconds 300)
    add_test(NAME core-lifecycle COMMAND core-opencl-check --timeout-seconds 300)
    add_test(NAME core-lifecycle-overlap COMMAND core-opencl-check --overlap --timeout-seconds 300)
    # Two GPUs that mine together. Two PoCL devices share the reservations of each fixture.
    add_test(NAME core-lifecycle-two-gpus COMMAND core-opencl-check --gpus 2 --timeout-seconds 300)
    add_test(NAME core-sieve-lifecycle-two-gpus COMMAND core-opencl-check --sieve-lifecycle --gpus 2)
    # The same with a prime table of a different depth for each GPU (PrimeTableLimit as a list)
    add_test(NAME core-mixed-depths COMMAND core-opencl-check --mixed-depths)
    add_test(NAME core-memory-estimate COMMAND core-opencl-check --memory)
    get_property(all_tests DIRECTORY PROPERTY TESTS)
    set_tests_properties(${all_tests} PROPERTIES TIMEOUT 600
        ENVIRONMENT "POCL_MAX_PTHREAD_COUNT=${WAVEMINER_POCL_THREADS};POCL_WORK_GROUP_METHOD=cbs;POCL_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/pocl-cache")
    set_tests_properties(opencl-arithmetic PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
        ENVIRONMENT "POCL_MAX_PTHREAD_COUNT=${WAVEMINER_POCL_THREADS};POCL_WORK_GROUP_METHOD=cbs;POCL_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/pocl-cache")
    # Two GPUs with one PoCL thread, for the same reason as mining-gpus
    set_tests_properties(gpus-changed PROPERTIES
        ENVIRONMENT "WAVEMINER_TEST_CPU_DEVICES=1;POCL_MAX_PTHREAD_COUNT=1;POCL_WORK_GROUP_METHOD=cbs;POCL_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/pocl-cache;POCL_DEVICES=cpu cpu")
    set_tests_properties(gpu-faults PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(core-lifecycle-two-gpus core-sieve-lifecycle-two-gpus core-mixed-depths gpu-faults PROPERTIES
        ENVIRONMENT "POCL_MAX_PTHREAD_COUNT=${WAVEMINER_POCL_THREADS};POCL_WORK_GROUP_METHOD=cbs;POCL_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/pocl-cache;POCL_DEVICES=cpu cpu")
    # Only one PoCL thread, because PoCL 5 sometimes aborts this test with more threads (refer to
    # WAVEMINER_POCL_THREADS).
    set_tests_properties(mining-gpus PROPERTIES
        ENVIRONMENT "POCL_MAX_PTHREAD_COUNT=1;POCL_WORK_GROUP_METHOD=cbs;POCL_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/pocl-cache;POCL_DEVICES=cpu cpu")
    # Without the kernel cache of PoCL, a build takes seconds. Thus, all engines start during the first build.
    set_tests_properties(program-cache-together PROPERTIES
        ENVIRONMENT "POCL_MAX_PTHREAD_COUNT=${WAVEMINER_POCL_THREADS};POCL_WORK_GROUP_METHOD=cbs;POCL_KERNEL_CACHE=0")
    set_tests_properties(program-cache-two-devices PROPERTIES SKIP_RETURN_CODE 77
        ENVIRONMENT "POCL_MAX_PTHREAD_COUNT=${WAVEMINER_POCL_THREADS};POCL_WORK_GROUP_METHOD=cbs;POCL_KERNEL_CACHE=0;POCL_DEVICES=cpu cpu")
    # Each lifecycle test starts about eight miners. On an RX 5700 XT (driver 3652), each start builds the programs in
    # about one minute, so 600 s are not sufficient.
    set(lifecycle_tests ${all_tests})
    list(FILTER lifecycle_tests INCLUDE REGEX "lifecycle")
    set_tests_properties(${lifecycle_tests} PROPERTIES TIMEOUT 1800)
endif()
install(TARGETS waveMiner opencl-check opencl-bench RUNTIME DESTINATION .)
install(TARGETS sieve-check sieve-ring-check RUNTIME DESTINATION .)
install(FILES LICENSE COPYRIGHT DESTINATION .)
install(DIRECTORY examples DESTINATION .)
