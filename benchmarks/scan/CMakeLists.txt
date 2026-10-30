project (libnvm-benchmarks)

set (THREADS_PREFER_PTHREAD_FLAG ON)
find_package (Threads REQUIRED)




make_benchmark (scan-benchmark-module scan-bench "main.cu;")

make_benchmark_choice (scan-benchmark scan-benchmark-smartio scan-benchmark-module)
