project (libnvm-benchmarks)

set (THREADS_PREFER_PTHREAD_FLAG ON)
find_package (Threads REQUIRED)




make_benchmark (sssp-benchmark-module sssp-bench "main.cu;")

make_benchmark_choice (sssp-benchmark sssp-benchmark-smartio sssp-benchmark-module)
