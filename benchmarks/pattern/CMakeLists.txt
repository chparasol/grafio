project (libnvm-benchmarks)

set (THREADS_PREFER_PTHREAD_FLAG ON)
find_package (Threads REQUIRED)




make_benchmark (pattern-benchmark-module pattern-bench "main.cu;")

make_benchmark_choice (pattern-benchmark pattern-benchmark-smartio pattern-benchmark-module)
