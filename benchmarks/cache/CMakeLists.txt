project (libnvm-benchmarks)

set (THREADS_PREFER_PTHREAD_FLAG ON)
find_package (Threads REQUIRED)




make_benchmark (cache-benchmark-module cache-bench "main.cu;")

make_benchmark_choice (cache-benchmark cache-benchmark-smartio cache-benchmark-module)
