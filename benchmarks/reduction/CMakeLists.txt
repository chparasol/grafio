project (libnvm-benchmarks)

set (THREADS_PREFER_PTHREAD_FLAG ON)
find_package (Threads REQUIRED)




make_benchmark (reduction-benchmark-module reduction-bench "main.cu;")

make_benchmark_choice (reduction-benchmark reduction-benchmark-smartio reduction-benchmark-module)
