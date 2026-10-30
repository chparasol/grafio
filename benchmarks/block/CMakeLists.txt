project (libnvm-benchmarks)

set (THREADS_PREFER_PTHREAD_FLAG ON)
find_package (Threads REQUIRED)




make_benchmark (block-benchmark-module block-bench "main.cu;")

make_benchmark_choice (block-benchmark block-benchmark-smartio block-benchmark-module)
