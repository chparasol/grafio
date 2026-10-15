cmake_minimum_required(VERSION 3.1)

find_library(CUFILE_LIBRARY cufile HINTS /usr/local/cuda/lib64 REQUIRED)
cuda_add_executable(gds-bfs EXCLUDE_FROM_ALL main.cu OPTIONS ${GPU_ARCHS})
target_link_libraries(gds-bfs ${CUDA_LIBRARIES} ${CUFILE_LIBRARY} Threads::Threads)
set_target_properties(gds-bfs PROPERTIES OUTPUT_NAME "gds-bfs")
add_custom_target(gds-bfs-benchmark DEPENDS gds-bfs)
list(APPEND benchmark_targets gds-bfs)
set(benchmark_targets "${benchmark_targets}" PARENT_SCOPE)
