add_executable (page_cache_validation_test page_cache_validation_test.cpp)
target_include_directories (page_cache_validation_test PRIVATE "${PROJECT_SOURCE_DIR}/include")
add_test (NAME page_cache_validation COMMAND page_cache_validation_test)
