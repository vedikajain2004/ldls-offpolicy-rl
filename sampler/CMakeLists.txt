set(TARGET llama-rl-sampler)
add_executable(${TARGET} rl_sampler.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama vendor::nlohmann ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
# internal header llama-grammar.h (pinned llama.cpp commit) for the exact grammar-mask cache
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src)
