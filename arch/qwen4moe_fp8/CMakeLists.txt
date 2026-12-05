if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(qwen4moe_fp8 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_add_plugin(qwen4moe_fp8 architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/qwen4moe_fp8.cpp)
