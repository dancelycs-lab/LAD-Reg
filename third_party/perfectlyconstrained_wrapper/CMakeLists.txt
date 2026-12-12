cmake_minimum_required(VERSION 3.16)
project(ladreg_perfectlyconstrained_wrapper LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(PC_SOURCE_ROOT "" CACHE PATH "Path to the perfectlyconstrained/libpointmatcher directory")
set(PC_INSTALL_ROOT "" CACHE PATH "Prefix containing libpointmatcher headers and library")
if(NOT PC_SOURCE_ROOT OR NOT PC_INSTALL_ROOT)
  message(FATAL_ERROR "Set PC_SOURCE_ROOT and PC_INSTALL_ROOT")
endif()
find_package(Eigen3 REQUIRED)
add_executable(pair_register pair_register.cpp)
target_include_directories(pair_register PRIVATE
  "${PC_SOURCE_ROOT}"
  "${PC_INSTALL_ROOT}/include")
target_link_directories(pair_register PRIVATE "${PC_INSTALL_ROOT}/lib")
target_link_libraries(pair_register PRIVATE Eigen3::Eigen pointmatcher)
set_target_properties(pair_register PROPERTIES
  BUILD_RPATH "${PC_INSTALL_ROOT}/lib"
  INSTALL_RPATH "${PC_INSTALL_ROOT}/lib")
