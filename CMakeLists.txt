cmake_minimum_required(VERSION 3.15)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/src/suitesparse)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_nbklu NB_STATIC src/_nbklu/main.cc)
target_link_libraries(_nbklu PRIVATE klu)
install(TARGETS _nbklu LIBRARY DESTINATION nbklu)