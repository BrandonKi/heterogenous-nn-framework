cmake_minimum_required(VERSION 3.15)
project(ml_proj LANGUAGES C CXX)

if(Python_EXECUTABLE)
  set(Python3_EXECUTABLE "${Python_EXECUTABLE}" CACHE FILEPATH "" FORCE)
endif()
find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
set(Python_EXECUTABLE "${Python3_EXECUTABLE}" CACHE FILEPATH "Python for pybind11 nn module" FORCE)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ML_PROJ_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(ML_PROJ_INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/interface")
set(ML_PROJ_INTERFACE_INCLUDE "${ML_PROJ_INTERFACE}/include")

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  set(_ML_PROJ_OPENMP_LIB OpenMP::OpenMP_CXX)
endif()

option(ML_PROJ_ENABLE_CUDA "Use CUDA for large 2D matmul (see tensor.h; requires NVIDIA toolkit)" ON)

if(ML_PROJ_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "61" CACHE STRING "CUDA arch (default sm_61 for lab Pascal 6.1); e.g. 75;86")
  endif()
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND EXISTS "/usr/bin/g++")
    set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/g++" CACHE FILEPATH "Host compiler for nvcc (compile.sh -ccbin)")
  endif()
endif()

if(ML_PROJ_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
endif()

if(ML_PROJ_ENABLE_CUDA)
  add_library(ml_nn STATIC src/autograd.cpp src/mlp2_model.cpp src/npu_compiler.cpp src/kernels.cu)
else()
  add_library(ml_nn STATIC src/autograd.cpp src/mlp2_model.cpp src/npu_compiler.cpp)
endif()
set_property(TARGET ml_nn PROPERTY POSITION_INDEPENDENT_CODE ON)
target_include_directories(
  ml_nn PUBLIC $<BUILD_INTERFACE:${ML_PROJ_SRC}> $<BUILD_INTERFACE:${ML_PROJ_INTERFACE_INCLUDE}>)
if(ML_PROJ_ENABLE_CUDA)
  target_link_libraries(ml_nn PUBLIC CUDA::cudart)
  target_compile_options(ml_nn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
  target_compile_definitions(ml_nn PRIVATE DISABLE_DEBUG_PRINT)
  message(
    STATUS
      "ml_proj: CUDA matmul enabled (src/kernels.cu; arch=${CMAKE_CUDA_ARCHITECTURES}; host=${CMAKE_CUDA_HOST_COMPILER})")
else()
  target_compile_definitions(ml_nn PUBLIC CPU)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(ml_nn PUBLIC ${_ML_PROJ_OPENMP_LIB})
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pybind11/CMakeLists.txt")
  add_subdirectory(pybind11)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../pybind11/CMakeLists.txt")
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../pybind11" "${CMAKE_BINARY_DIR}/pybind11-build")
else()
  include(FetchContent)
  FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.13.6)
  FetchContent_MakeAvailable(pybind11)
endif()

pybind11_add_module(nn interface/nn.cpp)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)"
  RESULT_VARIABLE _ml_proj_nn_py_ok
  OUTPUT_QUIET ERROR_QUIET)
if(NOT _ml_proj_nn_py_ok EQUAL 0)
  message(FATAL_ERROR
    "The Python picked for the `nn` module must be 3.8 or newer.\n"
    "  Python_EXECUTABLE is: ${Python_EXECUTABLE}\n"
    "Pass -DPython_EXECUTABLE=... to CMake to select the interpreter that will import `nn`.")
endif()

execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import sysconfig; p=sysconfig.get_path('platinclude'); print(p or '', end='')"
  OUTPUT_VARIABLE _ml_proj_py_platinclude
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _ml_proj_plat_rc)
if(_ml_proj_plat_rc EQUAL 0 AND _ml_proj_py_platinclude AND NOT EXISTS "${_ml_proj_py_platinclude}/pyconfig.h")
  message(FATAL_ERROR
    "Python arch-specific headers are missing at '${_ml_proj_py_platinclude}' (no pyconfig.h). "
    "Install the matching python dev package, e.g. on Debian/Ubuntu: sudo apt install python3-dev")
endif()
if(_ml_proj_plat_rc EQUAL 0 AND _ml_proj_py_platinclude AND EXISTS "${_ml_proj_py_platinclude}/pyconfig.h")
  target_include_directories(nn PRIVATE "${_ml_proj_py_platinclude}")
endif()

if(CMAKE_CXX_COMPILER MATCHES "conda|miniconda|anaconda|mambaforge" AND EXISTS "/usr/include/python3.11/pyconfig.h")
  message(STATUS "ml_proj: -I/usr/include for pybind nn (conda toolchain + distro Python headers)")
  target_compile_options(nn PRIVATE "-I/usr/include")
endif()
target_include_directories(nn PRIVATE ${ML_PROJ_SRC} ${ML_PROJ_INTERFACE_INCLUDE})
target_link_libraries(nn PRIVATE ml_nn)

option(ML_PROJ_INSTALL_PYTHON_MODULE "Install nn into CMAKE_INSTALL_PREFIX (e.g. site-packages)" OFF)
if(SKBUILD OR ML_PROJ_INSTALL_PYTHON_MODULE)
  install(
    TARGETS nn
    LIBRARY DESTINATION .
    RUNTIME DESTINATION .)
endif()

 option(ML_PROJ_BUILD_CPP_EXAMPLE "Build examples/cpp_autograd" ON)
 if(ML_PROJ_BUILD_CPP_EXAMPLE)
   add_executable(cpp_autograd examples/cpp_autograd.cpp)
   target_link_libraries(cpp_autograd PRIVATE ml_nn)
 endif()

 option(ML_PROJ_BUILD_GRAPHTOY_COMPILER_TEST "Build npu_compiler_test (export API smoke)" ON)
 if(ML_PROJ_BUILD_GRAPHTOY_COMPILER_TEST)
   add_executable(npu_compiler_test examples/npu_compiler_test.cpp)
   target_link_libraries(npu_compiler_test PRIVATE ml_nn)
   target_include_directories(npu_compiler_test PRIVATE ${ML_PROJ_INTERFACE_INCLUDE})
 endif()

if(ML_PROJ_ENABLE_CUDA)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/cuda_matmul_At_B_check.cpp")
    add_executable(cuda_matmul_At_B_check examples/cuda_matmul_At_B_check.cpp)
    target_include_directories(cuda_matmul_At_B_check PRIVATE ${ML_PROJ_SRC})
    target_link_libraries(cuda_matmul_At_B_check PRIVATE ml_nn CUDA::cudart)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/cuda_matmul_A_Bt_check.cpp")
    add_executable(cuda_matmul_A_Bt_check examples/cuda_matmul_A_Bt_check.cpp)
    target_include_directories(cuda_matmul_A_Bt_check PRIVATE ${ML_PROJ_SRC})
    target_link_libraries(cuda_matmul_A_Bt_check PRIVATE ml_nn CUDA::cudart)
  endif()
endif()

option(ML_PROJ_BUILD_MNIST_EXAMPLES "Build mnist_cpp and mnist_c" ON)
if(ML_PROJ_BUILD_MNIST_EXAMPLES)
  add_executable(mnist_cpp examples/mnist_cpp.cpp examples/mnist_bin_loader.c)
  target_include_directories(mnist_cpp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples ${ML_PROJ_INTERFACE_INCLUDE})
  set_source_files_properties(examples/mnist_bin_loader.c PROPERTIES LANGUAGE C)
  target_link_libraries(mnist_cpp PRIVATE ml_nn)
endif()

option(ML_PROJ_BUILD_C_API "Build C shared library nn_c" ON)
option(ML_PROJ_BUILD_C_EXAMPLE "Build examples/c_autograd.c" ON)

if(ML_PROJ_BUILD_C_API)
  add_library(nn_c SHARED interface/nn_c_api.cpp)
  target_include_directories(nn_c PUBLIC $<BUILD_INTERFACE:${ML_PROJ_INTERFACE_INCLUDE}>)
  target_include_directories(nn_c PRIVATE ${ML_PROJ_SRC})
  target_link_libraries(nn_c PRIVATE ml_nn)
  target_compile_definitions(nn_c PRIVATE NN_C_BUILDING)
  if(NOT MSVC)
    set_target_properties(nn_c PROPERTIES CXX_VISIBILITY_PRESET hidden)
  endif()

  if(ML_PROJ_BUILD_C_EXAMPLE)
    add_executable(c_autograd examples/c_autograd.c)
    target_include_directories(c_autograd PRIVATE ${ML_PROJ_INTERFACE_INCLUDE})
    target_link_libraries(c_autograd PRIVATE nn_c)
    set_target_properties(c_autograd PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
    if(UNIX AND NOT APPLE)
      set_target_properties(c_autograd PROPERTIES BUILD_RPATH "$ORIGIN")
    endif()
  endif()

  if(ML_PROJ_BUILD_MNIST_EXAMPLES)
    add_executable(mnist_c examples/mnist_c.c examples/mnist_bin_loader.c)
    target_include_directories(mnist_c PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples ${ML_PROJ_INTERFACE_INCLUDE})
    target_link_libraries(mnist_c PRIVATE nn_c)
    if(UNIX)
      target_link_libraries(mnist_c PRIVATE m)
    endif()
    set_target_properties(mnist_c PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
    if(UNIX AND NOT APPLE)
      set_target_properties(mnist_c PROPERTIES BUILD_RPATH "$ORIGIN")
    endif()
  endif()
endif()

option(ML_PROJ_ENABLE_GRAPHTOY "Build third_party/graphtoy + npu_mlp_infer (Boost, C++20)" ON)
if(ML_PROJ_ENABLE_GRAPHTOY)
  set(_ML_PROJ_GRAPHTOY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/graphtoy")
  set(_ML_PROJ_GRAPHTOY_HPP "${_ML_PROJ_GRAPHTOY_DIR}/graphtoy.hpp")
  if(NOT EXISTS "${_ML_PROJ_GRAPHTOY_HPP}")
    if(DEFINED ENV{ML_PROJ_SKIP_GRAPHTOY} AND "$ENV{ML_PROJ_SKIP_GRAPHTOY}" STREQUAL "1")
      message(
        FATAL_ERROR
          "third_party/graphtoy is missing but ML_PROJ_SKIP_GRAPHTOY=1. Clone manually:\n"
          "  git clone https://github.com/esa-tu-darmstadt/graphtoy.git third_party/graphtoy\n"
          "or unset ML_PROJ_SKIP_GRAPHTOY to clone automatically.")
    endif()
    find_program(ML_PROJ_GIT_EXECUTABLE NAMES git)
    if(NOT ML_PROJ_GIT_EXECUTABLE)
      message(FATAL_ERROR "third_party/graphtoy is missing; install git or clone Graphtoy manually.")
    endif()
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
    message(STATUS "ml_proj: cloning Graphtoy into third_party/graphtoy (not found)...")
    execute_process(
      COMMAND ${ML_PROJ_GIT_EXECUTABLE} clone --depth 1 https://github.com/esa-tu-darmstadt/graphtoy.git graphtoy
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
      RESULT_VARIABLE _ml_proj_gt_clone_rc
      ERROR_VARIABLE _ml_proj_gt_clone_err)
    if(NOT _ml_proj_gt_clone_rc EQUAL 0 OR NOT EXISTS "${_ML_PROJ_GRAPHTOY_HPP}")
      message(
        FATAL_ERROR
          "Failed to clone Graphtoy (git exit ${_ml_proj_gt_clone_rc}): ${_ml_proj_gt_clone_err}\n"
          "Clone manually: git clone https://github.com/esa-tu-darmstadt/graphtoy.git third_party/graphtoy")
    endif()
  endif()
  find_package(Boost REQUIRED)
  set(_gt_conda_boost "")
  if(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/include/boost/assert.hpp")
    set(_gt_conda_boost "$ENV{CONDA_PREFIX}/include")
  endif()
  find_path(GRAPHTOY_BOOST_INCLUDE_DIR NAMES boost/assert.hpp PATHS ${_gt_conda_boost} ${Boost_INCLUDE_DIRS}
                                                                 ${Boost_INCLUDE_DIR} /usr/include /usr/local/include)
  if(NOT GRAPHTOY_BOOST_INCLUDE_DIR)
    message(FATAL_ERROR "Graphtoy needs Boost headers (boost/assert.hpp). Set Boost_INCLUDE_DIR or install libboost-dev.")
  endif()
  add_library(graphtoy STATIC third_party/graphtoy/graphtoy.cpp)
  target_include_directories(graphtoy PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/third_party/graphtoy"
                                            "${GRAPHTOY_BOOST_INCLUDE_DIR}")
  target_compile_features(graphtoy PUBLIC cxx_std_20)
  if(TARGET Boost::headers)
    target_link_libraries(graphtoy PUBLIC Boost::headers)
  elseif(TARGET Boost::boost)
    target_link_libraries(graphtoy PUBLIC Boost::boost)
  endif()

  add_executable(npu_mlp_infer examples/npu_mlp_infer.cpp)
  target_include_directories(npu_mlp_infer PRIVATE ${ML_PROJ_INTERFACE_INCLUDE})
  target_compile_features(npu_mlp_infer PRIVATE cxx_std_20)
  target_link_libraries(npu_mlp_infer PRIVATE graphtoy ml_nn)
  if(ML_PROJ_BUILD_GRAPHTOY_COMPILER_TEST)
    add_executable(npu_compiler_e2e_test examples/npu_compiler_e2e_test.cpp)
    target_include_directories(npu_compiler_e2e_test PRIVATE ${ML_PROJ_INTERFACE_INCLUDE})
    target_compile_features(npu_compiler_e2e_test PRIVATE cxx_std_20)
    target_link_libraries(npu_compiler_e2e_test PRIVATE ml_nn)
  endif()
  message(STATUS "ml_proj: Graphtoy + npu_mlp_infer enabled (Boost)")
endif()
