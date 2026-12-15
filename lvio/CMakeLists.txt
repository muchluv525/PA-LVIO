cmake_minimum_required(VERSION 3.10)
project(lvio)

# Build LVIO library
include_directories(
    ${PROJECT_SOURCE_DIR})
file(GLOB_RECURSE LVIO_SOURCE
    lvio/lvio.cc
    lvio/optimizer.cc
    stationary/jump_probe.cc
    stationary/condensed_edges.cc
    stationary/diagnostics.cc
    diagnostics/runtime_diagnostics.cc
    diagnostics/backend_codec.cc
    diagnostics/backend_snapshot.cc
    diagnostics/backend_msc.cc
    diagnostics/backend_review.cc
    initial/alignment.cc
    initial/lidar_motion.cc
    initial/lidar_scale.cc
    initial/inertial_optimizer.cc
    initial/initialization_evaluator.cc
    initial/joint_initializer.cc
    initial/initial_sfm.cpp
    initial/vio_initializer.cc)
add_library(lvio SHARED
    ${LVIO_SOURCE})

## Subdirectory

# fileio
add_subdirectory(fileio)
target_link_libraries(${PROJECT_NAME} fileio)

# preintegration
add_subdirectory(preintegration)
target_link_libraries(${PROJECT_NAME} preintegration)

# visual
add_subdirectory(visual)
target_link_libraries(${PROJECT_NAME} visual)

# lidar
add_subdirectory(lidar)
target_link_libraries(${PROJECT_NAME} lidar)

# factors
add_subdirectory(factors)
target_link_libraries(${PROJECT_NAME} factors)

# common
add_subdirectory(common)
target_link_libraries(${PROJECT_NAME} common)

## Libraries

find_package(OpenCV REQUIRED)
add_executable(pa_lvio_frame_pair_audit diagnostics/frame_pair_cuda.cc)
target_link_libraries(pa_lvio_frame_pair_audit visual yaml-cpp ${OpenCV_LIBS})

# Eigen3
find_package(Eigen3 REQUIRED)
include_directories(${EIGEN3_INCLUDE_DIR})

# yaml-cpp
find_package(yaml-cpp REQUIRED)
target_link_libraries(${PROJECT_NAME} ${YAML_CPP_LIBRARIES})

# Ceres
find_package(Ceres REQUIRED)
target_link_libraries(${PROJECT_NAME} ${CERES_LIBRARIES})

add_executable(pa_lvio_backend_ablation diagnostics/backend_ablation.cc)
target_link_libraries(pa_lvio_backend_ablation lvio ${CERES_LIBRARIES} ${YAML_CPP_LIBRARIES})

# PCL
find_package(PCL REQUIRED)
include_directories(${PCL_INCLUDE_DIRS})
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})
target_link_libraries(${PROJECT_NAME} ${PCL_LIBRARIES})

# TBB
find_package(TBB REQUIRED)
target_link_libraries(${PROJECT_NAME}
    TBB::tbb)

# abseil
find_package(absl REQUIRED)
target_link_libraries(${PROJECT_NAME}
    absl::strings
    absl::str_format)

add_executable(pa_lvio_condensed_edges_test stationary/condensed_edges_test.cc stationary/condensed_edges.cc)
target_link_libraries(pa_lvio_condensed_edges_test preintegration factors common lidar fileio ${CERES_LIBRARIES})
target_compile_definitions(pa_lvio_condensed_edges_test PRIVATE EIGEN_MALLOC_ALREADY_ALIGNED=1)
target_compile_options(pa_lvio_condensed_edges_test PRIVATE -O1 -fsanitize=address,undefined -fno-omit-frame-pointer)
target_link_options(pa_lvio_condensed_edges_test PRIVATE -fsanitize=address,undefined)
