cmake_minimum_required(VERSION 3.10)
project(pa_lvio)

## Build Options

set(CMAKE_CXX_STANDARD 17)
if (CMAKE_BUILD_TYPE STREQUAL Release)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -O3")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -O3")
endif()

## pa_lvio

# lvio Library
add_subdirectory(lvio)

option(PA_LVIO_ROS2_OFFLINE "Build the ROS 2 bag reader without ROS 1 dependencies" OFF)
option(PA_LVIO_ROS2_LIVE "Build the ROS 2 live estimator" OFF)
if(PA_LVIO_ROS2_OFFLINE OR PA_LVIO_ROS2_LIVE)
    find_package(ament_cmake REQUIRED)
    find_package(rclcpp REQUIRED)
    find_package(sensor_msgs REQUIRED)
    find_package(geometry_msgs REQUIRED)
    find_package(nav_msgs REQUIRED)
    find_package(livox_ros_driver2 REQUIRED)
    find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
    find_package(PCL REQUIRED COMPONENTS common)
    find_package(yaml-cpp REQUIRED)
    if(PA_LVIO_ROS2_OFFLINE)
        find_package(rosbag2_cpp REQUIRED)
        add_executable(pa_lvio_ros2_offline ROS2/offline.cc)
        target_include_directories(pa_lvio_ros2_offline PRIVATE lvio ${PCL_INCLUDE_DIRS})
        target_link_libraries(pa_lvio_ros2_offline lvio yaml-cpp ${OpenCV_LIBS} ${PCL_LIBRARIES})
        ament_target_dependencies(pa_lvio_ros2_offline rclcpp rosbag2_cpp sensor_msgs geometry_msgs nav_msgs livox_ros_driver2)
        install(TARGETS pa_lvio_ros2_offline RUNTIME DESTINATION bin)
    endif()
    if(PA_LVIO_ROS2_LIVE)
        add_executable(pa_lvio_ros2_live ROS2/live.cc)
        target_include_directories(pa_lvio_ros2_live PRIVATE lvio ${PCL_INCLUDE_DIRS})
        target_link_libraries(pa_lvio_ros2_live lvio yaml-cpp ${OpenCV_LIBS} ${PCL_LIBRARIES})
        ament_target_dependencies(pa_lvio_ros2_live rclcpp geometry_msgs nav_msgs sensor_msgs livox_ros_driver2)
        install(TARGETS pa_lvio_ros2_live RUNTIME DESTINATION bin)
    endif()
    return()
endif()

## Executable

# ROS interface
find_package(catkin REQUIRED COMPONENTS
    message_generation roscpp std_msgs pcl_conversions livox_ros_driver)
catkin_package(
    LIBRARIES
    CATKIN_DEPENDS roscpp std_msgs pcl_conversions livox_ros_driver)
include_directories(
    ${catkin_INCLUDE_DIRS})

# pa_lvio ROS
include_directories(
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/lvio)
add_executable(${PROJECT_NAME}_ros
    ROS/main.cc
    ROS/fusion.cc
    ROS/visual/visual_drawer_rviz.cc
    ROS/lidar/lidar_converter.cc
    ROS/lidar/lidar_viewer_rviz.cc)

target_link_libraries(${PROJECT_NAME}_ros
    ${catkin_LIBRARIES}
    lvio
    stdc++fs)

# PCL
find_package(PCL REQUIRED)
include_directories(${PCL_INCLUDE_DIRS})
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})
target_link_libraries(${PROJECT_NAME}_ros ${PCL_LIBRARIES})

# abseil
find_package(absl REQUIRED)
target_link_libraries(${PROJECT_NAME}_ros
    absl::strings
    absl::time)
