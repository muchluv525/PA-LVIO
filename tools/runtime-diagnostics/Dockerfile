ARG BASE_IMAGE=pa-lvio:humble-stationary-attitude-r4
FROM ${BASE_IMAGE}
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

COPY CMakeLists.txt package.xml /opt/pa-lvio/source/
COPY ROS2/ /opt/pa-lvio/source/ROS2/
COPY lvio/ /opt/pa-lvio/source/lvio/
RUN source /opt/ros/humble/setup.bash && \
    source /opt/pa-lvio/livox/share/livox_ros_driver2/local_setup.bash && \
    cmake --build /opt/pa-lvio/build --parallel 3 --target pa_lvio_ros2_offline pa_lvio_ros2_live pa_lvio_backend_ablation pa_lvio_frame_pair_audit
