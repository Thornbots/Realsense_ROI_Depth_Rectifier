cmake_minimum_required(VERSION 3.8)
project(roi_depth_query)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(realsense2_camera_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)
find_package(realsense2 REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(dji_serial_bridge REQUIRED)

add_library(roi_depth_node SHARED
  src/roi_depth_node.cpp src/plate_pose.cpp src/depth_match.cpp)
target_include_directories(roi_depth_node PRIVATE src)
ament_target_dependencies(roi_depth_node
  rclcpp rclcpp_components rcl_interfaces
  sensor_msgs geometry_msgs vision_msgs
  realsense2_camera_msgs cv_bridge dji_serial_bridge)
target_link_libraries(roi_depth_node
  ${realsense2_LIBRARY} ${OpenCV_LIBS})
target_include_directories(roi_depth_node PRIVATE
  ${realsense2_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
rclcpp_components_register_node(roi_depth_node
  PLUGIN "roi_depth_query::RoiDepthNode"
  EXECUTABLE roi_depth_node_exe)

add_executable(extrinsics_relay_node src/extrinsics_relay_node.cpp)
ament_target_dependencies(extrinsics_relay_node
  rclcpp realsense2_camera_msgs rcl_interfaces)

add_executable(detection_picker_visualizer src/detection_picker_visualizer.cpp)
ament_target_dependencies(detection_picker_visualizer
  rclcpp sensor_msgs vision_msgs cv_bridge dji_serial_bridge)
target_link_libraries(detection_picker_visualizer ${OpenCV_LIBS})
target_include_directories(detection_picker_visualizer PRIVATE ${OpenCV_INCLUDE_DIRS})

install(TARGETS
    roi_depth_node
    extrinsics_relay_node
    detection_picker_visualizer
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
  OPTIONAL)

if(BUILD_TESTING)
  find_package(ament_cmake_cppcheck REQUIRED)
  ament_cppcheck(LIBRARIES googletest INCLUDE_DIRS src)
  list(APPEND AMENT_LINT_AUTO_EXCLUDE ament_cmake_cppcheck)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_gtest REQUIRED)
  # colcon tests packages in parallel, and thornbots_pkg publishes the same topics.
  set(TEST_DOMAIN ENV ROS_DOMAIN_ID=231)
  ament_add_gtest(test_frame_output test/test_frame_output.cpp ${TEST_DOMAIN})
  target_include_directories(test_frame_output PRIVATE src ${realsense2_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
  ament_target_dependencies(test_frame_output rclcpp rclcpp_components sensor_msgs geometry_msgs
    vision_msgs realsense2_camera_msgs cv_bridge dji_serial_bridge)
  target_link_libraries(test_frame_output roi_depth_node)
  set(ARMOR_GEOMETRY ARMOR_GEOMETRY_YAML="${CMAKE_CURRENT_SOURCE_DIR}/config/armor_geometry.yaml")
  target_compile_definitions(test_frame_output PRIVATE ${ARMOR_GEOMETRY})
  ament_add_gtest(test_extrinsics_relay test/test_extrinsics_relay.cpp TIMEOUT 120 ${TEST_DOMAIN})
  ament_target_dependencies(test_extrinsics_relay rclcpp realsense2_camera_msgs)
  target_compile_definitions(test_extrinsics_relay PRIVATE
    RELAY_EXECUTABLE="$<TARGET_FILE:extrinsics_relay_node>")
  add_dependencies(test_extrinsics_relay extrinsics_relay_node)
  ament_add_gtest(test_detection_label test/test_detection_label.cpp)
  target_include_directories(test_detection_label PRIVATE src)
  ament_add_gtest(test_stamp_diff test/test_stamp_diff.cpp)
  target_include_directories(test_stamp_diff PRIVATE src)
  ament_target_dependencies(test_stamp_diff rclcpp)
  ament_add_gtest(test_visualizer_sync test/test_visualizer_sync.cpp)
  target_include_directories(test_visualizer_sync PRIVATE src)
  ament_add_gtest(test_detection_picker_visualizer test/test_detection_picker_visualizer.cpp
    ${TEST_DOMAIN})
  ament_target_dependencies(test_detection_picker_visualizer
    rclcpp sensor_msgs vision_msgs dji_serial_bridge)
  target_compile_definitions(test_detection_picker_visualizer PRIVATE
    VISUALIZER_EXECUTABLE="$<TARGET_FILE:detection_picker_visualizer>")
  add_dependencies(test_detection_picker_visualizer detection_picker_visualizer)
  ament_add_gtest(test_plate_pose test/test_plate_pose.cpp src/plate_pose.cpp)
  target_include_directories(test_plate_pose PRIVATE src ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(test_plate_pose ${OpenCV_LIBS})
  target_compile_definitions(test_plate_pose PRIVATE ${ARMOR_GEOMETRY})
  ament_add_gtest(test_depth_match test/test_depth_match.cpp src/depth_match.cpp)
  target_include_directories(test_depth_match PRIVATE
    src ${realsense2_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(test_depth_match ${realsense2_LIBRARY} ${OpenCV_LIBS})
  ament_add_gtest(test_range_match test/test_range_match.cpp ${TEST_DOMAIN})
  target_include_directories(test_range_match PRIVATE
    src ${realsense2_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
  ament_target_dependencies(test_range_match rclcpp rclcpp_components sensor_msgs geometry_msgs
    vision_msgs realsense2_camera_msgs cv_bridge dji_serial_bridge)
  target_link_libraries(test_range_match roi_depth_node)
  target_compile_definitions(test_range_match PRIVATE ${ARMOR_GEOMETRY})
endif()

ament_package()
