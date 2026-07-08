cmake_minimum_required(VERSION 3.8)
project(ai_decision_ros)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)
find_package(ai_decision_core REQUIRED)
find_package(ai_decision_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)

find_package(onnxruntime QUIET)
if(NOT onnxruntime_FOUND)
  message(STATUS "ONNX Runtime not found via CMake, searching manually...")
  find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h
    PATHS /usr/local/include/onnxruntime /usr/include/onnxruntime)
  find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
    PATHS /usr/local/lib /usr/lib)
  
  if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
    set(onnxruntime_FOUND TRUE)
    message(STATUS "Found ONNX Runtime: ${ONNXRUNTIME_LIBRARY}")
  else()
    message(WARNING "ONNX Runtime not found. YOLO detection node will not be built.")
  endif()
endif()

add_library(decision_node_component SHARED
  src/decision_node.cpp
)

target_include_directories(decision_node_component PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

ament_target_dependencies(decision_node_component
  rclcpp
  rclcpp_components
  sensor_msgs
  geometry_msgs
  cv_bridge
  OpenCV
  ai_decision_core
  ai_decision_msgs
  ament_index_cpp
  tf2
  tf2_ros
  tf2_geometry_msgs
  nav_msgs
  visualization_msgs
)

rclcpp_components_register_node(decision_node_component
  PLUGIN "ai_decision_ros::AIDecisionNode"
  EXECUTABLE decision_node
)

if(onnxruntime_FOUND)
  add_library(yolo_detection_node_component SHARED
    src/yolo_detection_node.cpp
  )

  target_include_directories(yolo_detection_node_component PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  )

  if(TARGET onnxruntime::onnxruntime)
    target_link_libraries(yolo_detection_node_component onnxruntime::onnxruntime)
  elseif(ONNXRUNTIME_LIBRARY)
    target_include_directories(yolo_detection_node_component PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(yolo_detection_node_component ${ONNXRUNTIME_LIBRARY})
  endif()

  ament_target_dependencies(yolo_detection_node_component
    rclcpp
    rclcpp_components
    sensor_msgs
    geometry_msgs
    cv_bridge
    OpenCV
    ai_decision_core
    ai_decision_msgs
    ament_index_cpp
    tf2
    tf2_ros
    tf2_geometry_msgs
    message_filters
    nav_msgs
  )

  rclcpp_components_register_node(yolo_detection_node_component
    PLUGIN "ai_decision_ros::YoloDetectionNode"
    EXECUTABLE yolo_detection_node
  )

  install(TARGETS yolo_detection_node_component
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
  )
endif()

install(TARGETS decision_node_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

ament_package()
