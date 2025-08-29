cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(lightglue_onnx LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(ONNXRuntime_ROOT_DIR "/opt/onnxruntime")
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS}; -O3)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(OpenCV 4 REQUIRED)
find_package(Eigen3 REQUIRED)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindONNXRuntime.cmake)
# include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindTensorRT.cmake)
find_package(ONNXRuntime REQUIRED)
find_package(TensorRT REQUIRED)

include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

add_library(${PROJECT_NAME} SHARED src/LightGlueOnnxRunner.cpp src/transform.cpp src/GeoNetOnnxRunner.cpp src/GeoNetTRT.cpp src/SuperpointTRT.cpp src/LightglueTRT.cpp src/TRTBase.cpp)
ament_target_dependencies(${PROJECT_NAME} ONNXRuntime TensorRT OpenCV CUDA ament_index_cpp)
set_property(TARGET ${PROJECT_NAME} PROPERTY CXX_STANDARD 17)
ament_export_targets(${PROJECT_NAME}_target HAS_LIBRARY_TARGET)
ament_export_dependencies(OpenCV CUDA TensorRT ONNXRuntime)
# add_link_options(${PROJECT_NAME} -I --disable-new-dtags)

target_include_directories(${PROJECT_NAME} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    ${OpenCV_INCLUDE_DIRS}
    $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_INCLUDEDIR}>
)

include(GNUInstallDirs)

install(TARGETS ${PROJECT_NAME} EXPORT ${PROJECT_NAME}_target
  PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  INCLUDES DESTINATION include
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)


if(NOT DEFINED SKIP_TESTS)

	add_executable(lightglue_initializer src/main.cpp)
	target_compile_options(lightglue_initializer PUBLIC -ggdb3)
	ament_target_dependencies(lightglue_initializer ament_cmake ament_index_cpp)
	target_link_libraries(lightglue_initializer ${PROJECT_NAME} ${OpenCV_LIBRARIES})
	set_property(TARGET lightglue_initializer PROPERTY CXX_STANDARD 17)
	target_include_directories(lightglue_initializer
	  PUBLIC
	    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
	    $<INSTALL_INTERFACE:include>)

	add_executable(geonet_initializer src/geo_test.cpp)
	target_compile_options(geonet_initializer PUBLIC -ggdb3)
	ament_target_dependencies(geonet_initializer ament_cmake ament_index_cpp ONNXRuntime)
	target_link_libraries(geonet_initializer ${PROJECT_NAME} ${OpenCV_LIBRARIES})
	set_property(TARGET geonet_initializer PROPERTY CXX_STANDARD 17)
	target_include_directories(geonet_initializer
	  PUBLIC
	    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
	    $<INSTALL_INTERFACE:include>)


	install(
	  TARGETS lightglue_initializer geonet_initializer
	  DESTINATION lib/${PROJECT_NAME}
	)

endif()

install(DIRECTORY ${CMAKE_SOURCE_DIR}/src/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}
    FILES_MATCHING PATTERN "*.hpp"
)

install(DIRECTORY 
   assets
   DESTINATION share/${PROJECT_NAME}/
)

install(
  DIRECTORY cmake
  DESTINATION share/${PROJECT_NAME}
)

ament_package(CONFIG_EXTRAS
   cmake/FindONNXRuntime.cmake
   cmake/FindTensorRT.cmake
)



