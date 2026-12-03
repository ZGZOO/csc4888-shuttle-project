cmake_minimum_required(VERSION 3.16)
project(detect)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Homebrew on Apple Silicon installs CMake configs outside the default search path.
if(APPLE AND EXISTS "/opt/homebrew/lib/cmake/opencv5")
    list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew")
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)

file(GLOB INC_FILES "*.h")
file(GLOB SRC_FILES "*.cpp")
add_executable(detect ${INC_FILES} ${SRC_FILES})

target_include_directories(detect PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(detect PRIVATE ${OpenCV_LIBS})

# README and compute_courts.sh both call ./build/bin/detect
set_target_properties(detect PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
