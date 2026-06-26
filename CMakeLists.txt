cmake_minimum_required(VERSION 3.10)
project(OpenCVProject)

# Set the C++ standard to C++17 or higher
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCV package
find_package(OpenCV REQUIRED)

# Include OpenCV headers
include_directories(${OpenCV_INCLUDE_DIRS})

# Add your executable target
add_executable(OpenCVProject main.cpp)

# Link OpenCV libraries to your executable
target_link_libraries(OpenCVProject ${OpenCV_LIBS})