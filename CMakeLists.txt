cmake_minimum_required(VERSION 3.12)
project(pytorch_inference)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use specific PyTorch installation
set(CMAKE_PREFIX_PATH "/home/gvernier/sandboxes/pytorch/install")

# Find required packages
find_package(Torch REQUIRED)
find_package(OpenCV QUIET)

# Set compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# Add executables
add_executable(inference inference.cpp)
add_executable(advanced_inference advanced_inference.cpp)
add_executable(gradient_inference gradient_inference.cpp)

# Link libraries
target_link_libraries(inference "${TORCH_LIBRARIES}")
target_link_libraries(advanced_inference "${TORCH_LIBRARIES}")
target_link_libraries(gradient_inference "${TORCH_LIBRARIES}")

# Set properties for torch
set_property(TARGET inference PROPERTY CXX_STANDARD 17)
set_property(TARGET advanced_inference PROPERTY CXX_STANDARD 17)
set_property(TARGET gradient_inference PROPERTY CXX_STANDARD 17)

# The following code block is suggested to be used on Windows.
# According to https://github.com/pytorch/pytorch/issues/25457,
# the DLLs need to be copied to avoid memory errors.
if (MSVC)
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(TARGET inference
                     POST_BUILD
                     COMMAND ${CMAKE_COMMAND} -E copy_if_different
                     ${TORCH_DLLS}
                     $<TARGET_FILE_DIR:inference>)
endif (MSVC)

# Print some information
message(STATUS "Torch libraries: ${TORCH_LIBRARIES}")
message(STATUS "Torch CXX flags: ${TORCH_CXX_FLAGS}")
