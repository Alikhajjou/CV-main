cmake_minimum_required(VERSION 3.2)
project(OpenCVTutorials)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11")
find_package(OpenCV 4 REQUIRED)

add_executable(01_mat_the_basic_image_container 01_mat_the_basic_image_container.cpp)
target_link_libraries(01_mat_the_basic_image_container ${OpenCV_LIBS})

add_executable(02_how_to_scan_images 02_how_to_scan_images.cpp)
target_link_libraries(02_how_to_scan_images ${OpenCV_LIBS})

add_executable(03_mat_mask_operations 03_mat_mask_operations.cpp)
target_link_libraries(03_mat_mask_operations ${OpenCV_LIBS})

add_executable(04_AddingImages 04_AddingImages.cpp)
target_link_libraries(04_AddingImages ${OpenCV_LIBS})

add_executable(05_BasicLinearTransforms 05_BasicLinearTransforms.cpp)
target_link_libraries(05_BasicLinearTransforms ${OpenCV_LIBS})

add_executable(06_discrete_fourier_transform 06_discrete_fourier_transform.cpp)
target_link_libraries(06_discrete_fourier_transform ${OpenCV_LIBS})

add_executable(07_Geometric_Transforms_Demo 07_Geometric_Transforms_Demo.cpp)
target_link_libraries(07_Geometric_Transforms_Demo ${OpenCV_LIBS})

add_executable(08_EqualizeHist_Demo 08_EqualizeHist_Demo.cpp)
target_link_libraries(08_EqualizeHist_Demo ${OpenCV_LIBS})

add_executable(file_input_output file_input_output.cpp)
target_link_libraries(file_input_output ${OpenCV_LIBS})

add_executable(how_to_use_OpenCV_parallel_for_new how_to_use_OpenCV_parallel_for_new.cpp)
target_link_libraries(how_to_use_OpenCV_parallel_for_new ${OpenCV_LIBS})

add_executable(univ_intrin univ_intrin.cpp)
target_link_libraries(univ_intrin ${OpenCV_LIBS})
