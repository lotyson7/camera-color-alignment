cmake_minimum_required(VERSION 3.22.1)
project("coloralign")

add_library(coloralign SHARED pa_dcr_native.cpp)

find_library(log-lib log)
find_library(jnigraphics-lib jnigraphics)

target_link_libraries(coloralign ${log-lib} ${jnigraphics-lib})
