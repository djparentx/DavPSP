cmake_minimum_required (VERSION 3.10.0)
project (naett)

set(SRC_DIR ../naett)

set(ALL_SOURCE_FILES
	${SRC_DIR}/naett.c
	)

add_library(naett STATIC ${ALL_SOURCE_FILES})
if(WIN32)
	target_link_libraries(naett winhttp)
elseif(UNIX AND NOT APPLE AND NOT ANDROID)
	find_package(CURL REQUIRED)
	target_link_libraries(naett CURL::libcurl)
endif()
