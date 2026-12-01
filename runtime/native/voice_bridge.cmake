# Include with CMAKE_PROJECT_INCLUDE when configuring the pinned qwentts.cpp source.
if(PROJECT_IS_TOP_LEVEL AND PROJECT_NAME STREQUAL "qwentts-ggml")
    function(add_studio_voice_bridge)
        target_sources(qwen PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/voice_bridge.cpp")
    endfunction()
    cmake_language(DEFER CALL add_studio_voice_bridge)
endif()
