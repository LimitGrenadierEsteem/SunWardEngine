cmake_minimum_required(VERSION 3.24)
project(SunwardExtraLoadingFixture VERSION 1.0 LANGUAGES C)

if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "This fixture requires MSVC targeting Windows x64")
endif()

# These authored images deliberately avoid the CRT. Guest has no imports and
# simply returns zero; ExtraProbe imports only the small kernel32 API it uses.
add_executable(Guest guest.c)
target_compile_options(Guest PRIVATE /GS- /Zl)
target_link_options(Guest PRIVATE /NODEFAULTLIB /ENTRY:GuestEntry /SUBSYSTEM:CONSOLE /INCREMENTAL:NO)

add_library(ExtraProbe SHARED probe.c)
target_compile_definitions(ExtraProbe PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
target_compile_options(ExtraProbe PRIVATE /GS- /Zl)
target_link_options(ExtraProbe PRIVATE /NODEFAULTLIB /ENTRY:DllMain /INCREMENTAL:NO)
target_link_libraries(ExtraProbe PRIVATE kernel32)

install(TARGETS Guest RUNTIME DESTINATION . COMPONENT ExtraLoadingFixture)
install(TARGETS ExtraProbe RUNTIME DESTINATION extra COMPONENT ExtraLoadingFixture)
install(FILES run_fixture.py fixture.json README.md DESTINATION . COMPONENT ExtraLoadingFixture)
