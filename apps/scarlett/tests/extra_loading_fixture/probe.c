/* This fixture writes only two booleans to an explicitly selected marker. */
#include <windows.h>

static WCHAR marker_path[32768];

static BOOL environment_absent(LPCWSTR name) {
    WCHAR one_character[1];
    SetLastError(ERROR_SUCCESS);
    DWORD length = GetEnvironmentVariableW(name, one_character, 1);
    return length == 0 && GetLastError() == ERROR_ENVVAR_NOT_FOUND;
}

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved) {
    (void)instance;
    (void)reserved;
    if (reason != DLL_PROCESS_ATTACH) {
        return TRUE;
    }

    DWORD length = GetEnvironmentVariableW(
        L"SUNWARD_EXTRA_PROBE_MARKER", marker_path,
        (DWORD)(sizeof(marker_path) / sizeof(marker_path[0])));
    if (length == 0 || length >= sizeof(marker_path) / sizeof(marker_path[0])) {
        return TRUE;
    }

    char marker[] = "hook_env_absent=0\nhook_path_env_absent=0\n";
    marker[sizeof("hook_env_absent=") - 1] =
        environment_absent(L"SUNWARD_SCRIPT_HOOK") ? '1' : '0';
    marker[sizeof("hook_env_absent=0\nhook_path_env_absent=") - 1] =
        environment_absent(L"SUNWARD_SCRIPT_HOOK_DLL") ? '1' : '0';

    HANDLE file = CreateFileW(marker_path, GENERIC_WRITE, FILE_SHARE_READ,
        NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file != INVALID_HANDLE_VALUE) {
        DWORD written = 0;
        WriteFile(file, marker, (DWORD)(sizeof(marker) - 1), &written, NULL);
        CloseHandle(file);
    }
    return TRUE;
}
