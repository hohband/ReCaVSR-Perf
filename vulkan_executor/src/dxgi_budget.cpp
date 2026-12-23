#include <windows.h>
#include <dxgi.h>
#include <dxgi1_4.h>
#include <cstdio>
#pragma comment(lib, "dxgi.lib")
int main() {
    IDXGIFactory1* f = nullptr; if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&f))) return 1;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* a = nullptr; if (f->EnumAdapters1(i, &a) != S_OK) break;
        DXGI_ADAPTER_DESC1 d; a->GetDesc1(&d);
        IDXGIAdapter3* a3 = nullptr; a->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3);
        if (a3) {
            DXGI_QUERY_VIDEO_MEMORY_INFO li, si; a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &li); a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &si);
            printf("%ls: dedicated=%llu MiB local Budget=%.1f MiB CurrentUsage=%.1f MiB AvailableForReservation=%.1f MiB | nonlocal Budget=%.1f MiB\n", d.Description,
                   (unsigned long long)(d.DedicatedVideoMemory>>20), li.Budget/1048576.0, li.CurrentUsage/1048576.0, li.AvailableForReservation/1048576.0, si.Budget/1048576.0);
            a3->Release();
        }
        a->Release();
    }
    return 0;
}
