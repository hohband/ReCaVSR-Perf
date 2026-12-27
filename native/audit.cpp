#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <tlhelp32.h>
#include <psapi.h>
#include "graph.hpp"
void audit(){
    PROCESS_MEMORY_COUNTERS_EX m{};
    GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&m,sizeof m);
    cout<<"peak_working_set "<<m.PeakWorkingSetSize<<" peak_commit "<<m.PeakPagefileUsage<<endl;
    auto h=CreateToolhelp32Snapshot(TH32CS_SNAPMODULE,GetCurrentProcessId());
    MODULEENTRY32 entry{};
    entry.dwSize=sizeof(entry);
    check(Module32First(h,&entry)!=0,"modules");
    do{cout<<"module "<<entry.szExePath<<"\n";}while(Module32Next(h,&entry));
    CloseHandle(h);
}
#else
void audit(){}
#endif
