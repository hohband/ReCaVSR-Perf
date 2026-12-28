#include "runtime.hpp"
#include <cstdio>
int main(){try{rvk::Runtime r;auto b=r.alloc(1024);r.set_buffers({&b});r.free(b);std::printf("{\"device\":\"%s\",\"runtime_ok\":true}\n",r.properties().deviceName);return 0;}catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 2;}}
