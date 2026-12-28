#include "kernels.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do{cudaError_t err_=(x);if(err_!=cudaSuccess){std::printf("ERR %s\n",cudaGetErrorString(err_));exit(2);}}while(0)
using ::bf16;
static bf16* alloc(size_t n){bf16*p;CK(cudaMalloc(&p,n*2));CK(cudaMemset(p,0x3c,n*2));return p;}
static void bench_gemm(int M,int N,int K){bf16*a=alloc((size_t)M*K),*b=alloc((size_t)N*K),*c=alloc((size_t)M*N);cudaEvent_t s,e;cudaEventCreate(&s);cudaEventCreate(&e);
  for(int i=0;i<2;i++)recavsr::gemm(a,b,nullptr,c,M,N,K,recavsr::GemmEpilogue::None,0);CK(cudaDeviceSynchronize());CK(cudaEventRecord(s));for(int i=0;i<5;i++)recavsr::gemm(a,b,nullptr,c,M,N,K,recavsr::GemmEpilogue::None,0);CK(cudaEventRecord(e));CK(cudaDeviceSynchronize());float ms;cudaEventElapsedTime(&ms,s,e);ms/=5;double tf=2.*M*N*K/ms/1e9;std::printf("gemm M%d N%d K%d %.3f ms %.3f TFLOPS\n",M,N,K,ms,tf);cudaFree(a);cudaFree(b);cudaFree(c);cudaEventDestroy(s);cudaEventDestroy(e);}
static void bench_attn(int T,int cap){int M=T*1200,C=3072;bf16*q=alloc((size_t)M*C),*k=alloc((size_t)M*C),*v=alloc((size_t)M*C),*o=alloc((size_t)M*C),*pk=alloc((size_t)cap*1200*C),*pv=alloc((size_t)cap*1200*C);int*slots;CK(cudaMalloc(&slots,6*4));CK(cudaMemset(slots,0,6*4));int*qpos;CK(cudaMalloc(&qpos,6*4));CK(cudaMemset(qpos,0,6*4));
  recavsr::LocalAttentionParams p{};p.q=q;p.current_k=k;p.current_v=v;p.past_k=pk;p.past_v=pv;p.out=o;p.slots=slots;p.query_positions=qpos;p.height=30;p.width=40;p.query_frames=T;p.past_capacity=cap;p.heads=24;p.kv_heads=24;p.dim=128;p.window_h=22;p.window_w=40;
  for(int i=0;i<2;i++)recavsr::local_attention(p,0);CK(cudaDeviceSynchronize());cudaEvent_t s,e;cudaEventCreate(&s);cudaEventCreate(&e);CK(cudaEventRecord(s));for(int i=0;i<5;i++)recavsr::local_attention(p,0);CK(cudaEventRecord(e));CK(cudaDeviceSynchronize());float ms;cudaEventElapsedTime(&ms,s,e);std::printf("local_attention T%d cap%d %.3f ms\n",T,cap,ms/5);
  for(int i=0;i<2;i++)recavsr::local_attention_warp(p,0);CK(cudaDeviceSynchronize());CK(cudaEventRecord(s));for(int i=0;i<5;i++)recavsr::local_attention_warp(p,0);CK(cudaEventRecord(e));CK(cudaDeviceSynchronize());cudaEventElapsedTime(&ms,s,e);std::printf("warp_attention T%d cap%d %.3f ms\n",T,cap,ms/5);
  CK(cudaEventRecord(s));for(int i=0;i<5;i++)recavsr::cross_attention(q,k,v,o,M,0);CK(cudaEventRecord(e));CK(cudaDeviceSynchronize());cudaEventElapsedTime(&ms,s,e);std::printf("cross_attention T%d %.3f ms\n",T,ms/5);
  CK(cudaEventRecord(s));for(int i=0;i<5;i++)recavsr::cross_attention_warp(q,k,v,o,M,0);CK(cudaEventRecord(e));CK(cudaDeviceSynchronize());cudaEventElapsedTime(&ms,s,e);std::printf("cross_warp T%d %.3f ms\n",T,ms/5);
  cudaFree(q);cudaFree(k);cudaFree(v);cudaFree(o);cudaFree(pk);cudaFree(pv);cudaFree(slots);cudaFree(qpos);}
int main(){bench_gemm(4800,512,512);bench_gemm(4800,768,512);bench_gemm(19200,512,2048);bench_gemm(2400,14336,3072);bench_gemm(2400,3072,14336);bench_gemm(2400,9216,3072);bench_gemm(7200,14336,3072);bench_gemm(7200,3072,14336);bench_gemm(7200,9216,3072);bench_attn(2,0);bench_attn(2,6);bench_attn(6,0);}
