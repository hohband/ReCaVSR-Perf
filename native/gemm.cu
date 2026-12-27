#include <cstdlib>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using F=cutlass::half_t;
using Row=cutlass::layout::RowMajor;
using Col=cutlass::layout::ColumnMajor;
using namespace cutlass::gemm;
template<int BlockN,int WarpN,int Stages> using Product=device::Gemm<F,Row,F,Col,F,Row,float,cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,GemmShape<128,BlockN,32>,GemmShape<64,WarpN,32>,GemmShape<16,8,16>,
    cutlass::epilogue::thread::LinearCombination<F,8,float,float>,
    threadblock::GemmIdentityThreadblockSwizzle<>,Stages>;
template<class Kernel> bool multiply(int m,int n,int k,void *x,void *b,void *bias,void *y){
    Kernel gemm;
    typename Kernel::Arguments args({m,n,k},{(F*)x,k},{(F*)b,k},
        {(F*)(bias?bias:y),0},{(F*)y,n},{1.f,bias?1.f:0.f});
    return gemm(args)==cutlass::Status::kSuccess;
}

bool gemmProduct(int m,int n,int k,void *x,void *b,void *bias,void *y){
    static const int variant=std::getenv("ASTRA_GEMM")?std::atoi(std::getenv("ASTRA_GEMM")):0;
    if(variant==1)return multiply<Product<128,32,3>>(m,n,k,x,b,bias,y);
    if(variant==2)return multiply<Product<64,32,4>>(m,n,k,x,b,bias,y);
    if(variant==3&&n<=2048)return multiply<Product<64,32,4>>(m,n,k,x,b,bias,y);
    return multiply<Product<128,64,3>>(m,n,k,x,b,bias,y);
}
