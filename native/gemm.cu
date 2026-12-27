#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using F=cutlass::half_t;
using Row=cutlass::layout::RowMajor;
using Col=cutlass::layout::ColumnMajor;
using namespace cutlass::gemm;
using Product=device::Gemm<F,Row,F,Col,F,Row,float,cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,GemmShape<128,128,32>,GemmShape<64,64,32>,GemmShape<16,8,16>,
    cutlass::epilogue::thread::LinearCombination<F,8,float,float>,
    threadblock::GemmIdentityThreadblockSwizzle<>,3>;
bool gemmProduct(int m,int n,int k,void *x,void *b,void *bias,void *y){
    Product gemm;
    Product::Arguments args({m,n,k},{(F*)x,k},{(F*)b,k},
        {(F*)(bias?bias:y),0},{(F*)y,n},{1.f,bias?1.f:0.f});
    return gemm(args)==cutlass::Status::kSuccess;
}
