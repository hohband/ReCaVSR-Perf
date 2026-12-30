#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_bfloat16 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
layout(push_constant) uniform Push { uint u[16]; } p;
layout(binding=0) readonly buffer B0{bfloat16_t x[];}b0;layout(binding=1) readonly buffer B1{bfloat16_t x[];}b1;
layout(binding=2) readonly buffer B2{bfloat16_t x[];}b2;layout(binding=3) readonly buffer B3{bfloat16_t x[];}b3;
layout(binding=4) readonly buffer F4{float x[];}f4;layout(binding=5) readonly buffer F5{float x[];}f5;
layout(binding=6) readonly buffer F6{float x[];}f6;layout(binding=7) readonly buffer F7{float x[];}f7;
layout(binding=8) buffer U8{uint8_t x[];}u8;layout(binding=9) buffer B9{bfloat16_t x[];}b9;
layout(binding=10) buffer B10{bfloat16_t x[];}b10;layout(binding=11) buffer B11{bfloat16_t x[];}b11;
layout(binding=12) buffer B12{bfloat16_t x[];}b12;layout(binding=13) buffer B13{bfloat16_t x[];}b13;
layout(binding=14) buffer B14{bfloat16_t x[];}b14;layout(binding=15) buffer B15{bfloat16_t x[];}b15;
layout(binding=16) buffer B16{bfloat16_t x[];}b16;layout(binding=17) buffer B17{bfloat16_t x[];}b17;
layout(binding=18) buffer F18{float x[];}f18;layout(binding=19) buffer B19{bfloat16_t x[];}b19;
layout(binding=20) buffer U20{uint8_t x[];}u20;layout(binding=21) buffer B21{bfloat16_t x[];}b21;
layout(binding=22) buffer B22{bfloat16_t x[];}b22;layout(binding=23) buffer B23{bfloat16_t x[];}b23;
layout(binding=24) buffer B24{bfloat16_t x[];}b24;layout(binding=25) buffer B25{bfloat16_t x[];}b25;
layout(binding=26) buffer B26{bfloat16_t x[];}b26;layout(binding=27) buffer B27{bfloat16_t x[];}b27;
layout(binding=28) buffer B28{bfloat16_t x[];}b28;layout(binding=29) buffer B29{bfloat16_t x[];}b29;
layout(binding=30) buffer B30{bfloat16_t x[];}b30;layout(binding=31) buffer B31{bfloat16_t x[];}b31;
layout(binding=32) buffer B32{bfloat16_t x[];}b32;layout(binding=33) buffer B33{bfloat16_t x[];}b33;
layout(binding=34) buffer B34{bfloat16_t x[];}b34;layout(binding=35) buffer B35{bfloat16_t x[];}b35;
layout(binding=36) buffer I36{int x[];}i36;layout(binding=37) buffer F37{float x[];}f37;
layout(binding=38) readonly buffer B38{bfloat16_t x[];}b38;
layout(binding=39) readonly buffer V39{bf16vec4 x[];}v39;layout(binding=40) readonly buffer V40{bf16vec4 x[];}v40;layout(binding=41) readonly buffer V41{bf16vec4 x[];}v41;
layout(binding=42) readonly buffer V42{bf16vec4 x[];}v42;layout(binding=43) readonly buffer V43{bf16vec4 x[];}v43;layout(binding=44) readonly buffer V44{bf16vec4 x[];}v44;
layout(binding=45) readonly buffer V45{bf16vec4 x[];}v45;layout(binding=46) readonly buffer V46{bf16vec4 x[];}v46;layout(binding=47) readonly buffer V47{bf16vec4 x[];}v47;
layout(binding=48) readonly buffer V48{bf16vec4 x[];}v48;layout(binding=49) readonly buffer V49{bf16vec4 x[];}v49;layout(binding=50) readonly buffer V50{bf16vec4 x[];}v50;
layout(binding=51) readonly buffer B51{bfloat16_t x[];}b51;
layout(binding=54) buffer B54{bfloat16_t x[];}b54;layout(binding=55) readonly buffer V55{bf16vec4 x[];}v55;layout(binding=56) readonly buffer F56{float x[];}f56;layout(binding=52) readonly buffer F52{float x[];}f52;layout(binding=53) readonly buffer V53{bf16vec4 x[];}v53;
bf16vec4 rv(uint id,uint i){if(id==54)return v55.x[i];if(id==0)return v39.x[i];if(id==1)return v40.x[i];if(id==2)return v41.x[i];if(id==11)return v42.x[i];if(id==13)return v43.x[i];if(id==15)return v44.x[i];if(id==21)return v45.x[i];if(id==22)return v46.x[i];if(id==23)return v47.x[i];if(id==26)return v48.x[i];if(id==27)return v49.x[i];if(id==51)return v53.x[i];return v50.x[i];}
bfloat16_t rb(uint id,uint i){
 if(id==54)return b54.x[i];
 if(id==0)return b0.x[i];if(id==1)return b1.x[i];if(id==2)return b2.x[i];if(id==3)return b3.x[i];
 if(id==9)return b9.x[i];if(id==10)return b10.x[i];if(id==11)return b11.x[i];if(id==12)return b12.x[i];
 if(id==13)return b13.x[i];if(id==14)return b14.x[i];if(id==15)return b15.x[i];if(id==16)return b16.x[i];
 if(id==17)return b17.x[i];if(id==19)return b19.x[i];if(id==21)return b21.x[i];if(id==22)return b22.x[i];
 if(id==23)return b23.x[i];if(id==24)return b24.x[i];if(id==25)return b25.x[i];if(id==26)return b26.x[i];
 if(id==27)return b27.x[i];if(id==28)return b28.x[i];if(id==29)return b29.x[i];if(id==30)return b30.x[i];
 if(id==31)return b31.x[i];if(id==32)return b32.x[i];if(id==33)return b33.x[i];if(id==34)return b34.x[i];
 if(id==35)return b35.x[i];if(id==51)return b51.x[i];return b38.x[i];
}
float rf(uint id,uint i){if(id==55)return f56.x[i];if(id==4)return f4.x[i];if(id==5)return f5.x[i];if(id==6)return f6.x[i];if(id==7)return f7.x[i];if(id==18)return f18.x[i];if(id==52)return f52.x[i];return f37.x[i];}
void wb(uint id,uint i,bfloat16_t v){
 if(id==9)b9.x[i]=v;else if(id==10)b10.x[i]=v;else if(id==11)b11.x[i]=v;else if(id==12)b12.x[i]=v;
 else if(id==13)b13.x[i]=v;else if(id==14)b14.x[i]=v;else if(id==15)b15.x[i]=v;else if(id==16)b16.x[i]=v;
 else if(id==17)b17.x[i]=v;else if(id==19)b19.x[i]=v;else if(id==21)b21.x[i]=v;else if(id==22)b22.x[i]=v;
 else if(id==23)b23.x[i]=v;else if(id==24)b24.x[i]=v;else if(id==25)b25.x[i]=v;else if(id==26)b26.x[i]=v;
 else if(id==27)b27.x[i]=v;else if(id==28)b28.x[i]=v;else if(id==29)b29.x[i]=v;else if(id==30)b30.x[i]=v;
 else if(id==31)b31.x[i]=v;else if(id==32)b32.x[i]=v;else if(id==33)b33.x[i]=v;else if(id==34)b34.x[i]=v;else if(id==35)b35.x[i]=v;
}
float gelu(float x){return .5*x*(1+tanh(.7978845608028654*(x+.044715*x*x*x)));}
float silu(float x){return x/(1+exp(-x));}
