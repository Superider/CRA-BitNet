// Compile using nvcc -std=c++17 -arch=sm_61 cra/check_c3.cu -o build-cra/check_c3.exe
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "../ggml/src/ggml-cuda/cra5.cuh"

static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        fprintf(stderr,"%s\n",cudaGetErrorString(error));
        exit(1);
    }
}

template<typename T> struct Buffer {
    T * p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p,n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};

template<int S>
void test(int k, int m, int n, bool zero, bool enabled, std::mt19937 & rng, size_t & total, size_t & tiled) {
    const int g=(k+4)/5;
    std::vector<uint8_t> bytes(g*m);
    for (auto & c:bytes) c=rng()%243;
    std::vector<int8_t> x(k*n);
    for (auto & v:x) v=int(rng()%256)-128;
    std::vector<float> scales(n,zero ? 0.f : 29.71f);
    const float ws=0.12345f;
    Buffer<uint8_t> codes(bytes.size()+32);
    Buffer<int8_t> acts(x.size());
    Buffer<short> table(n*g*S);
    Buffer<float> scale(n), out(n*m+1);
    check(cudaMemcpy(codes.p,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(codes.p+bytes.size(),&ws,4,cudaMemcpyHostToDevice));
    check(cudaMemcpy(acts.p,x.data(),x.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(scale.p,scales.data(),4*n,cudaMemcpyHostToDevice));
    const bool expect=enabled && S==124 && n==1 && m%64==0;
    if (cra_use_decode64(S,m,n)!=expect) exit(2);
    check(cudaMemset(out.p,0xff,4*(n*m+1)));
    cra_build_tables<S>(0,acts.p,table.p,k,g,n);
    cra_apply<S>(0,codes.p,table.p,scale.p,out.p,g,m,n);
    check(cudaGetLastError());
    std::vector<float> got(n*m+1);
    check(cudaMemcpy(got.data(),out.p,4*got.size(),cudaMemcpyDeviceToHost));
    if (!std::isnan(got.back())) exit(3);
    for (int j=0;j<n;++j) for (int row=0;row<m;++row) {
        int sum=0;
        for (int i=0;i<g;++i) {
            int c=bytes[row*g+i];
            for (int t=0;t<5 && 5*i+t<k;++t) {
                sum+=(c%3-1)*x[j*k+5*i+t];
                c/=3;
            }
        }
        float ref=float(sum)*(zero ? 0.f : ws/scales[j]);
        if (got[j*m+row]!=ref) {
            fprintf(stderr,"mismatch stride=%d k=%d m=%d n=%d row=%d\n",S,k,m,n,row);
            exit(4);
        }
    }
    total+=n*m;
    if (expect) tiled+=n*m;
}

int main(int argc,char ** argv) {
    std::mt19937 rng(3104);
    const bool enabled=argc==2 && atoi(argv[1])==1;
    size_t total=0,tiled=0;
    for (int k:{128,256,640,768,1024,1536,2048,2560,4096,6912,8192}) {
        for (int m:{4,32,60,64,68,96,128,320,576}) {
            for (bool zero:{false,true}) {
                test<124>(k,m,1,zero,enabled,rng,total,tiled);
                test<244>(k,m,1,zero,enabled,rng,total,tiled);
            }
        }
        for (int n:{2,3,8,31,32}) test<124>(k,128,n,false,enabled,rng,total,tiled);
    }
    printf("enabled=%d total=%zu fused=%zu fallback=%zu exact\n",enabled,total,tiled,total-tiled);
}
