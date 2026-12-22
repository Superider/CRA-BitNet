// Standalone TRA-C2 lookup diagnostic. No graph or checkpoint changes.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>
#include "../ggml/src/ggml-cuda/cra5.cuh"

static void check(cudaError_t r) {
    if (r != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(r));
        exit(1);
    }
}

template<class T> T * allocate(size_t n) {
    T * p;
    check(cudaMalloc(&p,n*sizeof(T)));
    return p;
}

// Diagnostic only. Requires identical table contents every 32 groups.
__global__ void hot(const uint8_t * codes, const short * table, const float * scale,
                    float * dst, int groups, int m, const float * ws) {
    int row = (blockIdx.x*blockDim.x+threadIdx.x)/32, lane = threadIdx.x%32;
    if (row >= m) return;
    int sum = 0;
#pragma unroll 4
    for (int g=lane; g<groups; g+=32) {
        int c = min(242,int(__ldg(codes+row*groups+g)));
        int v = __ldg(table+lane*124+min(c,242-c));
        sum += c>121 ? -v : v;
    }
    for (int d=16; d; d/=2) sum += __shfl_down_sync(0xffffffff,sum,d);
    if (!lane) dst[row] = float(sum)*(*scale!=0 ? *ws / *scale : 0.f);
}

struct Matrix {
    int m, groups, offset;
    uint8_t * codes;
    short * table;
};

int main(int argc, char ** argv) {
    if (argc<2) return 1;
    std::ifstream f(argv[1],std::ios::binary);
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop,0));
    fprintf(stderr,"%s SM %d.%d\n",prop.name,prop.major,prop.minor);
    std::mt19937 rng(3103);
    std::vector<Matrix> matrices;
    int rows = 0;
    for (int i=0; i<210; ++i) {
        Matrix a{};
        f.read((char*)&a.m,4);
        f.read((char*)&a.groups,4);
        if (!f || (a.m!=640 && a.m!=2560 && a.m!=6912) ||
            (a.groups!=512 && a.groups!=1383)) return 2;
        a.offset = rows;
        rows += a.m;
        std::vector<uint8_t> codes(a.m*a.groups);
        if (!f.read((char*)codes.data(),codes.size())) return 3;
        a.codes = allocate<uint8_t>(codes.size());
        check(cudaMemcpy(a.codes,codes.data(),codes.size(),cudaMemcpyHostToDevice));
        std::vector<short> lut(a.groups*124);
        for (int g=0; g<a.groups; ++g) {
            if (g>=32) {
                std::copy_n(lut.data()+(g%32)*124,124,lut.data()+g*124);
                continue;
            }
            int x[5];
            for (int & v:x) v=int(rng()%255)-127;
            for (int j=0; j<122; ++j) {
                int c=j, sum=0;
                for (int v:x) { sum+=(c%3-1)*v; c/=3; }
                lut[g*124+j]=short(sum);
            }
        }
        a.table=allocate<short>(lut.size());
        check(cudaMemcpy(a.table,lut.data(),lut.size()*2,cudaMemcpyHostToDevice));
        matrices.push_back(a);
    }
    if (rows!=683520 || f.peek()!=EOF) return 4;
    float one=1;
    float * scale=allocate<float>(1);
    check(cudaMemcpy(scale,&one,4,cudaMemcpyHostToDevice));
    float * dst=allocate<float>(rows);
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    auto sweep = [&](int mode) {
        check(cudaEventRecord(begin));
        for (const auto & a:matrices) {
            if (!mode) cra_dot<124><<<a.m/8,256>>>(a.codes,a.table,scale,dst+a.offset,a.groups,a.m,scale);
            else hot<<<a.m/8,256>>>(a.codes,a.table,scale,dst+a.offset,a.groups,a.m,scale);
        }
        check(cudaGetLastError());
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms,begin,end));
        return ms;
    };
    if (argc==3) { sweep(0); return 0; }
    std::vector<float> ref(rows),got(rows);
    sweep(0);
    check(cudaMemcpy(ref.data(),dst,rows*4,cudaMemcpyDeviceToHost));
    check(cudaMemset(dst,0xff,rows*4));
    sweep(1);
    check(cudaMemcpy(got.data(),dst,rows*4,cudaMemcpyDeviceToHost));
    if (ref!=got) return 5;
    fprintf(stderr,"%d rows exact\n",rows);
    for(int j=0;j<4;++j) sweep(j%2);
    puts("round,first,native_ms,hot_ms");
    for(int j=0;j<10;++j) {
        float ms[2];
        ms[j%2]=sweep(j%2);
        ms[1-j%2]=sweep(1-j%2);
        printf("%d,%d,%.6f,%.6f\n",j,j%2,ms[0],ms[1]);
    }
    return 0;
}
