// Standalone TRA-C2 lookup diagnostic. No graph or checkpoint changes.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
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

// Keep each warp on contiguous row bytes and share a 32-group slice.
template<int R, bool Scale>
__global__ void stage(const uint8_t * codes, const short * table, float * dst, int groups, const float * scales) {
    __shared__ short lut[32*124];
    const int row=blockIdx.x*(8*R)+threadIdx.x/32;
    const int lane=threadIdx.x%32;
    int sum[R]={};
    for (int start=0; start<groups; start+=32) {
        int count=min(32,groups-start);
        for (int i=threadIdx.x; i<count*124; i+=256)
            lut[i]=__ldg(table+start*124+i);
        __syncthreads();
        if (lane<count) {
#pragma unroll
            for(int r=0;r<R;++r) {
                int c=min(242,int(__ldg(codes+(row+8*r)*groups+start+lane)));
                int v=lut[lane*124+min(c,242-c)];
                sum[r]+=c>121 ? -v : v;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int r=0;r<R;++r) {
        for (int d=16;d;d/=2) sum[r]+=__shfl_down_sync(0xffffffff,sum[r],d);
        if (!lane) dst[row+8*r]=float(sum[r])*(Scale ? (scales[0]!=0 ? scales[1]/scales[0] : 0.f) : 1.f);
    }
}

struct Matrix {
    int m, groups, offset;
    uint8_t * codes;
    short * table;
};

int main(int argc, char ** argv) {
    if (argc<2) return 1;
    bool scaled=argc==3 && std::string(argv[2])=="scaled";
    bool fused=scaled || (argc==3 && std::string(argv[2])=="fused");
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
            if (!fused && g>=32) {
                std::copy_n(lut.data()+(g%32)*124,124,lut.data()+g*124);
                continue;
            }
            int x[5];
            for (int & v:x) v=int(rng()%255)-127;
            if (fused && a.groups==1383 && g==1382) x[2]=x[3]=x[4]=0;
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
    float values[2]={scaled ? 37.25f : 1.f, scaled ? 0.037f : 1.f};
    float * scale=allocate<float>(2);
    check(cudaMemcpy(scale,values,8,cudaMemcpyHostToDevice));
    float * dst=allocate<float>(rows);
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    auto sweep = [&](int mode) {
        check(cudaEventRecord(begin));
        for (const auto & a:matrices) {
            if (!mode) cra_dot<124><<<a.m/8,256>>>(a.codes,a.table,scale,dst+a.offset,a.groups,a.m,scale+1);
            else if (mode==2) {
                if (scaled) stage<2,true><<<a.m/16,256>>>(a.codes,a.table,dst+a.offset,a.groups,scale);
                else stage<2,false><<<a.m/16,256>>>(a.codes,a.table,dst+a.offset,a.groups,scale);
            }
            else if (mode==3) {
                if (scaled) stage<4,true><<<a.m/32,256>>>(a.codes,a.table,dst+a.offset,a.groups,scale);
                else stage<4,false><<<a.m/32,256>>>(a.codes,a.table,dst+a.offset,a.groups,scale);
            }
            else if (mode==4) {
                if (scaled) stage<8,true><<<a.m/64,256>>>(a.codes,a.table,dst+a.offset,a.groups,scale);
                else stage<8,false><<<a.m/64,256>>>(a.codes,a.table,dst+a.offset,a.groups,scale);
            }
            else hot<<<a.m/8,256>>>(a.codes,a.table,scale,dst+a.offset,a.groups,a.m,scale);
        }
        check(cudaGetLastError());
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms,begin,end));
        return ms;
    };
    if (argc==3 && !fused) { sweep(0); return 0; }
    std::vector<float> ref(rows),got(rows);
    sweep(0);
    check(cudaMemcpy(ref.data(),dst,rows*4,cudaMemcpyDeviceToHost));
    const std::vector<int> modes=fused ? std::vector<int>{0,2,3,4} : std::vector<int>{0,1};
    int n=int(modes.size());
    for(int j=1;j<n;++j) {
        check(cudaMemset(dst,0xff,rows*4));
        sweep(modes[j]);
        check(cudaMemcpy(got.data(),dst,rows*4,cudaMemcpyDeviceToHost));
        if (ref!=got) return 5;
        fprintf(stderr,"%d rows exact mode %d\n",rows,modes[j]);
    }
    if (scaled) {
        check(cudaMemset(scale,0,4));
        for (int mode:modes) {
            check(cudaMemset(dst,0xff,rows*4));
            sweep(mode);
            check(cudaMemcpy(got.data(),dst,rows*4,cudaMemcpyDeviceToHost));
            for (float v:got) if (v!=0) return 6;
        }
        fprintf(stderr,"zero activation scale verified for all modes\n");
        check(cudaMemcpy(scale,values,8,cudaMemcpyHostToDevice));
    }
    for(int j=0;j<2*n;++j) sweep(modes[j%n]);
    puts(fused ? "round,first,native_ms,stage16_ms,stage32_ms,stage64_ms" : "round,first,native_ms,hot_ms");
    for(int j=0;j<(fused?12:10);++j) {
        float ms[4];
        for(int k=0;k<n;++k) {
            int pos=(j+k)%n;
            ms[pos]=sweep(modes[pos]);
        }
        printf("%d,%d",j,j%n);
        for(int k=0;k<n;++k) printf(",%.6f",ms[k]);
        puts("");
    }
    return 0;
}
