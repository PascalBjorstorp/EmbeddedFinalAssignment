#include "snn.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#ifdef TEST_CLASSIFY
constexpr bool classify=true;
#else
constexpr bool classify=false;
#endif

uint32_t read_le(FILE* f,int n) {
    uint32_t v=0;
    for(int i=0;i<n;++i) {
        const int c=std::fgetc(f);
        if(c==EOF) { std::fprintf(stderr,"Truncated golden vector file\n"); std::exit(2); }
        v|=static_cast<uint32_t>(c)<<(8*i);
    }
    return v;
}

int main(int argc,char** argv) {
    const char* path=argc>1 ? argv[1] : "golden_vectors.bin";
    FILE* f=std::fopen(path,"rb");
    if(!f) { std::perror(path); return 2; }
    hls::stream<snn::Sample> input;
    hls::stream<snn::Result> output;
    unsigned n=0;
    for(;n<1500;++n) {
        for(int j=0;j<snn::window_samples;++j) {
            snn::Sample x=0;
            for(int c=0;c<6;++c) {
                const int lane=(c+3)%6;
                x.range(16*lane+15,16*lane)=read_le(f,2);
            }
            input.write(x);
        }
        int32_t expect[5];
        int best=0;
        for(int c=0;c<5;++c) {
            expect[c]=static_cast<int32_t>(read_le(f,4));
            if(expect[c]>expect[best]) best=c;
        }
#ifdef TEST_CLASSIFY
        ap_uint<3> p=0;
        SNNClassify(input,p);
        if(p.to_uint()!=static_cast<unsigned>(best+1)) {
            std::fprintf(stderr,"Window %u: got class %u, expected %d\n",n,p.to_uint(),best+1); return 1;
        }
#else
        SNN(input,output);
        if(output.empty()) return 1;
        const snn::Result result=output.read();
        if(ap_uint<8>(result.range(167,160)).to_uint()!=static_cast<unsigned>(best)) return 1;
        for(int c=0;c<5;++c) {
            int32_t actual=ap_int<32>(result.range(32*c+31,32*c)).to_int();
            if(actual!=expect[c]) {
                std::fprintf(stderr,"Window %u class %d: got %d, expected %d\n",n,c,actual,expect[c]); return 1;
            }
        }
#endif
        if(!input.empty() || !output.empty()) return 1;
    }
    if(std::fgetc(f)!=EOF || std::ferror(f)) return 2;
    std::fclose(f);
    std::printf("PASS: %u windows, %u class outputs, %u raw scores (%s)\n",n,n,classify ? 0 : 5*n,classify ? "SNNClassify" : "SNN");
}
