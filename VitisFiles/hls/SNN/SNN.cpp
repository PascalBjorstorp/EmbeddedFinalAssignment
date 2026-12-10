#include "snn.h"
#include "direct_weights.h"
#include <climits>

namespace {
constexpr int N=40, D=294;
static_assert(D == snn::window_samples*snn::ticks_per_sample && snn::channels==6
              && snn::classes==5, "Input/output contract changed");
using Spikes=uint64_t; // Low 40 bits are used.
using namespace direct_weights;

template<int Bits> inline int64_t round_even(int64_t x) {
#pragma HLS INLINE
    // Arithmetic shift maps negative inputs to floor, including negative ties.
    const int64_t q=x >> Bits;
    const unsigned r=static_cast<uint64_t>(x) & ((1U << Bits)-1U);
    constexpr unsigned mid=1U << (Bits-1);
    return q + (r>mid || (r==mid && (q&1)));
}
inline int32_t sat32(int64_t v) {
#pragma HLS INLINE
    return v>INT32_MAX ? INT32_MAX : v<INT32_MIN ? INT32_MIN : static_cast<int32_t>(v);
}
template<int L> inline bool step(int32_t v,int16_t& state) {
#pragma HLS INLINE
    const int32_t product=static_cast<int32_t>(state)*beta[L];
    const int64_t s=round_even<4>(static_cast<int64_t>(v)+round_even<11>(product));
    const int16_t q=s>INT16_MAX ? INT16_MAX : s<INT16_MIN ? INT16_MIN : static_cast<int16_t>(s);
    const bool spike=static_cast<int>(q)*16>=threshold[L];
    state=spike ? 0 : q;
    return spike;
}

void first(hls::stream<snn::Sample>& samples,hls::stream<Spikes>& out) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=a_w cyclic factor=4 dim=1
    int16_t hist[9][6]={}, state[N]={};
#pragma HLS ARRAY_PARTITION variable=hist complete dim=0
#pragma HLS ARRAY_PARTITION variable=state cyclic factor=4
    snn::Sample sample=0;
    for(int t=0;t<D;++t) {
        if ((t&1)==0) sample=samples.read();
        for(int k=0;k<8;++k) {
#pragma HLS UNROLL
            for(int j=0;j<6;++j) {
#pragma HLS UNROLL
                hist[k][j]=hist[k+1][j];
            }
        }
        for(int j=0;j<6;++j) {
#pragma HLS UNROLL
            const int lane=(j+3)%6; // AX,AY,AZ,GX,GY,GZ model order.
            const ap_int<16> field=sample.range(16*lane+15,16*lane);
            hist[8][j]=field.to_int();
        }
        Spikes s=0;
        for(int g=0;g<N;g+=4) {
            // A 27-term sum of signed 16-by-16 products fits in 36 bits.
            ap_int<36> dot[4]={0, 0, 0, 0};
#pragma HLS ARRAY_PARTITION variable=dot complete
            for(int f=0;f<27;++f) {
#pragma HLS PIPELINE II=1
                const int16_t x=hist[f/3][f%3+(g>=20 ? 3 : 0)];
                for(int l=0;l<4;++l) {
#pragma HLS UNROLL
                    const int32_t product=static_cast<int32_t>(x)*a_w[g+l][f];
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
                    const ap_int<36> sum = dot[l] + product;
#pragma HLS BIND_OP variable=sum op=add impl=fabric
                    dot[l] = sum;
                }
            }
            unsigned mask=0;
            for(int l=0;l<4;++l) {
#pragma HLS UNROLL
                if(step<0>(sat32(round_even<12>(dot[l].to_int64())+a_b[g+l]),state[g+l])) mask|=1U<<l;
            }
            s|=static_cast<Spikes>(mask)<<g;
        }
        out.write(s);
    }
}

template<int K,int Q,int L,int O,int F>
void spike_layer(hls::stream<Spikes>& src,hls::stream<Spikes>& dst,
                 const int16_t (&w)[N][N*K],const int32_t (&b)[N]) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=w cyclic factor=O dim=1
#pragma HLS ARRAY_PARTITION variable=w cyclic factor=F dim=2
    static_assert(N%O==0 && N%F==0,"Exact tiling required");
    constexpr int H=1+(K-1)*Q;
    constexpr int groups = N/O;
    constexpr int feature_groups = K*N/F;
    static_assert(groups < 32 && feature_groups <= 128,
                  "Tile counters and signed 23-bit partial sums must fit");
    Spikes history[H]={};
#pragma HLS ARRAY_PARTITION variable=history complete
    int16_t state[N]={};
#pragma HLS ARRAY_PARTITION variable=state cyclic factor=O
    for(int t=0;t<D;++t) {
        for(int h=0;h<H-1;++h) {
#pragma HLS UNROLL
            history[h]=history[h+1];
        }
        history[H-1]=src.read();
        // Save the completed dot products so the LIF update stays outside
        // the accumulation pipeline and its feedback path.
        int32_t drives[groups][O];
#pragma HLS ARRAY_PARTITION variable=drives complete dim=2
        ap_int<23> partial[O][F];
#pragma HLS ARRAY_PARTITION variable=partial complete dim=0
        ap_uint<(groups < 16 ? 4 : 5)> group = 0;
        ap_uint<7> feature = 0;
        for (int tile = 0; tile < groups * feature_groups; ++tile) {
#pragma HLS LOOP_FLATTEN off
#pragma HLS PIPELINE II=1
            // Advance the feature counter with a compare and increment in
            // parallel so the rollover does not feed the incrementer.
            const bool last = feature == feature_groups - 1;
            const bool first_feature = feature == 0;
            const int f = feature.to_uint() * F;
            const Spikes tap = history[(f/N)*Q];
            for (int l = 0; l < O; ++l) {
#pragma HLS UNROLL
                int32_t dot = 0;
                for (int j = 0; j < F; ++j) {
#pragma HLS UNROLL
                    const bool active = ((tap >> ((f%N)+j)) & 1U) != 0;
                    const int16_t weight = active ? w[group.to_uint()*O+l][f+j] : 0;
                    const ap_int<23> prior = first_feature ? ap_int<23>(0) : partial[l][j];
                    const ap_int<23> next = prior + weight;
                    partial[l][j] = next;
                    dot += next.to_int();
                }
                if (last) drives[group.to_uint()][l] = dot;
            }
            group += last;
            feature = last ? ap_uint<7>(0) : ap_uint<7>(feature + 1);
        }
        Spikes s = 0;
        for (int g = 0; g < groups; ++g) {
#pragma HLS LOOP_FLATTEN off
#pragma HLS PIPELINE II=1
            unsigned mask = 0;
            for (int l = 0; l < O; ++l) {
#pragma HLS UNROLL
                const int neuron = g*O+l;
                const int32_t drive = sat32(static_cast<int64_t>(drives[g][l])+b[neuron]);
                if (step<L>(drive,state[neuron])) mask |= 1U << l;
            }
            s |= static_cast<Spikes>(mask) << (g*O);
        }
        dst.write(s);
    }
}

void readout(hls::stream<Spikes>& src,int32_t scores[5]) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=o_w complete dim=1
    int64_t sums[5]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
    for(int t=0;t<D;++t) {
        const Spikes s=src.read();
        int32_t dot[5]={};
#pragma HLS ARRAY_PARTITION variable=dot complete
        for(int j=0;j<N;++j) {
#pragma HLS LOOP_FLATTEN off
#pragma HLS PIPELINE II=1
            for(int c=0;c<5;++c) {
#pragma HLS UNROLL
                dot[c]+=((s>>j)&1U) ? o_w[c][j] : 0;
            }
        }
        for(int c=0;c<5;++c) {
#pragma HLS UNROLL
            sums[c]+=sat32(static_cast<int64_t>(dot[c])+o_b[c]);
        }
    }
    for(int c=0;c<5;++c) {
#pragma HLS UNROLL
        scores[c]=sat32(sums[c]);
    }
}

void infer(hls::stream<snn::Sample>& samples,int32_t scores[5]) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<Spikes> a,b,c;
#pragma HLS STREAM variable=a depth=8
#pragma HLS STREAM variable=b depth=8
#pragma HLS STREAM variable=c depth=8
    first(samples,a);
    spike_layer<1,1,1,2,4>(a,b,b_w,b_b);
    spike_layer<7,3,2,8,4>(b,c,c_w,c_b);
    readout(c,scores);
}
ap_uint<3> winner(const int32_t scores[5]) {
    // Keep comparisons between fixed lanes and prefer the lower index on ties.
    const bool class1 = scores[1] > scores[0];
    const bool class3 = scores[3] > scores[2];
    const int32_t best01 = class1 ? scores[1] : scores[0];
    const int32_t best23 = class3 ? scores[3] : scores[2];
    const bool upper_pair = best23 > best01;
    const int32_t best03 = upper_pair ? best23 : best01;
    const ap_uint<3> first_four = upper_pair ? (class3 ? 3 : 2) : (class1 ? 1 : 0);
    return scores[4] > best03 ? ap_uint<3>(4) : first_four;
}
}

void SNN(hls::stream<snn::Sample>& samples,hls::stream<snn::Result>& results) {
#pragma HLS INTERFACE axis port=samples
#pragma HLS INTERFACE axis port=results
#pragma HLS INTERFACE ap_ctrl_hs port=return
    int32_t scores[5];
#pragma HLS ARRAY_PARTITION variable=scores complete
    infer(samples,scores);
    snn::Result packed=0;
    for(int c=0;c<5;++c) packed.range(32*c+31,32*c)=ap_int<32>(scores[c]);
    packed.range(167,160)=winner(scores);
    results.write(packed);
}

void SNNClassify(hls::stream<snn::Sample>& samples,ap_uint<3>& prediction) {
#pragma HLS INTERFACE axis port=samples
#pragma HLS INTERFACE ap_vld port=prediction
#pragma HLS INTERFACE ap_ctrl_none port=return
    int32_t scores[5];
#pragma HLS ARRAY_PARTITION variable=scores complete
    infer(samples,scores);
    prediction=winner(scores)+1U;
}
