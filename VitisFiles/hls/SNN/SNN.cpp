#include "snn.h"
#include "direct_weights.h"
#include <climits>

namespace {
constexpr int N=40, D=294;
static_assert(D == snn::window_samples*snn::ticks_per_sample && snn::channels==6
              && snn::classes==5, "Input/output contract changed");
using Spikes=ap_uint<40>;
using namespace direct_weights;

// Conservative absolute sum for each output neuron and each interleaved accumulator lane.
template<unsigned R,unsigned C>
constexpr unsigned weight_bound(const int16_t (&w)[R][C],unsigned stride=1) {
    unsigned bound=0;
    for(unsigned r=0;r<R;++r) for(unsigned lane=0;lane<stride;++lane) {
        unsigned sum=0;
        for(unsigned c=lane;c<C;c+=stride) sum+=w[r][c]<0 ? -int(w[r][c]) : int(w[r][c]);
        if(sum>bound) bound=sum;
    }
    return bound;
}
constexpr int signed_bits(unsigned bound) {
    int bits=1;
    while(bound) {++bits;bound>>=1;}
    return bits;
}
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
    static_assert(direct_weights::beta[L]==28824, "Update exact leak decomposition if beta changes");
    // 28824 = 32768 - 4096 + 128 + 32 - 8.
    const ap_int<31> x=state;
    const ap_int<31> hi=(x<<15)-(x<<12);
    const ap_int<31> lo=(x<<7)+(x<<5)-(x<<3);
    const int32_t product=(hi+lo).to_int();
    const int64_t s=round_even<4>(static_cast<int64_t>(v)+round_even<11>(product));
    const int16_t q=s>INT16_MAX ? INT16_MAX : s<INT16_MIN ? INT16_MIN : static_cast<int16_t>(s);
    const bool spike=static_cast<int>(q)*16>=threshold[L];
    state=spike ? 0 : q;
    return spike;
}

// Two neural ticks use the same physical sample. Adjacent taps on a
// repeated sample can be combined before inference, without rounding.
struct PairedWeights {
    int16_t v[2][40][15];
    constexpr PairedWeights():v{} {
        for(int p=0;p<2;++p) for(int n=0;n<40;++n)
            for(int k=0;k<5;++k) for(int c=0;c<3;++c) {
                const int h=p ? (k==0 ? 0 : 2*k-1) : 2*k;
                const bool pair=p ? k!=0 : k!=4;
                v[p][n][3*k+c]=a_w[n][3*h+c]+(pair ? a_w[n][3*(h+1)+c] : 0);
            }
    }
};
static_assert(weight_bound(a_w)<=32767, "Combined first-layer weights must fit int16_t");
static constexpr PairedWeights paired_weights{};
void first(hls::stream<snn::Sample>& samples,hls::stream<Spikes>& out) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=paired_weights.v cyclic factor=4 dim=2
    // Five physical samples cover the nine neural ticks of the first convolution.
    int16_t hist[5][6]={}, state[N]={};
#pragma HLS ARRAY_PARTITION variable=hist complete dim=0
#pragma HLS ARRAY_PARTITION variable=state cyclic factor=4
    for(int t=0;t<D;++t) {
        if ((t&1)==0) {
            const snn::Sample sample=samples.read();
            for(int k=0;k<4;++k) {
#pragma HLS UNROLL
                for(int j=0;j<6;++j) {
#pragma HLS UNROLL
                    hist[k][j]=hist[k+1][j];
                }
            }
            for(int j=0;j<6;++j) {
#pragma HLS UNROLL
                const int lane=(j+3)%6;
                const ap_int<16> field=sample.range(16*lane+15,16*lane);
                hist[4][j]=field.to_int();
            }
        }
        constexpr int W=signed_bits(weight_bound(a_w))+15;
        ap_int<W> dot[4];
#pragma HLS ARRAY_PARTITION variable=dot complete
        int32_t drives[10][4];
#pragma HLS ARRAY_PARTITION variable=drives complete dim=2
        ap_uint<4> f=0, g=0;
        for(int tile=0;tile<150;++tile) {
#pragma HLS LOOP_FLATTEN off
#pragma HLS PIPELINE II=1
            const int k=f.to_uint()/3;
            const int16_t x=hist[k][f.to_uint()%3+(g>=5 ? 3 : 0)];
            for(int l=0;l<4;++l) {
#pragma HLS UNROLL
                const int32_t product=static_cast<int32_t>(x)*paired_weights.v[t&1][4*g.to_uint()+l][f.to_uint()];
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
                const ap_int<W> sum=(f==0 ? ap_int<W>(0) : dot[l])+product;
#pragma HLS BIND_OP variable=sum op=add impl=fabric
                dot[l]=sum;
                if(f==14) drives[g.to_uint()][l]=sat32(round_even<12>(sum.to_int64())+a_b[4*g.to_uint()+l]);
            }
            const bool last=f==14;
            g+=last;
            f=last ? ap_uint<4>(0) : ap_uint<4>(f+1);
        }
        Spikes s=0;
        for(int group=0;group<10;++group) {
#pragma HLS PIPELINE II=1
            unsigned mask=0;
            for(int l=0;l<4;++l) {
#pragma HLS UNROLL
                if(step<0>(drives[group][l],state[4*group+l])) mask|=1U<<l;
            }
            s|=static_cast<Spikes>(mask)<<(4*group);
        }
        out.write(s);
    }
}

template<int K,int Q,int L,int O,int F>
void spike_layer(hls::stream<Spikes>& src,hls::stream<Spikes>& dst,
                 const int16_t (&w)[N][N*K],const int32_t (&b)[N]) {
#pragma HLS INLINE off
// Pack weights sharing the same tile address into wide ROM words.
#pragma HLS ARRAY_RESHAPE variable=w cyclic factor=O dim=1
#pragma HLS ARRAY_RESHAPE variable=w cyclic factor=F dim=2
    static_assert(N%O==0 && N%F==0,"Exact tiling required");
    constexpr int H=1+(K-1)*Q;
    constexpr int groups = N/O;
    constexpr int feature_groups = K*N/F;
    static_assert(groups < 32 && feature_groups <= 128,
                  "Tile counters and signed 23-bit partial sums must fit");
    // Circular history: startup taps outside the current window are zero.
    // Avoid a high-fanout reset of the complete history register bank.
    Spikes history[H];
#pragma HLS BIND_STORAGE variable=history type=ram_1p impl=lutram
    ap_uint<5> head = 0;
    int16_t state[N]={};
#pragma HLS ARRAY_PARTITION variable=state cyclic factor=O
    for(int t=0;t<D;++t) {
        history[head] = src.read();
        // Save the completed dot products so the LIF update stays outside
        // the accumulation pipeline and its feedback path.
        constexpr int W = signed_bits(L==1 ? weight_bound(b_w) : weight_bound(c_w));
        ap_int<W> drives[groups][O];
#pragma HLS ARRAY_PARTITION variable=drives complete dim=2
        constexpr int P = signed_bits(L==1 ? weight_bound(b_w,F) : weight_bound(c_w,F));
        ap_int<P> partial[O][F];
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
            const unsigned age = H-1-(f/N)*Q;
            const unsigned h = head.to_uint();
            const unsigned slot = h >= age ? h-age : h+H-age;
            const Spikes tap = t >= age ? history[slot] : Spikes(0);
            for (int l = 0; l < O; ++l) {
#pragma HLS UNROLL
                ap_int<W> dot = 0;
                for (int j = 0; j < F; ++j) {
#pragma HLS UNROLL
                    const bool active = ((tap >> ((f%N)+j)) & 1U) != 0;
                    const int16_t weight = active ? w[group.to_uint()*O+l][f+j] : 0;
                    const ap_int<P> prior = first_feature ? ap_int<P>(0) : partial[l][j];
                    const ap_int<P> next = prior + weight;
                    partial[l][j] = next;
                    dot += next;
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
                const int32_t drive = sat32(static_cast<int64_t>(drives[g][l].to_int())+b[neuron]);
                if (step<L>(drive,state[neuron])) mask |= 1U << l;
            }
            s |= static_cast<Spikes>(mask) << (g*O);
        }
        dst.write(s);
        head = head == H-1 ? ap_uint<5>(0) : ap_uint<5>(head+1);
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
    spike_layer<7,3,2,10,5>(b,c,c_w,c_b);
    readout(c,scores);
}
// Compare fixed lanes in separate registered stages. Strict greater-than
// preserves the lowest-index winner on ties.
struct Candidate {
    int32_t score;
    ap_uint<3> index;
};
Candidate select_best(Candidate a, Candidate b) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
#pragma HLS LATENCY min=2
    return b.score > a.score ? b : a;
}
ap_uint<3> winner(const int32_t scores[5]) {
#pragma HLS INLINE off
    const Candidate best01 = select_best({scores[0],0}, {scores[1],1});
    const Candidate best23 = select_best({scores[2],2}, {scores[3],3});
    const Candidate best03 = select_best(best01,best23);
    return select_best(best03,{scores[4],4}).index;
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
#pragma HLS INTERFACE ap_vld port=prediction register
#pragma HLS INTERFACE ap_ctrl_none port=return
    int32_t scores[5];
#pragma HLS ARRAY_PARTITION variable=scores complete
    infer(samples,scores);
    prediction=winner(scores);
}
