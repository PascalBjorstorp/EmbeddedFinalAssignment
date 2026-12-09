#include "snn.h"
#include "snn_weights.h"
#include <climits>

// Keep four output neurons in parallel. Widen only the second layer further.
#ifndef SNN_L1_FEATURE_PAR
#define SNN_L1_FEATURE_PAR 4
#endif
#if SNN_L1_FEATURE_PAR != 4 && SNN_L1_FEATURE_PAR != 8
#error SNN_L1_FEATURE_PAR must be 4 or 8
#endif

namespace {
constexpr int hidden = 32;
constexpr int taps = 7;
constexpr int lanes = 4;
static_assert(hidden % lanes == 0, "Process a whole group of output lanes.");

template <int shift, int width>
ap_int<width - shift + 1> round_even(ap_int<width> value) {
#pragma HLS INLINE
    // Arithmetic shift gives the floor even for a negative input. The discarded
    // bits are its nonnegative remainder. At a tie, increment an odd floor.
    constexpr unsigned half = 1U << (shift - 1);
    const ap_uint<shift> remainder = value.range(shift - 1, 0);
    const ap_int<width - shift> floor = value >> shift;
    return floor + (remainder > half || (remainder == half && floor[0]));
}

template <int width>
int32_t sat32(ap_int<width> value) {
#pragma HLS INLINE
    if (value > INT32_MAX) return INT32_MAX;
    if (value < INT32_MIN) return INT32_MIN;
    return static_cast<int32_t>(value);
}

template <uint16_t beta_q15>
ap_int<22> membrane_leak(int16_t state_q8) {
#pragma HLS INLINE
    if (beta_q15 == 28824) {
        // 28824 / 2048 = 3603 / 256, and 3603 = 7 * 512 + 19.
        // Do the full shift-and-add product before rounding.
        const ap_int<19> state = state_q8;
        const ap_int<19> high = (state << 3) - state;
        const ap_int<21> wide_state = state_q8;
        const ap_int<21> x16 = wide_state << 4;
        const ap_int<21> x2 = wide_state << 1;
        // Carry-save addition for 16*v + 2*v + v. Keep the bitwise form so
        // the compiler does not recombine the shifted terms into a multiplier.
        const ap_int<21> partial = x16 ^ x2 ^ wide_state;
        const ap_int<21> carry = ((x16 & x2) | ((x16 ^ x2) & wide_state)) << 1;
        const ap_int<21> low = partial + carry;
        const ap_int<28> product = (ap_int<28>(high) << 9) + low;
        return round_even<8>(product);
    }

    const ap_int<32> product = ap_int<16>(state_q8) * ap_uint<16>(beta_q15);
#pragma HLS BIND_OP variable=product op=mul impl=fabric latency=3
    return round_even<11>(product);
}

template <uint16_t beta_q15>
bool lif(int32_t drive_q12, int16_t &state_q8, int16_t threshold_q12) {
#pragma HLS INLINE
    const auto leak_q12 = membrane_leak<beta_q15>(state_q8);
    const ap_int<33> next_q12 = ap_int<33>(drive_q12) + leak_q12;
    const auto rounded_q8 = round_even<4>(next_q12);
    const int16_t next_q8 = rounded_q8 > INT16_MAX ? INT16_MAX :
                           rounded_q8 < INT16_MIN ? INT16_MIN : rounded_q8.to_int();
    const bool fire = static_cast<int32_t>(next_q8) * 16 >= threshold_q12;
    state_q8 = fire ? 0 : next_q8;
    return fire;
}

template <int N>
struct SumPartials {
    static ap_int<24> run(const ap_int<24>* x) {
#pragma HLS INLINE
        return SumPartials<N/2>::run(x) + SumPartials<N/2>::run(x+N/2);
    }
};
template <>
struct SumPartials<1> {
    static ap_int<24> run(const ap_int<24>* x) {
#pragma HLS INLINE
        return x[0];
    }
};

template <int inputs, uint16_t beta_q15, int FeaturePar>
uint32_t conv_tick(uint32_t spikes, uint32_t history[taps], int16_t states[hidden],
                   const int16_t weights[hidden][inputs * taps], const int32_t bias[hidden],
                   int16_t threshold) {
#pragma HLS INLINE
    for (int tap = 0; tap < taps - 1; ++tap) {
#pragma HLS UNROLL
        history[tap] = history[tap + 1];
    }
    // PyTorch causal cross-correlation stores the current tick at the last tap.
    history[taps - 1] = spikes;

    ap_uint<inputs * taps> active_features = 0;
    for (int input = 0; input < inputs; ++input) {
#pragma HLS UNROLL
        for (int tap = 0; tap < taps; ++tap) {
#pragma HLS UNROLL
            active_features[input * taps + tap] = (history[tap] >> input) & 1U;
        }
    }

    uint32_t output = 0;
    for (int group = 0; group < hidden; group += lanes) {
        // A 24-bit signed sum can hold all 224 gated 16-bit weights.
        // Each unrolled feature accumulates independently so the recurrence is
        // still one adder deep. Combine the exact partial sums after the loop.
        static_assert((inputs * taps) % FeaturePar == 0, "Whole feature blocks.");
        ap_int<24> partial[lanes][FeaturePar];
#pragma HLS ARRAY_PARTITION variable=partial complete dim=0
        for (int lane = 0; lane < lanes; ++lane) {
#pragma HLS UNROLL
            for (int p = 0; p < FeaturePar; ++p) {
#pragma HLS UNROLL
                partial[lane][p] = 0;
            }
        }
        ap_uint<inputs * taps> remaining = active_features;
        FeatureBlocks: for (int block = 0; block < (inputs * taps) / FeaturePar; ++block) {
#pragma HLS LOOP_FLATTEN off
#pragma HLS PIPELINE II=1
            for (int lane = 0; lane < lanes; ++lane) {
#pragma HLS UNROLL
                for (int p = 0; p < FeaturePar; ++p) {
#pragma HLS UNROLL
                    const bool active = remaining[p];
                    const int16_t w = weights[group + lane][block * FeaturePar + p];
                    partial[lane][p] += active ? w : 0;
                }
            }
            remaining >>= FeaturePar;
        }
        for (int lane = 0; lane < lanes; ++lane) {
#pragma HLS UNROLL
            const int neuron = group + lane;
            const ap_int<24> dot = SumPartials<FeaturePar>::run(partial[lane]);
            const int32_t drive = sat32(ap_int<33>(dot) + bias[neuron]);
            if (lif<beta_q15>(drive, states[neuron], threshold)) {
                output |= UINT32_C(1) << neuron;
            }
        }
    }
    return output;
}
void encode_and_layer0(hls::stream<snn::Sample>& samples,
                       hls::stream<uint32_t>& spikes0) {
#pragma HLS INLINE off
    using namespace snn;
    using namespace snn_weights;
#pragma HLS ARRAY_PARTITION variable=layer_0_weight_q12 cyclic factor=4 dim=1
#pragma HLS ARRAY_RESHAPE variable=layer_0_weight_q12 cyclic factor=4 dim=2
    uint16_t encoder[encoder_channels] = {};
    uint32_t history[taps] = {};
    int16_t states[hidden] = {};
#pragma HLS ARRAY_PARTITION variable=encoder complete
#pragma HLS ARRAY_PARTITION variable=history complete
#pragma HLS ARRAY_PARTITION variable=states cyclic factor=4
    EncodeRows: for (int row = 0; row < window_samples; ++row) {
        const Sample x = samples.read();
        EncodeTicks: for (int t = 0; t < ticks_per_sample; ++t) {
            const uint16_t s = encode_tick(x, encoder);
            spikes0.write(conv_tick<encoder_channels, layer_0_beta_q15, 4>(
                s, history, states, layer_0_weight_q12, layer_0_bias_q12, layer_0_threshold_q12));
        }
    }
}

void layer1(hls::stream<uint32_t>& spikes0, hls::stream<uint32_t>& spikes1) {
#pragma HLS INLINE off
    using namespace snn;
    using namespace snn_weights;
#pragma HLS ARRAY_PARTITION variable=layer_1_weight_q12 cyclic factor=4 dim=1
#if SNN_L1_FEATURE_PAR == 8
#pragma HLS ARRAY_RESHAPE variable=layer_1_weight_q12 cyclic factor=8 dim=2
#else
#pragma HLS ARRAY_RESHAPE variable=layer_1_weight_q12 cyclic factor=4 dim=2
#endif
    uint32_t history[taps] = {};
    int16_t states[hidden] = {};
#pragma HLS ARRAY_PARTITION variable=history complete
#pragma HLS ARRAY_PARTITION variable=states cyclic factor=4
    Layer1Ticks: for (int t = 0; t < window_samples * ticks_per_sample; ++t) {
        const uint32_t s = spikes0.read();
        spikes1.write(conv_tick<hidden, layer_1_beta_q15, SNN_L1_FEATURE_PAR>(
            s, history, states, layer_1_weight_q12, layer_1_bias_q12, layer_1_threshold_q12));
    }
}

void integrate(hls::stream<uint32_t>& spikes1, int32_t scores[snn::classes]) {
#pragma HLS INLINE off
    using namespace snn;
    using namespace snn_weights;
#pragma HLS ARRAY_PARTITION variable=layer_2_weight_q12 complete dim=1
    ap_int<41> sums[classes];
#pragma HLS ARRAY_PARTITION variable=sums complete
    for (int c = 0; c < classes; ++c) {
#pragma HLS UNROLL
        sums[c] = 0;
    }
    IntegrateTicks: for (int t = 0; t < window_samples * ticks_per_sample; ++t) {
        const uint32_t s = spikes1.read();
        ap_int<21> dot[classes];
#pragma HLS ARRAY_PARTITION variable=dot complete
        for (int c = 0; c < classes; ++c) {
#pragma HLS UNROLL
            dot[c] = 0;
        }
        ReadoutFeatures: for (int i = 0; i < hidden; ++i) {
#pragma HLS LOOP_FLATTEN off
#pragma HLS PIPELINE II=1
            const bool active = (s >> i) & 1U;
            for (int c = 0; c < classes; ++c) {
#pragma HLS UNROLL
                dot[c] += active ? static_cast<int32_t>(layer_2_weight_q12[c][i]) : 0;
            }
        }
        for (int c = 0; c < classes; ++c) {
#pragma HLS UNROLL
            const int32_t drive = sat32(ap_int<33>(dot[c]) + layer_2_bias_q12[c]);
            sums[c] += drive;
        }
    }
    for (int c = 0; c < classes; ++c) {
        scores[c] = sat32(sums[c]);
    }
}

void infer(hls::stream<snn::Sample>& samples, int32_t scores[snn::classes]) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<uint32_t> spikes0, spikes1;
#pragma HLS STREAM variable=spikes0 depth=8
#pragma HLS STREAM variable=spikes1 depth=8
    encode_and_layer0(samples, spikes0);
    layer1(spikes0, spikes1);
    integrate(spikes1, scores);
}

unsigned argmax(const int32_t scores[snn::classes]) {
#pragma HLS INLINE
    int32_t best = INT32_MIN;
    unsigned winner = 0;
    for (int c = 0; c < snn::classes; ++c) {
        if (scores[c] > best) {
            best = scores[c];
            winner = c;
        }
    }
    return winner;
}
}  // namespace

// Keep the full integer score interface for golden-vector verification.
void SNN(hls::stream<snn::Sample> &samples, hls::stream<snn::Result> &results) {
#pragma HLS INTERFACE axis port=samples
#pragma HLS INTERFACE axis port=results
#pragma HLS INTERFACE ap_ctrl_hs port=return
    int32_t scores[snn::classes];
#pragma HLS ARRAY_PARTITION variable=scores complete
    infer(samples, scores);

    snn::Result packed = 0;
    for (int c = 0; c < snn::classes; ++c) {
        packed.range(32 * c + 31, 32 * c) = ap_int<32>(scores[c]);
    }
    packed.range(167, 160) = argmax(scores);
    results.write(packed);
}

void SNNClassify(hls::stream<snn::Sample> &samples, ap_uint<3> &prediction) {
#pragma HLS INTERFACE axis port=samples
#pragma HLS INTERFACE ap_vld port=prediction
#pragma HLS INTERFACE ap_ctrl_none port=return
    int32_t scores[snn::classes];
#pragma HLS ARRAY_PARTITION variable=scores complete
    infer(samples, scores);
    prediction = argmax(scores) + 1U;
}
