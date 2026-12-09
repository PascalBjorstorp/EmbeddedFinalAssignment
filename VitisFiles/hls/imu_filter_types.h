#ifndef IMU_FILTER_TYPES_H
#define IMU_FILTER_TYPES_H

#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

// Shared by FIR_lowpass and IIR_lowpass: the 96 bit sample word, the capture of one sample per rising edge of activate,
// the lane packing, the DSP48 multiplier and the rounding of the filter result to 16 bit.
namespace imu_filter {

constexpr int channel_count = 6;
constexpr int sample_bits = 16;
using word_t = ap_uint<channel_count * sample_bits>;
using sample_t = ap_int<sample_bits>;

// Puts data_in into the FIFO once per rising edge of activate. The wire has no backpressure, so a sample that finds the
// FIFO full is dropped.
inline void capture_activation(word_t data_in, bool activate, hls::stream<word_t> &samples) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    static bool previous_activate = false;
#pragma HLS RESET variable=previous_activate

    if (activate && !previous_activate) {
        // The wire interface has no backpressure. A full queue drops this sample.
        samples.write_nb(data_in);
    }
    previous_activate = activate;
}

// Splits the 96 bit word into the six signed 16 bit lanes. Fetcher bus lanes, from least to most significant:
// GX, GY, GZ, AX, AY, AZ.
inline void unpack(word_t input, sample_t samples[channel_count]) {
#pragma HLS INLINE
    for (int channel = 0; channel < channel_count; ++channel) {
#pragma HLS UNROLL
        const int low = channel * sample_bits;
        samples[channel].range(sample_bits - 1, 0) = input.range(low + sample_bits - 1, low);
    }
}

// Joins six lanes into the 96 bit word, the inverse of unpack.
inline word_t pack(const sample_t samples[channel_count]) {
#pragma HLS INLINE
    word_t output = 0;
    for (int channel = 0; channel < channel_count; ++channel) {
#pragma HLS UNROLL
        const int low = channel * sample_bits;
        output.range(low + sample_bits - 1, low) = samples[channel].range(sample_bits - 1, 0);
    }
    return output;
}

// One product on one DSP48E1 (25 x 18 bit signed, the wider operand first). The multiplier is pipelined (3 clocks), so it
// takes a new product every clock. Wider products are built from slices of the operands, see the filter cores.
inline ap_int<43> multiply(ap_int<25> a, ap_int<18> b) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    ap_int<43> product = a * b;
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
    return product;
}

// Rounds a fixed point filter result with `fraction` fractional bits to a 16 bit sample: half away from zero, saturating
// at -32768 and 32767. This is quantize() in PCFiles/dataset/prepareDataset.py (training data) and filterFixed.py. A
// negative value gets half - 1 added instead of half, which moves its ties away from zero with the same single adder.
template <int fraction, int width>
inline sample_t round_to_sample(ap_int<width> value) {
#pragma HLS INLINE
    constexpr int min_sample = -(1 << (sample_bits - 1));
    constexpr int max_sample = (1 << (sample_bits - 1)) - 1;
    const ap_int<width + 1> half = ap_int<width + 1>(1) << (fraction - 1);
    const ap_int<width + 1> biased = ap_int<width + 1>(value) + half - (value < 0 ? 1 : 0);
    const ap_int<width + 1 - fraction> whole = biased >> fraction;
    if (whole < min_sample) {
        return min_sample;
    }
    if (whole > max_sample) {
        return max_sample;
    }
    return whole;
}

} // namespace imu_filter

#endif
