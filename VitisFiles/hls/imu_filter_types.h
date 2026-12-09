#ifndef IMU_FILTER_TYPES_H
#define IMU_FILTER_TYPES_H

#include <ap_int.h>
#include <hls_stream.h>

// Shared by FIR_lowpass and IIR_lowpass: the 96 bit sample word, sample capture, lane packing and the final rounding.
namespace imu_filter {

constexpr int channel_count = 6;
constexpr int sample_bits = 16;
using word_t = ap_uint<channel_count * sample_bits>;
using sample_t = ap_int<sample_bits>;

// Puts data_in into the FIFO once per rising edge of activate (no backpressure: dropped if the FIFO is full).
inline void capture_activation(word_t data_in, bool activate, hls::stream<word_t> &samples) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    static bool previous_activate = false;
#pragma HLS RESET variable=previous_activate

    if (activate && !previous_activate) samples.write_nb(data_in);
    previous_activate = activate;
}

// Splits the 96 bit word into six int16 lanes, LSB first: GX, GY, GZ, AX, AY, AZ.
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

// One product on one DSP48E1 (25 x 18 bit signed, the wider operand first), pipelined (3 clocks): a new product every
// clock. Wider products are built from slices of the operands, see the filter cores.
inline ap_int<43> multiply(ap_int<25> a, ap_int<18> b) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    ap_int<43> product = a * b;
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
    return product;
}

// Rounds a result with `fraction` fractional bits to int16, half away from zero, saturating (quantize() of
// prepareDataset.py and filterFixed.py). Negative values add half - 1, so one adder rounds both signs.
template <int fraction, int width>
inline sample_t round_to_sample(ap_int<width> value) {
#pragma HLS INLINE
    constexpr int min_sample = -(1 << (sample_bits - 1));
    constexpr int max_sample = (1 << (sample_bits - 1)) - 1;
    const ap_int<width + 1> half = ap_int<width + 1>(1) << (fraction - 1);
    const ap_int<width + 1> biased = ap_int<width + 1>(value) + half - (value < 0 ? 1 : 0);
    const ap_int<width + 1 - fraction> whole = biased >> fraction;
    return whole < min_sample ? sample_t(min_sample) : whole > max_sample ? sample_t(max_sample) : sample_t(whole);
}

} // namespace imu_filter

#endif
