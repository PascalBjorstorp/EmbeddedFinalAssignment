#ifndef IMU_FILTER_TYPES_H
#define IMU_FILTER_TYPES_H

#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

// Shared by FIR_lowpass and IIR_lowpass: the 96 bit sample word, the capture of one sample per rising edge of activate,
// the lane packing and the rounding of the filter result to 16 bit.
namespace imu_filter {

constexpr int channel_count = 6;
constexpr int sample_bits = 16;
using word_t = ap_uint<channel_count * sample_bits>;
using sample_t = ap_int<sample_bits>;
using coefficient_t = double;
using arithmetic_t = double;
using state_t = double;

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

// Rounds a filter result to a 16 bit sample: half away from zero, saturating at -32768 and 32767. The same rule is
// quantize() in PCFiles/dataset/prepareDataset.py (training data) and testDataHandler.py (RTL replay).
inline sample_t quantize(arithmetic_t value) {
#pragma HLS INLINE
    constexpr int min_sample = -(1 << (sample_bits - 1));
    constexpr int max_sample = (1 << (sample_bits - 1)) - 1;
    if (value <= min_sample) {
        return min_sample;
    }
    if (value >= max_sample) {
        return max_sample;
    }

    // Measure the fraction before rounding so values just below a tie stay below it.
    const std::int16_t whole = static_cast<std::int16_t>(value);
    const arithmetic_t fraction = value - static_cast<arithmetic_t>(whole);
    if (fraction <= -0.5) {
        return whole - 1;
    }
    if (fraction >= 0.5) {
        return whole + 1;
    }
    return whole;
}

} // namespace imu_filter

#endif
