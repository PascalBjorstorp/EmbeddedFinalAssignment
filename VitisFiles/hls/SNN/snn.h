#ifndef IMU_SNN_H
#define IMU_SNN_H

#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

namespace snn {
constexpr int channels = 6;
constexpr int encoder_channels = 2 * channels;
constexpr int window_samples = 147;
constexpr int ticks_per_sample = 2;
constexpr int classes = 5;
constexpr int modulus = 12288;

using Sample = ap_uint<96>;
using Result = ap_uint<168>;

inline uint16_t encode_tick(const Sample &sample, uint16_t accum[encoder_channels]) {
    uint16_t spikes = 0;
    for (int axis = 0; axis < channels; ++axis) {
#pragma HLS UNROLL
        // The normalizer's physical lanes are GX,GY,GZ,AX,AY,AZ (low to high).
        const int lane = (axis + 3) % channels;
        const ap_int<16> field = sample.range(16 * lane + 15, 16 * lane);
        const int value = field.to_int();
        for (int sign = 0; sign < 2; ++sign) {
#pragma HLS UNROLL
            const int channel = 2 * axis + sign;
            // Widen before negating so the input code -32768 remains representable.
            const int signed_value = sign == 0 ? value : -value;
            const int increment = signed_value < 0 ? 0 : (signed_value > modulus ? modulus : signed_value);
            const int sum = accum[channel] + increment;
            const bool fire = sum >= modulus;
            accum[channel] = static_cast<uint16_t>(fire ? sum - modulus : sum);
            spikes |= static_cast<uint16_t>(fire) << channel;
        }
    }
    return spikes;
}
}  // namespace snn

// One transaction reads 147 packed Q12 samples and returns one result word.
void SNN(hls::stream<snn::Sample> &samples, hls::stream<snn::Result> &results);
void SNNClassify(hls::stream<snn::Sample> &samples, ap_uint<3> &prediction);

#endif
