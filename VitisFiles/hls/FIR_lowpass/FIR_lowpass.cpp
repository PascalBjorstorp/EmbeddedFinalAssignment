#include "../FIR_coefficients.h"
#include "../imu_filter_types.h"
#include <etc/ap_utils.h>

namespace {

using namespace imu_filter;

constexpr int middle_tap = BL / 2;
static_assert(BL == 261, "Expected the 261-tap symmetric FIR export");
using pair_t = ap_int<sample_bits + 1>;
using index_t = ap_uint<9>;

arithmetic_t filter_channel(sample_t history[BL], int head, int valid_samples) {
#pragma HLS INLINE
    arithmetic_t sum = 0.0;
    int near_index = head;
    int far_index = head == BL - 1 ? 0 : head + 1;

    SymmetricPairs: for (int tap = 0; tap < middle_tap; ++tap) {
#pragma HLS PIPELINE off
        const int far_tap = BL - 1 - tap;
        const pair_t near_sample = tap < valid_samples ? pair_t(history[near_index]) : pair_t(0);
        const pair_t far_sample = far_tap < valid_samples ? pair_t(history[far_index]) : pair_t(0);
        const pair_t pair_sum = near_sample + far_sample;
        sum += static_cast<coefficient_t>(B[tap]) * pair_sum.to_double();

        near_index = near_index == 0 ? BL - 1 : near_index - 1;
        far_index = far_index == BL - 1 ? 0 : far_index + 1;
    }

    const arithmetic_t center = middle_tap < valid_samples ? history[near_index].to_double() : 0.0;
    return sum + static_cast<coefficient_t>(B[middle_tap]) * center;
}

void filter_sample(hls::stream<word_t> &samples, word_t &data_out, volatile bool &data_ready) {
#pragma HLS INLINE off
    static sample_t history[channel_count][BL];
    static index_t write_head = 0;
    static index_t valid_samples = 0;
#pragma HLS BIND_STORAGE variable=history type=ram_2p impl=bram
#pragma HLS RESET variable=history off
#pragma HLS RESET variable=write_head
#pragma HLS RESET variable=valid_samples

    {
#pragma HLS PROTOCOL fixed
        data_ready = false;
        ap_wait();
    }

    const word_t captured = samples.read();
    sample_t input_channels[channel_count];
    sample_t output_channels[channel_count];
#pragma HLS ARRAY_PARTITION variable=input_channels complete
#pragma HLS ARRAY_PARTITION variable=output_channels complete
    unpack(captured, input_channels);
    const int head = write_head.to_int();
    const int previous_count = valid_samples.to_int();
    const int count = previous_count < BL ? previous_count + 1 : BL;

    Channels: for (int channel = 0; channel < channel_count; ++channel) {
#pragma HLS PIPELINE off
#pragma HLS ALLOCATION operation instances=dmul limit=1
#pragma HLS ALLOCATION operation instances=dadd limit=1
        history[channel][head] = input_channels[channel];
        output_channels[channel] = quantize(filter_channel(history[channel], head, count));
    }

    write_head = head == BL - 1 ? 0 : head + 1;
    valid_samples = count;
    const word_t result = pack(output_channels);
    {
#pragma HLS PROTOCOL fixed
        data_out = result;
        data_ready = true;
        ap_wait();
        data_ready = false;
        ap_wait();
    }
}

} // namespace

void FIR_lowpass(imu_filter::word_t data_in, bool activate,
                 imu_filter::word_t &data_out, volatile bool &data_ready) {
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS INTERFACE ap_none port=data_in
#pragma HLS INTERFACE ap_none port=activate
#pragma HLS INTERFACE ap_none port=data_out register
#pragma HLS INTERFACE ap_none port=data_ready register
#pragma HLS DATAFLOW disable_start_propagation

    static hls::stream<imu_filter::word_t> samples;
#pragma HLS STREAM variable=samples depth=2
    imu_filter::capture_activation(data_in, activate, samples);
    filter_sample(samples, data_out, data_ready);
}
