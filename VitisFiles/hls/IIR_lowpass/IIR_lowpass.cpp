#include "../IIR_coefficients.h"
#include "../imu_filter_types.h"
#include <etc/ap_utils.h>

namespace {

using namespace imu_filter;

constexpr int section_count = (MWSPT_NSEC - 1) / 2;
static_assert(MWSPT_NSEC == 7, "Expected three biquads interleaved with four gain rows");

arithmetic_t filter_channel(arithmetic_t value, state_t z1[section_count], state_t z2[section_count]) {
#pragma HLS INLINE
    Sections: for (int section = 0; section < section_count; ++section) {
#pragma HLS PIPELINE off
        const int row = 2 * section + 1;
        const arithmetic_t scaled = value * static_cast<coefficient_t>(NUM[row - 1][0]);
        const arithmetic_t filtered = static_cast<coefficient_t>(NUM[row][0]) * scaled + z1[section];
        z1[section] = static_cast<coefficient_t>(NUM[row][1]) * scaled
                    - static_cast<coefficient_t>(DEN[row][1]) * filtered + z2[section];
        z2[section] = static_cast<coefficient_t>(NUM[row][2]) * scaled
                    - static_cast<coefficient_t>(DEN[row][2]) * filtered;
        value = filtered;
    }

    // The export's last row is a fourth gain, currently unity.
    return value * static_cast<coefficient_t>(NUM[MWSPT_NSEC - 1][0]);
}

void filter_sample(hls::stream<word_t> &samples, word_t &data_out, volatile bool &data_ready) {
#pragma HLS INLINE off
    static state_t z1[channel_count][section_count] = {};
    static state_t z2[channel_count][section_count] = {};
#pragma HLS RESET variable=z1
#pragma HLS RESET variable=z2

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

    Channels: for (int channel = 0; channel < channel_count; ++channel) {
#pragma HLS PIPELINE off
#pragma HLS ALLOCATION operation instances=dmul limit=1
#pragma HLS ALLOCATION operation instances=dadd limit=1
        const arithmetic_t value = input_channels[channel].to_double();
        output_channels[channel] = quantize(filter_channel(value, z1[channel], z2[channel]));
    }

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

void IIR_lowpass(imu_filter::word_t data_in, bool activate,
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
