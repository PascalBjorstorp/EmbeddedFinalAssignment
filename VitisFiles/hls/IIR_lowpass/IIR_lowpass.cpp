// IIR_lowpass: causal 6th order low-pass filter (three biquads) for the six IMU lanes.
//
//   data_in, activate --> capture_activation --> samples (FIFO, depth 2) --> filter_sample --> data_out, data_ready
//
// WHAT IT COMPUTES
//   Per lane, three second-order sections in series (IIR_coefficients.h, designed in MATLAB). Each section has its own
//   input gain NUM[2s][0] and runs in transposed direct form II:
//       scaled   = value * gain
//       filtered = scaled + z1
//       z1       = 2 * scaled - DEN[1] * filtered + z2        (numerator 1, 2, 1)
//       z2       = scaled     - DEN[2] * filtered
//   The export's last row is a fourth gain, currently one. The DC gain of the filter is one and the poles lie close to
//   the unit circle (radius about 0.97 to 0.99), so the arithmetic needs high precision.
//
// INTERFACE (ap_ctrl_none: runs free after reset)
//   data_in    96 bit, six signed 16 bit lanes, least to most significant: GX, GY, GZ, AX, AY, AZ (Q6)
//   activate   a rising edge takes data_in as one new sample; there is no backpressure, so a sample that arrives
//              while the FIFO is full is dropped
//   data_out   the six filtered lanes in the same layout, held until the next sample
//   data_ready one clock high when data_out holds the result for the last sample
//
// NUMBER FORMATS
//   Samples are 16 bit integers. Gains, coefficients and the section state are IEEE double, evaluated in the order of
//   the code below (this order is part of the contract: PCFiles/dataset/filterVectors.py repeats it). The result is
//   rounded half away from zero to 16 bit with saturation (quantize() in imu_filter_types.h), so the outputs are the
//   integers of the training data. The state of the sections is cleared by reset.
//
// TIMING
//   About 1,030 clocks per sample (csynth). Samples come about every 1.28 ms, which is 160,000 clocks at 125 MHz.
//
// C SIMULATION
//   tb_IIR_lowpass.cpp replays test_data/iir_in.txt and compares with test_data/iir_expected.txt (regenerate both with
//   PCFiles/dataset/filterVectors.py after the coefficients change).
#include "../IIR_coefficients.h"
#include "../imu_filter_types.h"
#include <etc/ap_utils.h>

namespace {

using namespace imu_filter;

// ============================================================ SIZES
constexpr int section_count = (MWSPT_NSEC - 1) / 2;
static_assert(MWSPT_NSEC == 7, "Expected three biquads interleaved with four gain rows");

// ============================================================ ONE LANE
// Passes one sample of one lane through the three sections. z1 and z2 are the state of the lane, one pair per section.
// Row 2s of NUM is the gain of section s, row 2s+1 holds its numerator and DEN its denominator.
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

// ============================================================ ONE SAMPLE
// Waits for one sample, filters the six lanes one after the other on a single multiplier and adder, and publishes the
// result with a one clock data_ready pulse.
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

#ifndef __SYNTHESIS__
    // C simulation runs capture_activation and this function one after the other, so a call without a new sample finds
    // the FIFO empty. In hardware the read below simply waits for the next sample.
    if (samples.empty()) return;
#endif
    const word_t captured = samples.read();
    sample_t input_channels[channel_count];
    sample_t output_channels[channel_count];
#pragma HLS ARRAY_PARTITION variable=input_channels complete
#pragma HLS ARRAY_PARTITION variable=output_channels complete
    unpack(captured, input_channels);

    // -------- FILTER EACH LANE --------
    Channels: for (int channel = 0; channel < channel_count; ++channel) {
#pragma HLS PIPELINE off
#pragma HLS ALLOCATION operation instances=dmul limit=1
#pragma HLS ALLOCATION operation instances=dadd limit=1
        const arithmetic_t value = input_channels[channel].to_double();
        output_channels[channel] = quantize(filter_channel(value, z1[channel], z2[channel]));
    }

    const word_t result = pack(output_channels);

    // -------- PUBLISH: data_out and data_ready high for one clock --------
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

// ============================================================ TOP
// capture_activation (imu_filter_types.h) turns each rising edge of activate into one FIFO entry; filter_sample runs
// as a dataflow process behind it.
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
