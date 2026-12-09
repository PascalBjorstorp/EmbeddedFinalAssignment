// FIR_lowpass: causal 261 tap linear-phase low-pass filter for the six IMU lanes.
//
//   data_in, activate --> capture_activation --> samples (FIFO, depth 2) --> filter_sample --> data_out, data_ready
//
// WHAT IT COMPUTES
//   y[n] = sum over k = 0..260 of B[k] * x[n-k], one filter per lane, with x = 0 before the first sample.
//   B (FIR_coefficients.h, designed in MATLAB) is symmetric, so the taps are added in pairs: B[k] * (x[n-k] + x[n-260+k])
//   for k = 0..129, then the centre tap B[130] * x[n-130]. That is 131 products per lane instead of 261. The group delay
//   is 130 samples.
//
// INTERFACE (ap_ctrl_none: runs free after reset)
//   data_in    96 bit, six signed 16 bit lanes, least to most significant: GX, GY, GZ, AX, AY, AZ (Q6)
//   activate   a rising edge takes data_in as one new sample; there is no backpressure, so a sample that arrives
//              while the FIFO is full is dropped
//   data_out   the six filtered lanes in the same layout, held until the next sample
//   data_ready one clock high when data_out holds the result for the last sample
//
// NUMBER FORMATS
//   Samples are 16 bit integers. The sum is IEEE double, in the order of the loop below (this order is part of the
//   contract: PCFiles/dataset/filterVectors.py repeats it). The result is rounded half away from zero to 16 bit with
//   saturation (quantize() in imu_filter_types.h), so the outputs are the integers of the training data.
//
// TIMING
//   About 18,200 clocks per sample (csynth). Samples come about every 1.28 ms, which is 160,000 clocks at 125 MHz.
//
// C SIMULATION
//   tb_FIR_lowpass.cpp replays test_data/fir_in.txt and compares with test_data/fir_expected.txt (regenerate both with
//   PCFiles/dataset/filterVectors.py after the coefficients change).
#include "../FIR_coefficients.h"
#include "../imu_filter_types.h"
#include <etc/ap_utils.h>

namespace {

using namespace imu_filter;

// ============================================================ SIZES
constexpr int middle_tap = BL / 2;
static_assert(BL == 261, "Expected the 261-tap symmetric FIR export");
using pair_t = ap_int<sample_bits + 1>;  // x[n-k] + x[n-260+k] needs one bit more than a sample
using index_t = ap_uint<9>;              // ring buffer position, 0..260

// ============================================================ ONE LANE
// The filter output for one lane. history is the ring buffer of the last BL samples of the lane, head is the position of
// the newest one, valid_samples is how many entries are real samples (the buffer is not cleared by reset, so entries
// that are not valid yet count as zero). near_index walks back from the newest sample, far_index forward from the oldest.
arithmetic_t filter_channel(sample_t history[BL], int head, int valid_samples) {
#pragma HLS INLINE
    arithmetic_t sum = 0.0;
    int near_index = head;
    int far_index = head == BL - 1 ? 0 : head + 1;

    // -------- SYMMETRIC PAIRS: B[tap] * (x[n-tap] + x[n-260+tap]) --------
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

    // -------- CENTRE TAP: B[130] * x[n-130] --------
    const arithmetic_t center = middle_tap < valid_samples ? history[near_index].to_double() : 0.0;
    return sum + static_cast<coefficient_t>(B[middle_tap]) * center;
}

// ============================================================ ONE SAMPLE
// Waits for one sample, filters the six lanes one after the other on a single multiplier and adder, and publishes the
// result with a one clock data_ready pulse.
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
    const int head = write_head.to_int();
    const int previous_count = valid_samples.to_int();
    const int count = previous_count < BL ? previous_count + 1 : BL;

    // -------- FILTER EACH LANE: store the new sample, then sum the taps --------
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
