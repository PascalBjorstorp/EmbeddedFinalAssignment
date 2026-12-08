// Geometric gesture CNN: the 66 features of geometry_features.cpp in, class (idle, square, triangle, circle, stroke) out.
// The features are standardised and classified by a small CNN. The block only says which class the window is.
// CNN_geo/geometryCnnModel.py is the bit-exact integer model of this file and generates its constants header.
#include <ap_int.h>
#include <hls_stream.h>

#include "geometry_cnn_constants.h"

static const int FEATURE_POINTS = 16;                       // length of every network channel
static const int CHORD_CHANNELS = 4;                        // chord lags 1, 2, 4, 8
static const int FEATURE_CHANNELS = 6;                      // the four chord channels, length, closure
static const int FEATURE_VALUES = CHORD_CHANNELS * FEATURE_POINTS + 2;     // 66 values per window
static const int CONV_CHANNELS = 12;
static const int POOLED_VALUES = 60;                        // 12 channels x (4 averages + 1 maximum)
static const int HIDDEN_NEURONS = 16;
static const int CLASSES = 5;
static const int ACTIVATION_MAX = 16383;                    // activations are 14 bit unsigned

// Loops whose iterations do not overlap, and the loops of products (the multiply-accumulates): those take one product per clock.
#define SEQUENTIAL _Pragma("HLS PIPELINE off")
#define PRODUCT_PER_CLOCK _Pragma("HLS PIPELINE II=1")

// ============================================================
// STAGE 1: NETWORK INPUT
// ============================================================
// Every product of the block goes through this one multiplier, a single DSP48E1 (25 x 18 bit signed). It is pipelined
// (3 clocks), so a new product can start every clock. The network has 11,400 MAC slots (the zero padding of the edge
// positions is skipped inside them), so a window takes about 12,500 clocks with input and pooling; the next window
// arrives after about 2.5 million.
static ap_int<43> multiply(ap_int<25> a, ap_int<18> b) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    ap_int<43> product = a * b;
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
    return product;
}

// (feature * scale >> shift) - offset, clipped to +-10 (Q.10): the network input of one channel
static ap_int<15> standardise(ap_uint<27> feature, int channel) {
#pragma HLS INLINE
    const int shift = STANDARDISE_SHIFT[channel];
    const ap_uint<14> feature_high = feature >> 13;         // the feature is wider than the multiplier: two products
    const ap_uint<13> feature_low = feature;
    const ap_uint<45> scaled = (ap_uint<45>(multiply(STANDARDISE_SCALE[channel], feature_high)) << 13)
                             + multiply(STANDARDISE_SCALE[channel], feature_low);
    const ap_int<46> z = ap_int<46>((scaled + (ap_uint<45>(1) << (shift - 1))) >> shift) - STANDARDISE_OFFSET[channel];
    return z > 10240 ? ap_int<15>(10240) : z < -10240 ? ap_int<15>(-10240) : ap_int<15>(z);
}

// Read the 66 feature values and standardise them into the 6 network channels, 16 values each. Channels 0..3 come with
// 16 values; the length (channel 4) and the closure (channel 5) are one value, repeated at all 16 positions.
static void network_input(hls::stream<ap_uint<27> > &features, ap_int<15> z[FEATURE_CHANNELS][FEATURE_POINTS]) {
#pragma HLS INLINE
    const int chord_values = CHORD_CHANNELS * FEATURE_POINTS;
    for (int value = 0; value < FEATURE_VALUES; value++) {
#pragma HLS PIPELINE II=2                                   // two products per value
        const int channel = value < chord_values ? value / FEATURE_POINTS : value - chord_values + CHORD_CHANNELS;
        const int point = value < chord_values ? value % FEATURE_POINTS : 0;
        z[channel][point] = standardise(features.read(), channel);
    }
    for (int channel = CHORD_CHANNELS; channel < FEATURE_CHANNELS; channel++) {
        for (int point = 1; point < FEATURE_POINTS; point++) {
            PRODUCT_PER_CLOCK
            z[channel][point] = z[channel][0];
        }
    }
}

// ============================================================
// STAGE 2: NETWORK
// ============================================================
// accumulator -> activation: round, shift right, ReLU, clip to 14 bit
template <int SHIFT>
static ap_uint<14> activation(ap_int<40> accumulator) {
#pragma HLS INLINE
    const ap_int<40> rounded = (accumulator + (ap_int<40>(1) << (SHIFT - 1))) >> SHIFT;
    return accumulator <= 0 ? ap_uint<14>(0) : rounded > ACTIVATION_MAX ? ap_uint<14>(ACTIVATION_MAX) : ap_uint<14>(rounded);
}

// Conv1D, kernel 3, zero padding 1, ReLU. The weight, bias and input types are deduced, so every array keeps its exact width.
template <int INPUT_CHANNELS, int SHIFT, typename Weight, typename Bias, typename Input>
static void convolution(const Weight weight[CONV_CHANNELS][INPUT_CHANNELS][3], const Bias bias[CONV_CHANNELS],
                        const Input input[INPUT_CHANNELS][FEATURE_POINTS], ap_uint<14> output[CONV_CHANNELS][FEATURE_POINTS]) {
#pragma HLS INLINE
    for (int o = 0; o < CONV_CHANNELS; o++) for (int position = 0; position < FEATURE_POINTS; position++) {
        SEQUENTIAL
        ap_int<40> accumulator = bias[o];
        for (int c = 0; c < INPUT_CHANNELS; c++) for (int tap = 0; tap < 3; tap++) {
            PRODUCT_PER_CLOCK
            const int source = position + tap - 1;          // outside 0..15 this is the zero padding: no product
            if (source >= 0 && source < FEATURE_POINTS) accumulator += multiply(input[c][source], weight[o][c][tap]);
        }
        output[o][position] = activation<SHIFT>(accumulator);
    }
}

// Average-pool 4 (4 averages of 4 positions) and global max-pool, per channel: 48 averages, then 12 maxima
static void pool(const ap_uint<14> input[CONV_CHANNELS][FEATURE_POINTS], ap_uint<14> pooled[POOLED_VALUES]) {
#pragma HLS INLINE
    for (int c = 0; c < CONV_CHANNELS; c++) {
        SEQUENTIAL
        ap_uint<14> maximum = 0;
        for (int position = 0; position < FEATURE_POINTS; position++) {
            SEQUENTIAL
            if (input[c][position] > maximum) maximum = input[c][position];
        }
        for (int quarter = 0; quarter < 4; quarter++) {
            SEQUENTIAL
            pooled[c * 4 + quarter] = (ap_uint<16>(input[c][4 * quarter]) + input[c][4 * quarter + 1] + input[c][4 * quarter + 2]
                                       + input[c][4 * quarter + 3] + 2) >> 2;       // rounded mean
        }
        pooled[4 * CONV_CHANNELS + c] = maximum;
    }
}

// Dense layer with ReLU
template <int INPUTS, int OUTPUTS, int SHIFT, typename Weight, typename Bias>
static void dense(const Weight weight[OUTPUTS][INPUTS], const Bias bias[OUTPUTS], const ap_uint<14> input[INPUTS],
                  ap_uint<14> output[OUTPUTS]) {
#pragma HLS INLINE
    for (int o = 0; o < OUTPUTS; o++) {
        SEQUENTIAL
        ap_int<40> accumulator = bias[o];
        for (int n = 0; n < INPUTS; n++) {
            PRODUCT_PER_CLOCK
            accumulator += multiply(input[n], weight[o][n]);
        }
        output[o] = activation<SHIFT>(accumulator);
    }
}

// Output layer: the logits are the raw accumulators, no ReLU and no shift
static void logits_layer(const ap_uint<14> input[HIDDEN_NEURONS], ap_int<32> logit[CLASSES]) {
#pragma HLS INLINE
    for (int o = 0; o < CLASSES; o++) {
        SEQUENTIAL
        ap_int<40> accumulator = DENSE2_BIAS[o];
        for (int n = 0; n < HIDDEN_NEURONS; n++) {
            PRODUCT_PER_CLOCK
            accumulator += multiply(input[n], DENSE2_WEIGHT[o][n]);
        }
        logit[o] = accumulator;
    }
}


// ============================================================
// STAGE 3: CLASS
// ============================================================
// index of the largest logit (idle, square, triangle, circle, stroke), the first one on a tie
static ap_uint<3> best_class(const ap_int<32> logit[CLASSES]) {
#pragma HLS INLINE
    ap_uint<3> best = 0;
    ap_int<32> maximum = logit[0];
    for (int o = 1; o < CLASSES; o++) {
        SEQUENTIAL
        if (logit[o] > maximum) {
            maximum = logit[o];
            best = o;
        }
    }
    return best;
}

// ============================================================
// TOP
// ============================================================
// features: 66 words of 27 bit per window from geometry_features. predicted: the class of that window. Free running, no
// start/done. The 66 words of a window must arrive whole: if some are dropped, every later window is misaligned until reset.
void geometry_cnn(hls::stream<ap_uint<27> > &features, ap_uint<3> &predicted) {
#pragma HLS INTERFACE mode=ap_ctrl_none port=return
#pragma HLS INTERFACE mode=axis port=features
#pragma HLS INTERFACE mode=ap_vld port=predicted
#pragma HLS ALLOCATION function instances=multiply limit=1      // one multiplier serves every layer

    // -------- 1. network input --------
    ap_int<15> z[FEATURE_CHANNELS][FEATURE_POINTS];
    network_input(features, z);

    // -------- 2. network --------
    ap_uint<14> conv1[CONV_CHANNELS][FEATURE_POINTS], conv2[CONV_CHANNELS][FEATURE_POINTS];
    ap_uint<14> pooled[POOLED_VALUES], hidden[HIDDEN_NEURONS];
    ap_int<32> logit[CLASSES];
    convolution<FEATURE_CHANNELS, CONV1_SHIFT>(CONV1_WEIGHT, CONV1_BIAS, z, conv1);
    convolution<CONV_CHANNELS, CONV2_SHIFT>(CONV2_WEIGHT, CONV2_BIAS, conv1, conv2);
    pool(conv2, pooled);
    dense<POOLED_VALUES, HIDDEN_NEURONS, DENSE1_SHIFT>(DENSE1_WEIGHT, DENSE1_BIAS, pooled, hidden);
    logits_layer(hidden, logit);

    // -------- 3. class --------
    predicted = best_class(logit);
}
