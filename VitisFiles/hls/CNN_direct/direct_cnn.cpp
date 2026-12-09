// Direct CNN: 147 normalized IMU samples (Q12) in, class (idle, square, triangle, circle, stroke) out.
//   samples -> standardise 6 axes + squared accel/gyro magnitude -> conv 8->32 (k15, pad 2) + ReLU + maxpool 2
//   -> conv 32->16 (k7, pad 2) + ReLU + maxpool 2 -> adaptive avg-pool 33->8 -> dense 128->5 -> argmax
// Each clock 4 output channels x the 2 positions of a max-pool pair = 8 products. Activations are stored
// [position][channel] and the conv weights in read order, so every address is a running counter. The constants and the
// C-sim vectors come from CNN_direct/direct_cnn_hls_export.py (bit-exact fixed-point reference).
#include <ap_int.h>
#include <hls_stream.h>
#include "direct_cnn_constants.h"

#define SEQUENTIAL _Pragma("HLS PIPELINE off")              // iterations one after the other
#define PRODUCT_PER_CLOCK _Pragma("HLS PIPELINE II=1")      // multiply-accumulate loops: one product per clock

// One product on one DSP48E1: 25 x 18 bit signed (wider operand first), three-cycle latency, a new product every clock.
static ap_int<43> multiply(ap_int<25> a, ap_int<18> b) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    ap_int<43> product = a * b;
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
    return product;
}

typedef ap_int<DIRECT_ACTIVATION_BITS> activation_t;
static const int SAMPLES = 147, AXES = 6, INPUTS = 8, CHANNELS1 = 32, CHANNELS2 = 16, CLASSES = 5;
static const int POOL1 = 68, POOL2 = 33, BINS = 8, DENSE_INPUTS = CHANNELS2 * BINS;
static const int PADDING = 2;                                       // zero padding of both convolutions
static const int LANES = 4;                                         // output channels per clock
static const ap_int<DIRECT_ACTIVATION_BITS + 1> ACTIVATION_MAX = (ap_int<DIRECT_ACTIVATION_BITS + 1>(1) << (DIRECT_ACTIVATION_BITS - 1)) - 1;

// value / 2^SHIFT rounded half away from zero, saturated to the activation range
template <int SHIFT, int W>
static activation_t round_clip(ap_int<W> value) {
#pragma HLS INLINE
    const ap_int<W + 1> rounded = (ap_int<W + 1>(value) + (ap_int<W + 1>(1) << (SHIFT - 1)) - (value < 0)) >> SHIFT;
    return rounded > ACTIVATION_MAX ? activation_t(ACTIVATION_MAX) : rounded < -ACTIVATION_MAX - 1 ? activation_t(-ACTIVATION_MAX - 1)
                                                                                                    : activation_t(rounded);
}

// ReLU, then / 2^WEIGHT_FRACTION rounded half up, saturated: a layer accumulator back to an activation
template <int W>
static activation_t relu_requantize(ap_int<W> value) {
#pragma HLS INLINE
    const ap_int<W + 1> rounded = (ap_int<W + 1>(value) + (1 << (DIRECT_WEIGHT_FRACTION_BITS - 1))) >> DIRECT_WEIGHT_FRACTION_BITS;
    return value <= 0 ? activation_t(0) : rounded > ACTIVATION_MAX ? activation_t(ACTIVATION_MAX) : activation_t(rounded);
}

// The 8 products of one clock: 2 inputs (the pool pair) x LANES weights, on 8 pipelined DSP48E1 shared by both convs
static void products(ap_int<25> x0, ap_int<25> x1, const ap_int<18> w[LANES], ap_int<43> p[2 * LANES]) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    for (int lane = 0; lane < LANES; lane++) {
        ap_int<43> p0 = x0 * w[lane];
#pragma HLS BIND_OP variable=p0 op=mul impl=dsp latency=3
        ap_int<43> p1 = x1 * w[lane];
#pragma HLS BIND_OP variable=p1 op=mul impl=dsp latency=3
        p[lane] = p0;
        p[LANES + lane] = p1;
    }
}

// Read one window: the six axes standardised, round((q12 * SCALE + OFFSET) / 2^SHIFT), then the squared accel and gyro
// magnitudes as channels 6 and 7. Bus lanes from bit 0: GX GY GZ AX AY AZ; the network order is AX AY AZ GX GY GZ.
static void network_input(hls::stream<ap_uint<96> > &samples, activation_t x[SAMPLES * INPUTS]) {
#pragma HLS INLINE
    const int SHIFT = DIRECT_NORMALIZATION_FRACTION_BITS - DIRECT_ACTIVATION_FRACTION_BITS;
    ap_uint<96> word = 0;
    ap_int<2 * DIRECT_ACTIVATION_BITS + 2> accel = 0, gyro = 0;     // sums of squares
    int channel = 0;
    for (int i = 0; i < SAMPLES * INPUTS; i++) {                    // one channel per clock: 6 axes, then 2 magnitudes
        PRODUCT_PER_CLOCK
        if (channel == 0) word = samples.read();
        activation_t value;
        if (channel < AXES) {
            const ap_int<16> q12 = word >> (channel < 3 ? 48 + 16 * channel : 16 * (channel - 3));
            value = round_clip<SHIFT>(ap_int<44>(multiply(q12, DIRECT_INPUT_SCALE_Q[channel]) + DIRECT_INPUT_OFFSET_Q[channel]));
            const ap_int<2 * DIRECT_ACTIVATION_BITS> square = value * value;
            if (channel == 0) accel = square;
            else if (channel < 3) accel += square;
            else if (channel == 3) gyro = square;
            else gyro += square;
        } else {
            value = round_clip<DIRECT_ACTIVATION_FRACTION_BITS>(channel == AXES ? accel : gyro);
        }
        x[i] = value;
        channel = channel == INPUTS - 1 ? 0 : channel + 1;
    }
}

// Conv1D (kernel K, zero padding 2) + ReLU + max-pool 2 as one flat pipelined loop over (lane group, pooled position,
// tap x input channel). For one output position the inputs of all taps and channels are consecutive in [position][channel]
// order: the pool pair reads start + j and start + j + IN. The sums are exact (the exporter sizes ACCUMULATOR_BITS).
template <int IN, int LENGTH, int OUT, int K, int POOLED, int ACCUMULATOR_BITS, typename Weight, typename Bias>
static void convolution(const Weight weight[OUT * K * IN], const Bias bias[OUT], const activation_t input[LENGTH * IN],
                        activation_t output[POOLED * OUT]) {
#pragma HLS INLINE
    typedef ap_int<ACCUMULATOR_BITS> accumulator_t;
    const int TAPS = K * IN;                                        // products per output value
    accumulator_t sum[2 * LANES];                                   // [even position lanes, odd position lanes]
#pragma HLS ARRAY_PARTITION variable=sum complete
    int j = 0, position = 0, group = 0;
    int start = -PADDING * IN;                                      // input address of tap 0, channel 0, even position
    int weights = 0, out = 0;                                       // weight row of the lane group, output address
    for (int i = 0; i < OUT / LANES * POOLED * TAPS; i++) {
        PRODUCT_PER_CLOCK
        const int a = start + j, b = a + IN;                        // outside the input: zero padding
        const activation_t x0 = a >= 0 && a < LENGTH * IN ? input[a] : activation_t(0);
        const activation_t x1 = b >= 0 && b < LENGTH * IN ? input[b] : activation_t(0);
        ap_int<18> w[LANES];
        ap_int<43> p[2 * LANES];
        for (int lane = 0; lane < LANES; lane++) w[lane] = weight[(weights + j) * LANES + lane];
        products(x0, x1, w, p);
        for (int k = 0; k < 2 * LANES; k++) sum[k] = (j == 0 ? accumulator_t(bias[group * LANES + k % LANES]) : sum[k]) + p[k];
        if (j == TAPS - 1) {
            for (int lane = 0; lane < LANES; lane++) {
                const accumulator_t even = sum[lane], odd = sum[LANES + lane];
                output[out + lane] = relu_requantize(even > odd ? even : odd);
            }
        }
        if (++j == TAPS) {                                          // next pooled position, then next lane group
            j = 0;
            start += 2 * IN;
            out += OUT;
            if (++position == POOLED) {
                position = 0;
                start = -PADDING * IN;
                weights += TAPS;
                out = ++group * LANES;
            }
        }
    }
}

// floor(x / 5) by radix-4 long division: digit and remainder of each step from five 5-input truth tables
template <int N>
static ap_uint<N> divide_by_5(ap_uint<N> x) {
#pragma HLS INLINE off
    const int BITS = N + (N & 1);
    ap_uint<BITS> bits = x;
    ap_uint<3> remainder = 0;
    for (int step = 0; step < BITS / 2; step++) {
        PRODUCT_PER_CLOCK
        const unsigned t = (unsigned(remainder) << 2) | unsigned(bits.range(BITS - 1, BITS - 2));
        remainder = (ap_uint<3>(ap_uint<32>(0x78784210u)[t]) << 2) | (ap_uint<3>(ap_uint<32>(0x6666318Cu)[t]) << 1)
                  | ap_uint<3>(ap_uint<32>(0x5555294Au)[t]);
        bits = (bits << 2) | ((ap_uint<BITS>(ap_uint<32>(0xFFFFFC00u)[t]) << 1) | ap_uint<32>(0xFFFF83E0u)[t]);
    }
    return bits;
}

// Adaptive average pool 33 -> 8 (bin b: positions 4b..4b+4, mean rounded half up) and the dense layer, then argmax
// over the logits (the first one on a tie)
static ap_uint<3> classify(const activation_t pooled[POOL2 * CHANNELS2]) {
#pragma HLS INLINE
    const int SUM_BITS = DIRECT_ACTIVATION_BITS + 2;
    activation_t dense_input[DENSE_INPUTS];
    for (int n = 0; n < DENSE_INPUTS; n++) {                        // n = channel * 8 + bin
        SEQUENTIAL
        ap_uint<SUM_BITS> total = 2;
        for (int s = 0; s < 5; s++) {
            PRODUCT_PER_CLOCK
            total += ap_uint<SUM_BITS>(pooled[(4 * (n % BINS) + s) * CHANNELS2 + n / BINS]);
        }
        dense_input[n] = divide_by_5<SUM_BITS>(total);
    }
    ap_uint<3> best = 0;
    ap_int<DIRECT_DENSE_ACCUMULATOR_BITS> maximum = 0;
    for (int o = 0; o < CLASSES; o++) {
        SEQUENTIAL
        ap_int<DIRECT_DENSE_ACCUMULATOR_BITS> logit = DIRECT_DENSE_BIAS[o];
        for (int n = 0; n < DENSE_INPUTS; n++) {
            PRODUCT_PER_CLOCK
            logit += multiply(dense_input[n], DIRECT_DENSE_WEIGHT[o][n]);
        }
        if (o == 0 || logit > maximum) {
            maximum = logit;
            best = o;
        }
    }
    return best;
}

// TOP: one window of 147 samples per class, free running (no start/done). A window must arrive whole.
void direct_cnn(hls::stream<ap_uint<96> > &samples, ap_uint<3> &predicted) {
#pragma HLS INTERFACE mode=ap_ctrl_none port=return
#pragma HLS INTERFACE mode=axis port=samples
#pragma HLS INTERFACE mode=ap_vld port=predicted
#pragma HLS ALLOCATION function instances=products limit=1     // 8 DSPs for both convolutions
#pragma HLS ALLOCATION function instances=multiply limit=1     // one DSP for the input and the dense layer
#pragma HLS ARRAY_PARTITION variable=DIRECT_CONV1_WEIGHT cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=DIRECT_CONV2_WEIGHT cyclic factor=4
    activation_t x[SAMPLES * INPUTS], pool1[POOL1 * CHANNELS1], pool2[POOL2 * CHANNELS2];
#pragma HLS ARRAY_PARTITION variable=pool1 cyclic factor=4      // LANES channels are written per clock
#pragma HLS ARRAY_PARTITION variable=pool2 cyclic factor=4
#pragma HLS BIND_STORAGE variable=pool2 type=ram_2p impl=lutram

    network_input(samples, x);
    convolution<INPUTS, SAMPLES, CHANNELS1, 15, POOL1, DIRECT_CONV1_ACCUMULATOR_BITS>(DIRECT_CONV1_WEIGHT, DIRECT_CONV1_BIAS, x, pool1);
    convolution<CHANNELS1, POOL1, CHANNELS2, 7, POOL2, DIRECT_CONV2_ACCUMULATOR_BITS>(DIRECT_CONV2_WEIGHT, DIRECT_CONV2_BIAS, pool1, pool2);
    predicted = classify(pool2);
}
