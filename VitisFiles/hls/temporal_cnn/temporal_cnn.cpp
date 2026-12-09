// Temporal CNN: 147 normalized IMU samples (Q12) in, class (idle, square, triangle, circle, stroke) out.
//   samples -> standardise -> conv 6->16 (k7 s4) -> conv 16->16 (k5 s2) -> conv 16->16 (k5 s2) -> 4 bin sums + max -> dense 80->5 -> argmax
// Every conv has BatchNorm folded in, ReLU and 14 bit unsigned activations. LANES output channels share each input read,
// one product per lane and clock on LANES shared DSPs. Activations are stored [position][channel] and the weights in read
// order, so every address is a running counter (no index multiplies). CNN_temporal/temporal_cnn_model.py is the bit-exact
// integer model; it writes temporal_cnn_constants.h and the C-sim vectors.
#include <ap_int.h>
#include <hls_stream.h>

#include "temporal_cnn_constants.h"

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

static const int SAMPLES = 147, AXES = 6, CHANNELS = 16, CLASSES = 5;
static const int LENGTH1 = 37, LENGTH2 = 19, LENGTH3 = 10;          // positions after each strided conv
static const int POOLED = CHANNELS * 5;                             // per channel 4 bin sums and the maximum
static const int LANES = 4;                                         // output channels (DSPs) per clock
static const int ACTIVATION_MAX = 16383;

typedef ap_int<16> input_t;                                         // standardised input, Q.FZ (see the constants)
typedef ap_uint<14> activation_t;
typedef ap_int<40> accumulator_t;

// LANES products x * w[lane] on LANES pipelined DSP48E1, shared by the three convolutions
static void products(ap_int<25> x, const ap_int<18> w[LANES], ap_int<43> p[LANES]) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    for (int lane = 0; lane < LANES; lane++) {
        ap_int<43> product = x * w[lane];
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
        p[lane] = product;
    }
}

// accumulator -> activation: ReLU, round half up, shift right, clip to 14 bit
template <int SHIFT>
static activation_t activation(accumulator_t accumulator) {
#pragma HLS INLINE
    const accumulator_t rounded = (accumulator + (accumulator_t(1) << (SHIFT - 1))) >> SHIFT;
    return accumulator <= 0 ? activation_t(0) : rounded > ACTIVATION_MAX ? activation_t(ACTIVATION_MAX) : activation_t(rounded);
}

// Read one window and standardise it: z = round(q12 * SCALE >> SHIFT) - OFFSET per axis (fits 16 bit for any input).
// Bus lanes from bit 0: GX GY GZ AX AY AZ; the network order is AX AY AZ GX GY GZ.
static void network_input(hls::stream<ap_uint<96> > &samples, input_t z[SAMPLES * AXES]) {
#pragma HLS INLINE
    ap_uint<96> word = 0;
    int axis = 0;
    for (int i = 0; i < SAMPLES * AXES; i++) {
        PRODUCT_PER_CLOCK
        if (axis == 0) word = samples.read();
        const ap_int<16> q12 = word >> (axis < 3 ? 48 + 16 * axis : 16 * (axis - 3));
        const int shift = STANDARDISE_SHIFT[axis];
        const ap_int<34> scaled = multiply(q12, STANDARDISE_SCALE[axis]);
        z[i] = ((scaled + (ap_int<34>(1) << (shift - 1))) >> shift) - STANDARDISE_OFFSET[axis];
        axis = axis == AXES - 1 ? 0 : axis + 1;
    }
}

// Conv1D (kernel K, stride S, zero padding K/2) + ReLU as one flat pipelined loop over (lane group, position, tap x input
// channel): LANES output channels per clock, no pipeline drain between positions. For one position the inputs of all taps
// and channels are consecutive in [position][channel] order, so the input address is start + j.
template <int IN, int IN_LENGTH, int OUT_LENGTH, int K, int S, int SHIFT, typename Weight, typename Bias, typename Input>
static void convolution(const Weight weight[CHANNELS * K * IN], const Bias bias[CHANNELS], const Input input[IN_LENGTH * IN],
                        activation_t output[OUT_LENGTH * CHANNELS]) {
#pragma HLS INLINE
    const int TAPS = K * IN;                                        // products per output value
    accumulator_t sum[LANES];
#pragma HLS ARRAY_PARTITION variable=sum complete
    int j = 0, position = 0, group = 0;
    int start = -(K / 2) * IN;                                      // input address of tap 0, channel 0
    int weights = 0;                                                // weight row of this lane group
    int out = 0;                                                    // output address of this position and lane group
    for (int i = 0; i < CHANNELS / LANES * OUT_LENGTH * TAPS; i++) {
        PRODUCT_PER_CLOCK
        const int address = start + j;                              // outside the input: zero padding
        const Input x = address >= 0 && address < IN_LENGTH * IN ? input[address] : Input(0);
        ap_int<18> w[LANES];
        ap_int<43> p[LANES];
        for (int lane = 0; lane < LANES; lane++) w[lane] = weight[(weights + j) * LANES + lane];
        products(x, w, p);
        for (int lane = 0; lane < LANES; lane++) {
            const accumulator_t s = (j == 0 ? accumulator_t(bias[group * LANES + lane]) : sum[lane]) + p[lane];
            sum[lane] = s;
            if (j == TAPS - 1) output[out + lane] = activation<SHIFT>(s);
        }
        if (++j == TAPS) {                                          // next position, then next lane group
            j = 0;
            start += S * IN;
            out += CHANNELS;
            if (++position == OUT_LENGTH) {
                position = 0;
                start = -(K / 2) * IN;
                weights += TAPS;
                out = ++group * LANES;
            }
        }
    }
}

// Per channel the sums of the four 3-position bins (starts 0, 2, 5, 7; the 1/3 is in DENSE_WEIGHT) and the maximum, in
// one pass over the 10 positions (one read per clock; positions 2 and 7 belong to two bins)
static void pool(const activation_t h[LENGTH3 * CHANNELS], ap_uint<16> pooled[POOLED]) {
#pragma HLS INLINE
    for (int c = 0; c < CHANNELS; c++) {
        SEQUENTIAL
        activation_t maximum = 0;
        ap_uint<16> sum[4] = {0, 0, 0, 0};
#pragma HLS ARRAY_PARTITION variable=sum complete
        for (int p = 0; p < LENGTH3; p++) {
            PRODUCT_PER_CLOCK
            const activation_t v = h[p * CHANNELS + c];
            if (v > maximum) maximum = v;
            for (int bin = 0; bin < 4; bin++)
                if (p >= (5 * bin) >> 1 && p < ((5 * bin) >> 1) + 3) sum[bin] += v;
        }
        for (int bin = 0; bin < 4; bin++) pooled[5 * c + bin] = sum[bin];
        pooled[5 * c + 4] = maximum;
    }
}

// Dense 80 -> 5 and argmax over the raw accumulators (the first one on a tie)
static ap_uint<3> classify(const ap_uint<16> pooled[POOLED]) {
#pragma HLS INLINE
    ap_uint<3> best = 0;
    accumulator_t maximum = 0;
    int k = 0;                                                      // DENSE_WEIGHT address
    for (int o = 0; o < CLASSES; o++) {
        SEQUENTIAL
        accumulator_t logit = DENSE_BIAS[o];
        for (int n = 0; n < POOLED; n++) {
            PRODUCT_PER_CLOCK
            logit += multiply(pooled[n], DENSE_WEIGHT[k++]);
        }
        if (o == 0 || logit > maximum) {
            maximum = logit;
            best = o;
        }
    }
    return best;
}

// TOP: one window of 147 samples per class, free running (no start/done). A window must arrive whole: if samples are
// dropped, every later window is misaligned until reset.
void temporal_cnn(hls::stream<ap_uint<96> > &samples, ap_uint<3> &predicted) {
#pragma HLS INTERFACE mode=ap_ctrl_none port=return
#pragma HLS INTERFACE mode=axis port=samples
#pragma HLS INTERFACE mode=ap_vld port=predicted
#pragma HLS ALLOCATION function instances=products limit=1     // LANES DSPs for all convolutions
#pragma HLS ALLOCATION function instances=multiply limit=1     // one DSP for the input and the dense layer
    // LANES weights and outputs per clock: one bank per lane, small enough for LUT RAM
#pragma HLS ARRAY_PARTITION variable=CONV1_WEIGHT cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=CONV2_WEIGHT cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=CONV3_WEIGHT cyclic factor=4
#pragma HLS BIND_STORAGE variable=CONV1_WEIGHT type=rom_1p impl=lutram
#pragma HLS BIND_STORAGE variable=CONV2_WEIGHT type=rom_1p impl=lutram
#pragma HLS BIND_STORAGE variable=CONV3_WEIGHT type=rom_1p impl=lutram
    input_t z[SAMPLES * AXES];
    activation_t h1[LENGTH1 * CHANNELS], h2[LENGTH2 * CHANNELS], h3[LENGTH3 * CHANNELS];
#pragma HLS ARRAY_PARTITION variable=h1 cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=h2 cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=h3 cyclic factor=4
#pragma HLS BIND_STORAGE variable=h1 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=h2 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=h3 type=ram_2p impl=lutram
    ap_uint<16> pooled[POOLED];

    network_input(samples, z);
    convolution<AXES, SAMPLES, LENGTH1, 7, 4, CONV1_SHIFT>(CONV1_WEIGHT, CONV1_BIAS, z, h1);
    convolution<CHANNELS, LENGTH1, LENGTH2, 5, 2, CONV2_SHIFT>(CONV2_WEIGHT, CONV2_BIAS, h1, h2);
    convolution<CHANNELS, LENGTH2, LENGTH3, 5, 2, CONV3_SHIFT>(CONV3_WEIGHT, CONV3_BIAS, h2, h3);
    pool(h3, pooled);
    predicted = classify(pooled);
}
