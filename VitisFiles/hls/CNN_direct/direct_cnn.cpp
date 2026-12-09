// Candidate replacement for direct_cnn.cpp. Same top-level interface and constants.
// Four explicit two-read BRAM banks for eight MAC lanes; II=1 target.
// No change to weights, fixed-point formats or convolution operation order.
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>
#include "direct_cnn_constants.h"

using Activation = ap_int<DIRECT_ACTIVATION_BITS>;
using Weight = ap_int<DIRECT_WEIGHT_BITS>;
using Accumulator = ap_int<DIRECT_ACCUMULATOR_BITS>;

static constexpr int WINDOW_SAMPLES = DIRECT_INPUT_SAMPLES;
static constexpr int CLASSES = DIRECT_CLASSES;
static constexpr int CONV1_CHANNELS = 32;
static constexpr int CONV1_KERNEL = 15;
static constexpr int CONV1_PADDING = 2;
static constexpr int CONV1_PADDED_LENGTH = WINDOW_SAMPLES + 2 * CONV1_PADDING;
static constexpr int CONV1_LENGTH = CONV1_PADDED_LENGTH - CONV1_KERNEL + 1;
static constexpr int POOL1_LENGTH = CONV1_LENGTH >> 1;
static constexpr int CONV2_CHANNELS = 16;
static constexpr int CONV2_KERNEL = 7;
static constexpr int CONV2_PADDING = 2;
static constexpr int POOL1_PADDED_LENGTH = POOL1_LENGTH + 2 * CONV2_PADDING;
static constexpr int CONV2_LENGTH = POOL1_PADDED_LENGTH - CONV2_KERNEL + 1;
static constexpr int POOL2_LENGTH = CONV2_LENGTH >> 1;
static constexpr int POOLED_LENGTH = 8;
static constexpr int DENSE_INPUTS = CONV2_CHANNELS * POOLED_LENGTH;
static constexpr int ACTIVATION_FRACTION_BITS = DIRECT_ACTIVATION_FRACTION_BITS;
static constexpr int WEIGHT_FRACTION_BITS = DIRECT_WEIGHT_FRACTION_BITS;
static constexpr int NORMALIZATION_SHIFT =
    DIRECT_NORMALIZATION_FRACTION_BITS - DIRECT_ACTIVATION_FRACTION_BITS;

#ifndef DIRECT_CONV_MAC_LANES
#define DIRECT_CONV_MAC_LANES 8
#endif
#if DIRECT_CONV_MAC_LANES != 2 && DIRECT_CONV_MAC_LANES != 4 && DIRECT_CONV_MAC_LANES != 8
#error "DIRECT_CONV_MAC_LANES must be 2, 4 or 8"
#endif
static constexpr int MAC_LANES = DIRECT_CONV_MAC_LANES;
static constexpr int POOL_PAIRS = MAC_LANES / 2;
static constexpr int BANKS = POOL_PAIRS;
static constexpr int LANE_BITS = MAC_LANES == 8 ? 3 : MAC_LANES == 4 ? 2 : 1;
static constexpr int BANK_BITS = LANE_BITS - 1;

#define SEQUENTIAL _Pragma("HLS PIPELINE off")
#define PRODUCT_PER_CLOCK _Pragma("HLS PIPELINE II=1")

constexpr int counter_bits(unsigned n) {
    return n <= 2 ? 1 : 1 + counter_bits((n + 1) >> 1);
}

template <int SHIFT>
static Accumulator round_shift(Accumulator value) {
#pragma HLS INLINE
    static_assert(SHIFT > 0 && SHIFT <= DIRECT_ACCUMULATOR_BITS,
                  "Unsupported rounding shift");
    using Wide = ap_int<DIRECT_ACCUMULATOR_BITS + 1>;
    const Wide half = Wide(1) << (SHIFT - 1);
    const Wide biased = Wide(value) + half - Wide(value < 0);
    return Accumulator(biased >> SHIFT);
}

template <>
Accumulator round_shift<0>(Accumulator value) {
#pragma HLS INLINE
    return value;
}

static Activation clip_activation(Accumulator value) {
#pragma HLS INLINE
    const Accumulator high = (Accumulator(1) << (DIRECT_ACTIVATION_BITS - 1)) - 1;
    const Accumulator low = -(Accumulator(1) << (DIRECT_ACTIVATION_BITS - 1));
    if (value > high) return Activation(high);
    if (value < low) return Activation(low);
    return Activation(value);
}

static Activation standardise(ap_int<16> raw, int channel) {
#pragma HLS INLINE
    // Deliberately unchanged: constants header needed before narrowing the scale.
    const ap_int<49> scale = DIRECT_INPUT_SCALE_Q[channel];
    const ap_int<49> product = raw * scale;
    const ap_int<49> scaled = product + ap_int<49>(DIRECT_INPUT_OFFSET_Q[channel]);
    return clip_activation(round_shift<NORMALIZATION_SHIFT>(Accumulator(scaled)));
}

static ap_int<36> multiply(Activation activation, Weight weight) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    ap_int<36> product = activation * weight;
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
    return product;
}

static Activation relu_requantize(Accumulator value) {
#pragma HLS INLINE
    // Equivalent to (positive_value + half) >> F, but only the output-width
    // incrementer is needed. Check quotient overflow before truncating it.
    static_assert(WEIGHT_FRACTION_BITS >= 0 &&
                  WEIGHT_FRACTION_BITS <= DIRECT_ACCUMULATOR_BITS,
                  "Unsupported weight fraction width");
    static_assert(DIRECT_ACTIVATION_BITS <= DIRECT_ACCUMULATOR_BITS,
                  "Activation must fit in accumulator");
    using U = ap_uint<DIRECT_ACCUMULATOR_BITS + 1>;
    using Narrow = ap_uint<DIRECT_ACTIVATION_BITS>;
    if (value <= 0) return 0;
    const U positive = U(value);
    const U quotient = positive >> WEIGHT_FRACTION_BITS;
    // Shift by F rather than F-1, avoiding a negative shift when F=0.
    const bool increment = WEIGHT_FRACTION_BITS != 0 &&
        bool(((positive << 1) >> WEIGHT_FRACTION_BITS) & U(1));
    const Narrow rounded = Narrow(quotient) + Narrow(increment);
    const Narrow high = (Narrow(1) << (DIRECT_ACTIVATION_BITS - 1)) - 1;
    const bool overflow = (quotient >> (DIRECT_ACTIVATION_BITS - 1)) != 0;
    return (overflow || rounded[DIRECT_ACTIVATION_BITS - 1]) ?
        Activation(high) : Activation(rounded);
}

// Physical address = [channel bits | row bits].
// Power-of-two channel stride avoids a constant multiplier on the RAM address.
// Bank b owns logical samples b, b+BANKS, b+2*BANKS, ... .
template <int C, int L>
struct BankedLayout {
    static constexpr int CHANNELS = C;
    static constexpr int LENGTH = L;
    static constexpr int ROW_BITS = counter_bits((L + BANKS - 1) / BANKS);
    static constexpr int ROW_STRIDE = 1 << ROW_BITS;
    static constexpr int DEPTH = C * ROW_STRIDE;
    static constexpr int ADDRESS_BITS = counter_bits(DEPTH);
    using Storage = Activation[BANKS][DEPTH];
    using Address = ap_uint<ADDRESS_BITS>;

    static Address address(int channel, ap_uint<ROW_BITS> row) {
#pragma HLS INLINE
        return (Address(channel) << ROW_BITS) | Address(row);
    }

    static void put(Storage &a, int channel, int index, Activation v) {
#pragma HLS INLINE
        const Address addr = address(channel, ap_uint<ROW_BITS>(index >> BANK_BITS));
        // Static references to physical banks; exactly one bank is written.
        WRITE_BANK: for (int b = 0; b < BANKS; ++b) {
#pragma HLS UNROLL
            if ((index & (BANKS - 1)) == b) a[b][addr] = v;
        }
    }

    // Read MAC_LANES adjacent samples beginning at group*MAC_LANES+tap.
    // Every bank receives exactly two read requests per invocation.
    template <int KERNEL, bool HAS_TAIL>
    static void window(const Storage &a, int channel, int group,
                       ap_uint<counter_bits(KERNEL)> tap,
                       Activation (&x)[MAC_LANES]) {
#pragma HLS INLINE
        const ap_uint<LANE_BITS> offset = tap;
        using Row = ap_uint<ROW_BITS + 1>;
        const Row base = (Row(group) + Row(tap >> LANE_BITS)) << 1;
        const Address channel_base = Address(channel) << ROW_BITS;
        Activation slots[MAC_LANES];
#pragma HLS ARRAY_PARTITION variable=slots complete dim=1
        READ_BANK: for (int b = 0; b < BANKS; ++b) {
#pragma HLS UNROLL
            Row r0 = base + (b < offset ? 2 : 0);
            Row r1 = base + 1 + (b + BANKS < offset ? 2 : 0);
            // An incomplete final group has unused lanes. Redirect out-of-range
            // speculative reads to a valid initialized element in the same bank.
            // Valid lanes are unaffected, and invalid lanes are never written.
            if (HAS_TAIL) {
                const int valid_rows = (L + BANKS - 1 - b) / BANKS;
                if (r0 >= valid_rows) r0 = 0;
                if (r1 >= valid_rows) r1 = 0;
            }
            const Address addr0 = channel_base | Address(ap_uint<ROW_BITS>(r0));
            const Address addr1 = channel_base | Address(ap_uint<ROW_BITS>(r1));
            slots[b] = a[b][addr0];
            slots[b + BANKS] = a[b][addr1];
        }
        // Fixed wiring plus log2(MAC_LANES) layers of 2:1 multiplexers.
        // Avoid MAC_LANES independently computed dynamic array indices.
        Activation stage[LANE_BITS + 1][MAC_LANES];
#pragma HLS ARRAY_PARTITION variable=stage complete dim=0
        ALIGN_INIT: for (int i = 0; i < MAC_LANES; ++i) {
#pragma HLS UNROLL
            stage[0][i] = slots[i];
        }
        ALIGN_STAGE: for (int s = 0; s < LANE_BITS; ++s) {
#pragma HLS UNROLL
            ALIGN_LANE: for (int i = 0; i < MAC_LANES; ++i) {
#pragma HLS UNROLL
                stage[s + 1][i] = offset[s] ?
                    stage[s][(i + (1 << s)) & (MAC_LANES - 1)] : stage[s][i];
            }
        }
        ALIGN_OUT: for (int i = 0; i < MAC_LANES; ++i) {
#pragma HLS UNROLL
            x[i] = stage[LANE_BITS][i];
        }
    }
};

template <int C, int L>
struct PlainLayout {
    using Storage = Activation[C][L];
    static void put(Storage &a, int channel, int index, Activation v) {
#pragma HLS INLINE
        a[channel][index] = v;
    }
};

using InputLayout = BankedLayout<DIRECT_MODEL_INPUT_CHANNELS, CONV1_PADDED_LENGTH>;
using Pool1Layout = BankedLayout<CONV1_CHANNELS, POOL1_PADDED_LENGTH>;
using Pool2Layout = PlainLayout<CONV2_CHANNELS, POOL2_LENGTH>;

// Keep the original accumulation order and fixed-width wrap semantics.
template <int INPUT_CHANNELS, int INPUT_LENGTH, int OUTPUT_CHANNELS,
          int KERNEL, int POOLED, int ACCUMULATOR_WIDTH, int OUTPUT_PADDING,
          typename OutLayout>
static void convolution_maxpool(
    const Weight weights[OUTPUT_CHANNELS][INPUT_CHANNELS][KERNEL],
    const Accumulator biases[OUTPUT_CHANNELS],
    const typename BankedLayout<INPUT_CHANNELS, INPUT_LENGTH>::Storage &input,
    typename OutLayout::Storage &output) {
#pragma HLS INLINE
    using InLayout = BankedLayout<INPUT_CHANNELS, INPUT_LENGTH>;
    using LayerAccumulator = ap_int<ACCUMULATOR_WIDTH>;
    static constexpr int GROUPS = (POOLED + POOL_PAIRS - 1) / POOL_PAIRS;
    static constexpr bool HAS_TAIL = (POOLED % POOL_PAIRS) != 0;
    static_assert(2 * POOLED + KERNEL - 1 <= INPUT_LENGTH,
                  "Convolution input is too short");
    CONV_OUTPUT_CHANNEL: for (int out_channel = 0; out_channel < OUTPUT_CHANNELS; ++out_channel) {
        SEQUENTIAL
        for (int pad = 0; pad < OUTPUT_PADDING; ++pad) {
            OutLayout::put(output, out_channel, pad, 0);
            OutLayout::put(output, out_channel, POOLED + OUTPUT_PADDING + pad, 0);
        }
        CONV_POSITION_GROUP: for (int group = 0; group < GROUPS; ++group) {
            SEQUENTIAL
            LayerAccumulator sums[MAC_LANES];
#pragma HLS ARRAY_PARTITION variable=sums complete dim=1
            INIT_LANES: for (int lane = 0; lane < MAC_LANES; ++lane) {
#pragma HLS UNROLL
                sums[lane] = LayerAccumulator(biases[out_channel]);
            }
            ap_uint<counter_bits(INPUT_CHANNELS)> channel = 0;
            ap_uint<counter_bits(KERNEL)> tap = 0;
            CONV_MAC: for (int mac = 0; mac < INPUT_CHANNELS * KERNEL; ++mac) {
                PRODUCT_PER_CLOCK
                const Weight w = weights[out_channel][int(channel)][int(tap)];
                Activation x[MAC_LANES];
#pragma HLS ARRAY_PARTITION variable=x complete dim=1
                InLayout::template window<KERNEL, HAS_TAIL>(input, int(channel), group, tap, x);
                MAC_LANE: for (int lane = 0; lane < MAC_LANES; ++lane) {
#pragma HLS UNROLL
                    // Extra lanes in the final group are discarded. Their values
                    // do not influence any valid output or its accumulator.
                    sums[lane] += LayerAccumulator(multiply(x[lane], w));
                }
                if (tap == KERNEL - 1) {
                    tap = 0;
                    ++channel;
                } else {
                    ++tap;
                }
            }
            POOL_WRITEBACK: for (int pair = 0; pair < POOL_PAIRS; ++pair) {
#pragma HLS LOOP_FLATTEN off
#pragma HLS PIPELINE II=1
                const int position = group * POOL_PAIRS + pair;
                if (!HAS_TAIL || position < POOLED) {
                    const Accumulator a = Accumulator(sums[2 * pair]);
                    const Accumulator b = Accumulator(sums[2 * pair + 1]);
                    OutLayout::put(output, out_channel, position + OUTPUT_PADDING,
                                   relu_requantize(a > b ? a : b));
                }
            }
        }
    }
}

// Exact adaptive pooling: five 5-input truth tables replace a priority
// chain of comparisons and subtractions. Set DIRECT_DIV5_LUT=0 to retain
// the original divider for A/B synthesis.
#ifndef DIRECT_DIV5_LUT
#define DIRECT_DIV5_LUT 1
#endif
template <int N>
static ap_uint<N> divide_by_5(ap_uint<N> x) {
#pragma HLS INLINE off
    static_assert(N >= 2, "Unsupported pool sum width");
    constexpr int PAD_BITS = N + (N & 1);
    constexpr int STEPS = PAD_BITS >> 1;
    ap_uint<PAD_BITS> bits = x;
    ap_uint<3> remainder = 0;
    DIV5_RADIX4: for (int step = 0; step < STEPS; ++step) {
#if DIRECT_DIV5_LUT
#pragma HLS PIPELINE II=1
#else
#pragma HLS PIPELINE II=2
#endif
        const ap_uint<2> next_bits = bits.range(PAD_BITS - 1, PAD_BITS - 2);
        const ap_uint<5> t = (ap_uint<5>(remainder) << 2) | ap_uint<5>(next_bits);
        ap_uint<2> digit;
#if DIRECT_DIV5_LUT
        // Bit t in each constant is the truth-table output at input t.
        const ap_uint<32> rem0 = 0x5555294Au;
        const ap_uint<32> rem1 = 0x6666318Cu;
        const ap_uint<32> rem2 = 0x78784210u;
        const ap_uint<32> digit0 = 0xFFFF83E0u;
        const ap_uint<32> digit1 = 0xFFFFFC00u;
        const unsigned lookup = unsigned(t);
        remainder[0] = rem0[lookup];
        remainder[1] = rem1[lookup];
        remainder[2] = rem2[lookup];
        digit[0] = digit0[lookup];
        digit[1] = digit1[lookup];
#else
        if (t >= 15) {
            digit = 3;
            remainder = ap_uint<3>(t - 15);
        } else if (t >= 10) {
            digit = 2;
            remainder = ap_uint<3>(t - 10);
        } else if (t >= 5) {
            digit = 1;
            remainder = ap_uint<3>(t - 5);
        } else {
            digit = 0;
            remainder = ap_uint<3>(t);
        }
#endif
        bits = (bits << 2) | ap_uint<PAD_BITS>(digit);
    }
    return ap_uint<N>(bits);
}

static void adaptive_average_pool(
    const Activation input[CONV2_CHANNELS][POOL2_LENGTH],
    Activation output[DENSE_INPUTS]) {
#pragma HLS INLINE
    static_assert(POOL2_LENGTH == 33 && POOLED_LENGTH == 8,
                  "Adaptive pooling geometry must remain 33 to 8");
    constexpr int SUM_BITS = DIRECT_ACTIVATION_BITS + 2;
    using Sum = ap_uint<SUM_BITS>;
    static_assert(DIRECT_ACCUMULATOR_BITS >= SUM_BITS + 1,
                  "Original signed pool accumulator must not overflow");
    for (int channel = 0; channel < CONV2_CHANNELS; ++channel) {
        for (int bin = 0; bin < POOLED_LENGTH; ++bin) {
            SEQUENTIAL
            Sum total = 2;
            for (int sample = 0; sample < 5; ++sample) {
                PRODUCT_PER_CLOCK
                total += Sum(input[channel][(bin << 2) + sample]);
            }
            output[(channel << 3) + bin] = Activation(divide_by_5<SUM_BITS>(total));
        }
    }
}

static void dense(const Activation input[DENSE_INPUTS], Accumulator logits[CLASSES]) {
#pragma HLS INLINE
    using DenseAccumulator = ap_int<DIRECT_DENSE_ACCUMULATOR_BITS>;
    for (int out_class = 0; out_class < CLASSES; ++out_class) {
        SEQUENTIAL
        DenseAccumulator even_accumulator = 0;
        DenseAccumulator odd_accumulator = 0;
        for (int group = 0; group < (DENSE_INPUTS >> 1); ++group) {
#pragma HLS LOOP_FLATTEN off
            PRODUCT_PER_CLOCK
            const int index = 2 * group;
            even_accumulator += DenseAccumulator(
                multiply(input[index], DIRECT_DENSE_WEIGHT[out_class][index]));
            odd_accumulator += DenseAccumulator(
                multiply(input[index + 1], DIRECT_DENSE_WEIGHT[out_class][index + 1]));
        }
        DenseAccumulator accumulator = DenseAccumulator(DIRECT_DENSE_BIAS[out_class])
            + even_accumulator + odd_accumulator;
        logits[out_class] = Accumulator(accumulator);
    }
}

static ap_uint<3> best_class(const Accumulator logits[CLASSES]) {
#pragma HLS INLINE
    ap_uint<3> best = 0;
    Accumulator maximum = logits[0];
    for (int out_class = 1; out_class < CLASSES; ++out_class) {
        SEQUENTIAL
        if (logits[out_class] > maximum) {
            maximum = logits[out_class];
            best = out_class;
        }
    }
    return best;
}

// Top-level ports unchanged.
void direct_cnn(hls::stream<ap_uint<96> > &samples, ap_uint<3> &predicted) {
#pragma HLS INTERFACE mode=ap_ctrl_none port=return
#pragma HLS INTERFACE mode=axis port=samples
#pragma HLS INTERFACE mode=ap_vld port=predicted
#if DIRECT_CONV_MAC_LANES == 8
#pragma HLS ALLOCATION function instances=multiply limit=8
#elif DIRECT_CONV_MAC_LANES == 4
#pragma HLS ALLOCATION function instances=multiply limit=4
#else
#pragma HLS ALLOCATION function instances=multiply limit=2
#endif
    static_assert(DIRECT_MODEL_INPUT_CHANNELS == 8 && DIRECT_SENSOR_CHANNELS == 6,
                  "Expected six sensor axes and two squared-magnitude features");
    InputLayout::Storage model_input;
    Pool1Layout::Storage pool1;
#pragma HLS ARRAY_PARTITION variable=model_input complete dim=1
#pragma HLS ARRAY_PARTITION variable=pool1 complete dim=1
#pragma HLS BIND_STORAGE variable=model_input type=ram_2p impl=bram latency=1
#pragma HLS BIND_STORAGE variable=pool1 type=ram_2p impl=bram latency=1
    for (int channel = 0; channel < DIRECT_MODEL_INPUT_CHANNELS; ++channel) {
        for (int index = 0; index < CONV1_PADDING; ++index) {
            InputLayout::put(model_input, channel, index, 0);
        }
        for (int index = WINDOW_SAMPLES + CONV1_PADDING;
             index < CONV1_PADDED_LENGTH; ++index) {
            InputLayout::put(model_input, channel, index, 0);
        }
    }
    for (int time = 0; time < WINDOW_SAMPLES; ++time) {
        const ap_uint<96> packed = samples.read();
        const ap_int<16> axes[DIRECT_SENSOR_CHANNELS] = {
            ap_int<16>(packed(63, 48)), ap_int<16>(packed(79, 64)),
            ap_int<16>(packed(95, 80)), ap_int<16>(packed(15, 0)),
            ap_int<16>(packed(31, 16)), ap_int<16>(packed(47, 32)),
        };
        Activation standardized[DIRECT_SENSOR_CHANNELS];
#pragma HLS ARRAY_PARTITION variable=standardized complete dim=1
#pragma HLS ARRAY_PARTITION variable=axes complete dim=1
        for (int channel = 0; channel < DIRECT_SENSOR_CHANNELS; ++channel) {
            SEQUENTIAL
            standardized[channel] = standardise(axes[channel], channel);
            InputLayout::put(model_input, channel, time + CONV1_PADDING, standardized[channel]);
        }
        Accumulator accel_squared = 0;
        Accumulator gyro_squared = 0;
        for (int axis = 0; axis < 3; ++axis) {
            SEQUENTIAL
            const Activation accel = standardized[axis];
            const Activation gyro = standardized[axis + 3];
            const ap_int<2 * DIRECT_ACTIVATION_BITS> aa = accel * accel;
            const ap_int<2 * DIRECT_ACTIVATION_BITS> gg = gyro * gyro;
            accel_squared += Accumulator(aa);
            gyro_squared += Accumulator(gg);
        }
        InputLayout::put(model_input, 6, time + CONV1_PADDING,
            clip_activation(round_shift<ACTIVATION_FRACTION_BITS>(accel_squared)));
        InputLayout::put(model_input, 7, time + CONV1_PADDING,
            clip_activation(round_shift<ACTIVATION_FRACTION_BITS>(gyro_squared)));
    }
    Pool2Layout::Storage pool2;
    Activation dense_input[DENSE_INPUTS];
#pragma HLS ARRAY_PARTITION variable=dense_input cyclic factor=2 dim=1
    Accumulator logits[CLASSES];

    convolution_maxpool<DIRECT_MODEL_INPUT_CHANNELS, CONV1_PADDED_LENGTH,
                        CONV1_CHANNELS, CONV1_KERNEL, POOL1_LENGTH,
                        DIRECT_CONV1_ACCUMULATOR_BITS, CONV2_PADDING, Pool1Layout>(
        DIRECT_CONV1_WEIGHT, DIRECT_CONV1_BIAS, model_input, pool1);
    convolution_maxpool<CONV1_CHANNELS, POOL1_PADDED_LENGTH,
                        CONV2_CHANNELS, CONV2_KERNEL, POOL2_LENGTH,
                        DIRECT_CONV2_ACCUMULATOR_BITS, 0, Pool2Layout>(
        DIRECT_CONV2_WEIGHT, DIRECT_CONV2_BIAS, pool1, pool2);
    adaptive_average_pool(pool2, dense_input);
    dense(dense_input, logits);
    predicted = best_class(logits);
}
