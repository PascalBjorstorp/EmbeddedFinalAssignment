// Geometric gesture features: 147 IMU samples (ax ay az gx gy gz, Q6) in, 66 shape features out.
// The window is integrated to a trajectory, resampled at equal arc length and described by chord lengths; geometry_cnn.cpp
// classifies them. CNN_geo/geometryCnnModel.py is the bit-exact integer model of this file and generates its constants header.
#include <ap_int.h>
#include <hls_stream.h>

#include "geometry_features_constants.h"

static const int WINDOW_SAMPLES = 147;
static const int TRAJECTORY_POINTS = 37;                    // positions kept out of the 147 samples
static const int SEGMENTS = TRAJECTORY_POINTS - 1;
static const int FEATURE_POINTS = 16;                       // points after resampling
static const int CHORD_CHANNELS = 4;                        // chord lags 1, 2, 4, 8

static const int SQRT_TABLE = 0, RECIPROCAL_TABLE = 1, SINE_TABLE = 2;     // rows of LOOKUP

// Loops that go through the three axes of a vector one after the other, so one multiplier serves all axes (one product per
// clock), and loops whose iterations do not overlap.
#define FOR_EACH_AXIS(i) for (int i = 0; i < 3; i++) _Pragma("HLS PIPELINE II=1")
#define SEQUENTIAL _Pragma("HLS PIPELINE off")

// ============================================================
// MULTIPLIER
// ============================================================
// The products go through one DSP48E1 (25 x 18 bit signed, wider operand first). It is pipelined (3 clocks), so a new product
// can start every clock.
static ap_int<43> multiply(ap_int<25> a, ap_int<18> b) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    ap_int<43> product = a * b;
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
    return product;
}

// a * b for a b of up to 35 bit: the multiplier takes 18 bit, so b comes in two parts (low 17 bit, and the rest)
static ap_int<61> multiply_long(ap_int<25> a, ap_int<35> b) {
#pragma HLS INLINE
    const ap_uint<17> low = b;
    const ap_int<18> high = b >> 17;
    return (ap_int<61>(multiply(a, high)) << 17) + multiply(a, low);
}

// ============================================================
// LOOKUP TABLES: SQUARE ROOT AND RECIPROCAL
// ============================================================
// LOOKUP[table](p / 2^24), p <= 2^24: the top 8 bits of p pick the entry, the low 16 bits interpolate to the next one
static ap_uint<50> table_entries(ap_uint<2> table, ap_uint<9> index) {
#pragma HLS INLINE off                                      // the table is read in one place
    return (ap_uint<50>(LOOKUP[table][index + 1]) << 25) | LOOKUP[table][index];
}

static ap_uint<25> lookup(ap_uint<2> table, ap_uint<25> p) {
#pragma HLS INLINE
    ap_uint<9> index = p >> 16;
    if (index > 255) index = 255;
    const ap_uint<17> fraction = p - (ap_uint<25>(index) << 16);                                       // low 16 bits of p
    const ap_uint<50> entries = table_entries(table, index);
    const ap_uint<25> entry = entries(24, 0), next_entry = entries(49, 25);
    const ap_int<18> slope = ap_int<26>(next_entry) - ap_int<26>(entry);
    const ap_int<42> y = (ap_int<42>(entry) << 16) + multiply(fraction, slope) + 32768;                // entry + fraction * slope, rounded
    return y >> 16;
}

// x > 0 normalised to 1.m: returns the 24 bits of m and the bit length of x
template <int W>
static ap_uint<24> mantissa(ap_uint<W> x, int &bits) {
#pragma HLS INLINE
    const int zeros = x.countLeadingZeros();
    bits = W - zeros;
    const ap_uint<W> normalised = x << zeros;               // leading one at the top
    return normalised(W - 2, W - 25);                       // the 24 bits below it
}

// sqrt(x) as Q.FRACTION, x > 0: sqrt(1.m) from the table, times 2^((bits - 1) / 2)
template <int W, int FRACTION>
static ap_uint<27> square_root(ap_uint<W> x) {
#pragma HLS INLINE
    int bits;
    ap_uint<26> y = lookup(SQRT_TABLE, mantissa<W>(x, bits));
    if (!(bits & 1)) y = (multiply_long(SQRT2, y) + 32768) >> 16;      // odd power of two: times sqrt(2)
    const int shift = 24 - ((bits - 1) >> 1) - FRACTION;
    return shift > 0 ? ap_uint<27>((ap_uint<28>(y) + (ap_uint<28>(1) << (shift - 1))) >> shift) : ap_uint<27>(y << -shift);
}

// 1 / x = r / 2^shift, x > 0, r in (2^16, 2^17]: dividing by x is a multiply by r and a shift
template <int W>
static ap_uint<18> reciprocal(ap_uint<W> x, int &shift) {
#pragma HLS INLINE
    int bits;
    const ap_uint<24> m = mantissa<W>(x, bits);
    shift = 16 + bits;
    return (lookup(RECIPROCAL_TABLE, m) + 64) >> 7;         // 1 / 1.m from the table, 17 bit
}

// ============================================================
// STAGE 1: INTEGRATE THE WINDOW (while it streams in)
// ============================================================
// Rotation of one step as a quaternion increment. Both gyro samples of the step give the half-angle vector h with
// length a; the step is the quaternion (cos a, h sin(a) / a) = 1 - one_minus_cos + increment_vector, both Q.20.
static void rotation_increment(const ap_int<16> gyro[3], const ap_int<16> previous_gyro[3], ap_uint<14> &one_minus_cos,
                               ap_int<18> increment_vector[3]) {
#pragma HLS INLINE
    ap_int<17> gyro_sum[3];                                 // Q6 deg/s
    ap_int<22> half_angle[3];                               // Q.24 rad
    ap_uint<34> gyro_sum_squared = 0;
    FOR_EACH_AXIS(i) {
        gyro_sum[i] = gyro[i] + previous_gyro[i];                                   // trapezoid rule: both samples of the step
        half_angle[i] = (multiply(gyro_sum[i], GYRO_TO_ANGLE) + 2048) >> 12;
        gyro_sum_squared += multiply(gyro_sum[i], gyro_sum[i]);
    }

    ap_int<18> sigma = 0;                                   // 1 - sin(a) / a, Q.20
    one_minus_cos = 0;
    FOR_EACH_AXIS(i) increment_vector[i] = 0;
    if (gyro_sum_squared != 0) {                            // no rotation: the increment stays 0
        const ap_uint<24> gyro_norm = square_root<34, 7>(gyro_sum_squared);                               // |gyro sum|, Q.7
        const ap_uint<24> angle = (multiply(gyro_norm, GYRO_TO_ANGLE) + 65536) >> 17;                 // a, Q.26 rad
        const ap_uint<25> phase = (multiply(gyro_norm, GYRO_TO_PHASE) + 524288) >> 20;                // a / (pi / 2), Q.24
        const ap_uint<22> sine = lookup(SINE_TABLE, phase);                                               // sin a, Q.24
        const ap_uint<25> cosine = lookup(SINE_TABLE, (ap_uint<25>(1) << 24) - phase);                    // cos a = sin(pi/2 - a)
        int shift;
        const ap_uint<18> inverse_angle = reciprocal<25>(ap_uint<25>(angle), shift);                      // 1 / a = r / 2^shift
        shift -= 22;
        sigma = (ap_int<45>(1) << 20) - ((multiply_long(inverse_angle, sine) + (ap_int<61>(1) << (shift - 1))) >> shift);
        one_minus_cos = ((ap_uint<25>(1) << 24) - cosine + 8) >> 4;
        FOR_EACH_AXIS(i) increment_vector[i] = (half_angle[i] - ((multiply(half_angle[i], sigma) + (1 << 19)) >> 20) + 8) >> 4;     // h (1 - sigma)
    }
}

// q = q * (1 - one_minus_cos + increment_vector), then one Newton step towards |q| = 1. q = (q_w, q_v) is Q.23.
//   w' = w (1 - one_minus_cos) - q_v . increment_vector
//   v' = v (1 - one_minus_cos) + w increment_vector + q_v x increment_vector
static void advance_quaternion(ap_int<25> &q_w, ap_int<25> q_v[3], ap_uint<14> one_minus_cos,
                               const ap_int<18> increment_vector[3]) {
#pragma HLS INLINE
    ap_int<25> new_w, new_v[3];                             // |q| = 1 is 2^23, so 25 bit hold every component
    ap_int<48> w_sum = ap_int<48>(q_w) << 20;
    w_sum -= multiply(q_w, one_minus_cos);
    FOR_EACH_AXIS(i) w_sum -= multiply(q_v[i], increment_vector[i]);
    new_w = (w_sum + (1 << 19)) >> 20;
    FOR_EACH_AXIS(i) {
        const int next = (i + 1) % 3, after_next = (i + 2) % 3;
        ap_int<48> v_sum = ap_int<48>(q_v[i]) << 20;
        v_sum += multiply(q_w, increment_vector[i]) - multiply(q_v[i], one_minus_cos)                                  // the cross product is
               + multiply(q_v[next], increment_vector[after_next]) - multiply(q_v[after_next], increment_vector[next]);    // (next, after_next) terms
        new_v[i] = (v_sum + (1 << 19)) >> 20;
    }

    ap_int<56> norm_squared = multiply_long(new_w, new_w);                // Q.46
    FOR_EACH_AXIS(i) norm_squared += multiply_long(new_v[i], new_v[i]);
    const ap_int<16> half_error = ((ap_int<56>(1) << 46) - norm_squared + (1 << 23)) >> 24;      // (1 - |q|^2) / 2, Q.22
    q_w = new_w + ((multiply(new_w, half_error) + (1 << 22)) >> 23);                                      // q * (1 + half_error)
    FOR_EACH_AXIS(i) q_v[i] = new_v[i] + ((multiply(new_v[i], half_error) + (1 << 22)) >> 23);
}

// Rotate the acceleration x into the world frame: x + 2 w (v x x) + 2 v x (v x x). q is cut to 16 fraction bits so every
// product fits one DSP. The result has 10 more fraction bits than x (Q.16 m/s^2).
static void rotate_acceleration(ap_int<25> q_w, const ap_int<25> q_v[3], const ap_int<13> x[3], ap_int<24> world[3]) {
#pragma HLS INLINE
    const ap_int<18> w16 = (q_w + 64) >> 7;                 // q at Q.16
    ap_int<18> v16[3];
    ap_int<25> twice_cross[3];                              // 2 (v x x), 10 fraction bits
    FOR_EACH_AXIS(i) v16[i] = (q_v[i] + 64) >> 7;
    FOR_EACH_AXIS(i) {
        const int next = (i + 1) % 3, after_next = (i + 2) % 3;
        twice_cross[i] = (((multiply(x[after_next], v16[next]) - multiply(x[next], v16[after_next])) << 1) + 32) >> 6;
    }
    FOR_EACH_AXIS(i) {
        const int next = (i + 1) % 3, after_next = (i + 2) % 3;
        const ap_int<48> sum = (ap_int<48>(x[i]) << 26) + multiply(twice_cross[i], w16)                          // x + w (2 v x x)
                             + multiply(twice_cross[after_next], v16[next]) - multiply(twice_cross[next], v16[after_next]);   // + v x (2 v x x)
        world[i] = (sum + 32768) >> 16;
    }
}

// Read the window sample by sample, track the attitude and integrate the world acceleration twice (trapezoid rule):
//   velocity_sum = 2 * velocity,  position_sum = 4 * position   (no division by 2 or 4 needed)
// The position sum is kept at the 37 samples named by TRAJECTORY_SLOT; velocity_sum at the end is needed by stage 2.
// A sample takes about 62 products, so the one multiplier is busy nearly all the time: a new sample starts every 64 clocks
// (the attitude of the sample before is needed first, but that chain of products is shorter than 64 clocks).
static void integrate_window(hls::stream<ap_uint<96> > &window, ap_int<41> kept[TRAJECTORY_POINTS][3],
                             ap_int<33> velocity_sum[3]) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=multiply limit=1      // one multiplier and one table serve the whole stage
#pragma HLS ALLOCATION function instances=table_entries limit=1
    ap_int<25> q_w = 1 << 23, q_v[3] = {0, 0, 0};           // attitude quaternion, starts as identity
    ap_int<16> previous_gyro[3] = {0, 0, 0};
    ap_int<24> previous_world[3] = {0, 0, 0};
    ap_int<41> position_sum[3] = {0, 0, 0};
    FOR_EACH_AXIS(i) velocity_sum[i] = 0;

    for (int sample = 0; sample < WINDOW_SAMPLES; sample++) {
#pragma HLS PIPELINE II=64
        // -------- unpack: gx gy gz in bits 47:0, ax ay az in bits 95:48 --------
        const ap_uint<96> word = window.read();
        ap_int<16> gyro[3];
        ap_int<13> accel[3];
        FOR_EACH_AXIS(i) {
            gyro[i] = word(15 + 16 * i, 16 * i);
            const ap_int<16> raw = word(63 + 16 * i, 48 + 16 * i);
            accel[i] = raw > 4095 ? ap_int<13>(4095) : raw < -4096 ? ap_int<13>(-4096) : ap_int<13>(raw);    // clamp to 13 bit
        }

        // -------- attitude and world acceleration (no step before the first sample: identity) --------
        ap_int<24> world[3];
        if (sample == 0) {
            FOR_EACH_AXIS(i) world[i] = ap_int<24>(accel[i]) << 10;
        } else {
            ap_uint<14> one_minus_cos;
            ap_int<18> increment_vector[3];
            rotation_increment(gyro, previous_gyro, one_minus_cos, increment_vector);
            advance_quaternion(q_w, q_v, one_minus_cos, increment_vector);
            rotate_acceleration(q_w, q_v, accel, world);
        }

        // -------- integrate twice and keep the trajectory samples --------
        FOR_EACH_AXIS(i) {
            if (sample > 0) {
                const ap_int<33> new_velocity_sum = velocity_sum[i] + previous_world[i] + world[i];
                position_sum[i] += velocity_sum[i] + new_velocity_sum;
                velocity_sum[i] = new_velocity_sum;
            }
            previous_world[i] = world[i];
            previous_gyro[i] = gyro[i];
        }
        if (TRAJECTORY_SLOT[sample] != NOT_KEPT) FOR_EACH_AXIS(i) kept[TRAJECTORY_SLOT[sample]][i] = position_sum[i];
    }
}

// ============================================================
// STAGE 2: ENDPOINT VELOCITY CORRECTION
// ============================================================
// A gesture ends at rest, so the velocity error at the end is removed linearly: v(j) -= j / 146 * v_end. For the
// position sums that is - velocity_sum * k^2 / 146 (ENDPOINT_FIX) at sample k. Result: 23 bit positions, 1.6 um per LSB.
static void correct_endpoint(const ap_int<41> kept[TRAJECTORY_POINTS][3], const ap_int<33> velocity_sum[3],
                             ap_int<23> position[TRAJECTORY_POINTS][3]) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=multiply limit=1
    for (int point = 0; point < TRAJECTORY_POINTS; point++) {
        SEQUENTIAL
        FOR_EACH_AXIS(i) {
            const ap_int<41> drift = (multiply_long(ENDPOINT_FIX[point], velocity_sum[i]) + 512) >> 10;
            const ap_int<41> corrected = kept[point][i] - drift;
            const ap_int<41> rounded = (corrected + 512) >> 10;
            position[point][i] = rounded > 4194303 ? ap_int<23>(4194303)
                               : rounded < -4194304 ? ap_int<23>(-4194304) : ap_int<23>(rounded);     // saturate to 23 bit
        }
    }
}

// ============================================================
// STAGE 3: ARC LENGTH
// ============================================================
// segment[k] = length of the straight piece from point k to k + 1, arc[k] = path length up to point k (Q.2 position LSB,
// saturating at 25 bit). The whole path is arc[SEGMENTS].
static void arc_lengths(const ap_int<23> position[TRAJECTORY_POINTS][3], ap_uint<27> segment[SEGMENTS],
                        ap_uint<25> arc[TRAJECTORY_POINTS]) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=multiply limit=1
#pragma HLS ALLOCATION function instances=table_entries limit=1
    arc[0] = 0;
    for (int k = 0; k < SEGMENTS; k++) {
        SEQUENTIAL
        ap_uint<48> squared_length = 0;
        FOR_EACH_AXIS(i) {
            const ap_int<24> delta = position[k + 1][i] - position[k][i];
            squared_length += multiply_long(delta, delta);
        }
        segment[k] = squared_length != 0 ? square_root<48, 2>(squared_length) : ap_uint<27>(0);
        const ap_uint<28> next_arc = arc[k] + segment[k];
        arc[k + 1] = next_arc > 33554431 ? ap_uint<25>(33554431) : ap_uint<25>(next_arc);
    }
}

// ============================================================
// STAGE 4: RESAMPLE TO 16 POINTS
// ============================================================
// Point 0 is the origin, point 15 the end. Point m lies at the arc length m / 15 of the path: find the segment k that
// holds it, then interpolate between its two ends with t = (target - arc[k]) / segment[k].
static void resample(const ap_int<23> position[TRAJECTORY_POINTS][3], const ap_uint<27> segment[SEGMENTS],
                     const ap_uint<25> arc[TRAJECTORY_POINTS], ap_int<23> points[FEATURE_POINTS][3]) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=multiply limit=1
#pragma HLS ALLOCATION function instances=table_entries limit=1
    const ap_uint<25> length = arc[SEGMENTS];
    FOR_EACH_AXIS(i) {
        points[0][i] = 0;
        points[FEATURE_POINTS - 1][i] = position[SEGMENTS][i];
    }
    int k = 0;                                              // segment that holds the target, only moves forward
    ap_uint<20> fraction = 0;                               // point / 15, Q.20: added up, no multiplier needed
    for (int point = 1; point < FEATURE_POINTS - 1; point++) {
        SEQUENTIAL
        fraction += ONE_FIFTEENTH;
        const ap_uint<25> target = (multiply_long(fraction, length) + 524288) >> 20;                   // length * point / 15
        while (k < SEGMENTS - 1 && arc[k + 1] <= target) {
#pragma HLS LOOP_TRIPCOUNT min=0 max=35
            k++;
        }
        int shift;
        const ap_uint<18> inverse_segment = reciprocal<27>(segment[k] ? segment[k] : ap_uint<27>(1), shift);
        ap_uint<43> t = (multiply_long(inverse_segment, target - arc[k]) + (ap_int<61>(1) << (shift - 15))) >> (shift - 14);    // Q.14
        if (t > 16383) t = 16383;
        FOR_EACH_AXIS(i) {
            const ap_int<24> segment_delta = position[k + 1][i] - position[k][i];
            points[point][i] = position[k][i] + ((multiply(segment_delta, ap_int<16>(t)) + 8192) >> 14);
        }
    }
}

// ============================================================
// STAGE 5: FEATURES
// ============================================================
// points / max(length, 15 mm), Q.14, saturating at 17 bit: the shape no longer depends on its size
static void normalise_points(const ap_int<23> points[FEATURE_POINTS][3], ap_uint<25> length,
                             ap_int<17> normalised[FEATURE_POINTS][3]) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=multiply limit=1
#pragma HLS ALLOCATION function instances=table_entries limit=1
    int shift;
    const ap_uint<18> inverse_length = reciprocal<25>(length > MIN_LENGTH ? length : ap_uint<25>(MIN_LENGTH), shift);
    for (int point = 0; point < FEATURE_POINTS; point++) {
        SEQUENTIAL
        FOR_EACH_AXIS(i) {
            const ap_int<46> value = (ap_int<46>(multiply_long(inverse_length, points[point][i])) + (ap_int<46>(1) << (shift - 17))) >> (shift - 16);
            normalised[point][i] = value > 65535 ? ap_int<17>(65535) : value < -65536 ? ap_int<17>(-65536) : ap_int<17>(value);
        }
    }
}


// The 66 feature values, written in this order (Q.22 for chords and closure, Q.2 position LSB for the length):
//   4 chord channels x 16 points   squared distance between point m and point m + lag (lags 1, 2, 4, 8; at the end the last point is used)
//   path length
//   closure                        squared distance between end and start
static void write_features(const ap_int<17> normalised[FEATURE_POINTS][3], ap_uint<25> length,
                           hls::stream<ap_uint<27> > &features) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=multiply limit=1
    for (int channel = 0; channel < CHORD_CHANNELS; channel++) for (int point = 0; point < FEATURE_POINTS; point++) {
        SEQUENTIAL
        const int other = point + (1 << channel) < FEATURE_POINTS - 1 ? point + (1 << channel) : FEATURE_POINTS - 1;
        ap_uint<36> chord = 0;
        FOR_EACH_AXIS(i) {
            const ap_int<18> delta = normalised[point][i] - normalised[other][i];
            chord += multiply(delta, delta);
        }
        features.write(ap_uint<27>((chord + 32) >> 6));
    }
    features.write(length);

    ap_uint<35> closure = 0;
    FOR_EACH_AXIS(i) closure += multiply(normalised[FEATURE_POINTS - 1][i], normalised[FEATURE_POINTS - 1][i]);
    features.write(ap_uint<27>((closure + 32) >> 6));
}

// ============================================================
// TOP
// ============================================================
// window: 147 words of 96 bit from imu_window (gx gy gz in bits 47:0, ax ay az above, int16 Q6), stride 1.
// features: 66 words of 27 bit per window. Free running, no start/done. A window must arrive whole: if part of one is
// dropped, every later window is misaligned until the core is reset.
void geometry_features(hls::stream<ap_uint<96> > &window, hls::stream<ap_uint<27> > &features) {
#pragma HLS INTERFACE mode=ap_ctrl_none port=return
#pragma HLS INTERFACE mode=axis port=window
#pragma HLS INTERFACE mode=axis port=features

    // -------- 1. integrate the window: 37 positions --------
    ap_int<41> kept[TRAJECTORY_POINTS][3];
    ap_int<33> velocity_sum[3];
    integrate_window(window, kept, velocity_sum);

    // -------- 2. endpoint velocity correction --------
    ap_int<23> position[TRAJECTORY_POINTS][3];
    correct_endpoint(kept, velocity_sum, position);

    // -------- 3. arc length, 4. 16 points at equal arc length --------
    ap_uint<27> segment[SEGMENTS];
    ap_uint<25> arc[TRAJECTORY_POINTS];
    arc_lengths(position, segment, arc);
    ap_int<23> points[FEATURE_POINTS][3];
    resample(position, segment, arc, points);

    // -------- 5. features --------
    ap_int<17> normalised[FEATURE_POINTS][3];
    normalise_points(points, arc[SEGMENTS], normalised);
    write_features(normalised, arc[SEGMENTS], features);
}
