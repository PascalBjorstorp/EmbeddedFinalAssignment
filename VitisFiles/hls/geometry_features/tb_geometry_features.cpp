// tb_geometry_features.cpp - C simulation testbench of the geometry features core (geometry_features.cpp)
//
// Slides 147-sample windows (stride 1, like imu_window) over recorded samples of each input mode and compares the 66
// feature values of every window BIT-EXACTLY with the integer model CNN_geo/geometryCnnModel.py (`geometryCnnModel.py
// --vectors` writes both files). Returns 0 only if every window matches.
//
//   tb_geometry_features [features_in.txt features_expected.txt]
//
// features_in.txt        one line per sample "mode ax ay az gx gy gz"; the samples of one mode follow each other
// features_expected.txt  one line per window "mode f0 .. f65", in the order of the input
#include <cstdio>
#include <vector>
#include <ap_int.h>
#include <hls_stream.h>

// the top function of geometry_features.cpp (declared here, so the testbench needs no header)
void geometry_features(hls::stream<ap_uint<96> > &window, hls::stream<ap_uint<27> > &features);

static const int WINDOW_SAMPLES = 147;
static const int FEATURE_VALUES = 66;
static const int INPUT_MODES = 4;                 // the mode column is 0..3
static const int REPORTED_MISMATCHES = 5;         // only the first mismatching windows are printed

int main(int argc, char **argv)
{
    // -------- OPEN THE INPUT AND THE EXPECTED OUTPUT --------
    const char *input_name = argc > 2 ? argv[1] : "test_data/features_in.txt";
    const char *expected_name = argc > 2 ? argv[2] : "test_data/features_expected.txt";
    FILE *input_file = fopen(input_name, "r");
    FILE *expected_file = fopen(expected_name, "r");
    if (!input_file || !expected_file) {
        printf("cannot open %s / %s\n", input_name, expected_name);
        return 2;
    }

    std::vector<ap_uint<96> > sample_history[INPUT_MODES];     // every sample read so far, per input mode
    int window_count = 0, mismatch_count = 0;
    int sample[7];                                  // mode ax ay az gx gy gz

    int fields;
    while ((fields = fscanf(input_file, "%d %d %d %d %d %d %d", &sample[0], &sample[1], &sample[2], &sample[3], &sample[4], &sample[5], &sample[6])) == 7) {
        if (sample[0] < 0 || sample[0] >= INPUT_MODES) {
            printf("input mode %d is outside 0..%d\n", sample[0], INPUT_MODES - 1);
            return 1;
        }
        // -------- PACK THE SAMPLE like imu_window: gx gy gz in the low 48 bits, ax ay az above them --------
        ap_uint<96> word;
        word(63, 48) = sample[1];  word(79, 64) = sample[2];  word(95, 80) = sample[3];     // ax ay az
        word(15, 0) = sample[4];   word(31, 16) = sample[5];  word(47, 32) = sample[6];     // gx gy gz
        std::vector<ap_uint<96> > &history = sample_history[sample[0]];
        history.push_back(word);
        if (history.size() < WINDOW_SAMPLES) continue;                    // the first window needs 147 samples

        int expected_mode, expected[FEATURE_VALUES];
        bool complete = fscanf(expected_file, "%d", &expected_mode) == 1;
        for (int i = 0; complete && i < FEATURE_VALUES; i++) complete = fscanf(expected_file, "%d", &expected[i]) == 1;
        if (!complete) {
            printf("expected file ended after %d windows\n", window_count);
            return 1;
        }

        // -------- RUN THE LAST 147 SAMPLES OF THIS MODE THROUGH THE CORE --------
        hls::stream<ap_uint<96> > window;
        hls::stream<ap_uint<27> > features;
        for (int j = 0; j < WINDOW_SAMPLES; j++) window.write(history[history.size() - WINDOW_SAMPLES + j]);
        geometry_features(window, features);
        window_count++;

        // -------- COMPARE the 66 feature values --------
        bool mismatch = expected_mode != sample[0] || features.size() != FEATURE_VALUES || !window.empty();     // the core takes all 147 words
        int first_difference = -1;
        for (int i = 0; i < FEATURE_VALUES && !features.empty(); i++) {
            if (int(features.read()) != expected[i]) {
                mismatch = true;
                if (first_difference < 0) first_difference = i;
            }
        }
        if (mismatch && mismatch_count++ < REPORTED_MISMATCHES)
            printf("window %d differs (first at feature %d)\n", window_count, first_difference);
    }

    if (fields != EOF) {                            // a row that ended early is not the end of the file
        printf("an input row after window %d is incomplete\n", window_count);
        return 1;
    }
    int surplus;
    if (fscanf(expected_file, "%d", &surplus) == 1) {
        printf("expected file has more windows than the input\n");
        return 1;
    }
    if (window_count == 0) {
        printf("FAIL: no window was tested\n");
        return 1;
    }
    printf("%s: %d windows, %d differ\n", mismatch_count ? "FAIL" : "PASS", window_count, mismatch_count);
    return mismatch_count ? 1 : 0;
}
