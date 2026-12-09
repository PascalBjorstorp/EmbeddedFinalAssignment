// C simulation of direct_cnn against the exported fixed-point validation predictions.
#include <cstdio>
#include <hls_stream.h>
#include <ap_int.h>

void direct_cnn(hls::stream<ap_uint<96> > &samples, ap_uint<3> &predicted);

static const int WINDOW_SAMPLES = 147;
static const int CHANNELS = 6;

int main(int argc, char **argv) {
    if (argc != 3) {
        std::printf("usage: tb_direct_cnn validation_input_q12.txt validation_expected_fixed.txt\n");
        return 2;
    }
    FILE *input_file = std::fopen(argv[1], "r");
    FILE *expected_file = std::fopen(argv[2], "r");
    if (!input_file || !expected_file) {
        std::printf("cannot open %s / %s\n", argv[1], argv[2]);
        if (input_file) std::fclose(input_file);
        if (expected_file) std::fclose(expected_file);
        return 2;
    }

    int windows = 0;
    int mismatches = 0;
    int expected;
    while (std::fscanf(expected_file, "%d", &expected) == 1) {
        if (expected < 0 || expected > 4) {
            std::printf("invalid expected class %d at window %d\n", expected, windows);
            std::fclose(input_file);
            std::fclose(expected_file);
            return 1;
        }
        hls::stream<ap_uint<96> > samples;
        for (int time = 0; time < WINDOW_SAMPLES; ++time) {
            int axes[CHANNELS];
            for (int channel = 0; channel < CHANNELS; ++channel) {
                if (std::fscanf(input_file, "%d", &axes[channel]) != 1
                    || axes[channel] < -32768 || axes[channel] > 32767) {
                    std::printf("invalid or missing Q12 input at window %d, sample %d, channel %d\n",
                                windows, time, channel);
                    std::fclose(input_file);
                    std::fclose(expected_file);
                    return 1;
                }
            }

            ap_uint<96> packed = 0;
            packed(63, 48) = ap_uint<16>(axes[0]);
            packed(79, 64) = ap_uint<16>(axes[1]);
            packed(95, 80) = ap_uint<16>(axes[2]);
            packed(15, 0) = ap_uint<16>(axes[3]);
            packed(31, 16) = ap_uint<16>(axes[4]);
            packed(47, 32) = ap_uint<16>(axes[5]);
            samples.write(packed);
        }

        ap_uint<3> predicted = 0;
        direct_cnn(samples, predicted);
        const bool mismatch = !samples.empty() || int(predicted) != expected;
        if (mismatch) {
            if (mismatches < 5) {
                std::printf("window %d differs: got class %d, expected %d%s\n",
                            windows, int(predicted), expected,
                            samples.empty() ? "" : " (input samples remain)");
            }
            ++mismatches;
        }
        ++windows;
    }

    int extra;
    const bool surplus_input = std::fscanf(input_file, "%d", &extra) == 1;
    std::fclose(input_file);
    std::fclose(expected_file);
    if (windows == 0 || surplus_input) {
        std::printf("invalid vector files: windows=%d, surplus input=%s\n",
                    windows, surplus_input ? "yes" : "no");
        return 1;
    }
    std::printf("%s: %d windows, %d differ\n",
                mismatches ? "FAIL" : "PASS", windows, mismatches);
    return mismatches ? 1 : 0;
}
