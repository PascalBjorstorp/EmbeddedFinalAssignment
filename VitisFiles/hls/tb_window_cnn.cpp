// C-sim testbench shared by the window classifiers direct_cnn and temporal_cnn (built with -DTOP=<core>): replays
// 147 lines "ax ay az gx gy gz" (Q12) per window and compares each class with the expected file (one class per line).
#include <cstdio>
#include <ap_int.h>
#include <hls_stream.h>

#ifndef TOP
#error "build with -DTOP=direct_cnn or -DTOP=temporal_cnn"
#endif

void TOP(hls::stream<ap_uint<96> > &samples, ap_uint<3> &predicted);

int main(int argc, char **argv) {
    if (argc != 3) {
        printf("usage: tb <in.txt> <expected.txt>\n");
        return 2;
    }
    FILE *in = fopen(argv[1], "r"), *exp = fopen(argv[2], "r");
    if (!in || !exp) {
        printf("cannot open %s / %s\n", argv[1], argv[2]);
        return 2;
    }
    int windows = 0, wrong = 0, expected;
    while (fscanf(exp, "%d", &expected) == 1) {
        hls::stream<ap_uint<96> > samples;
        for (int t = 0; t < 147; t++) {
            int v[6];
            if (fscanf(in, "%d %d %d %d %d %d", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) {
                printf("input ended in window %d\n", windows);
                return 1;
            }
            ap_uint<96> word;                                   // bus lanes from bit 0: GX GY GZ AX AY AZ
            for (int axis = 0; axis < 6; axis++) {
                const int lane = axis < 3 ? axis + 3 : axis - 3;
                word(16 * lane + 15, 16 * lane) = ap_uint<16>(v[axis]);
            }
            samples.write(word);
        }
        ap_uint<3> predicted = 0;
        TOP(samples, predicted);
        if (int(predicted) != expected || !samples.empty()) {
            if (wrong < 5) printf("window %d differs: got %d, expected %d\n", windows, int(predicted), expected);
            wrong++;
        }
        windows++;
    }
    int extra;
    if (windows == 0 || fscanf(in, "%d", &extra) == 1) {
        printf("vector files do not match (%d windows)\n", windows);
        return 1;
    }
    printf("%s: %d windows, %d differ\n", wrong ? "FAIL" : "PASS", windows, wrong);
    return wrong ? 1 : 0;
}
