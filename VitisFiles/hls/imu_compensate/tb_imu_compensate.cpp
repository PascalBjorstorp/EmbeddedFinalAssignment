// C simulation testbench: replays raw samples through imu_compensate() and compares every output
// with the bit-exact Python model (PCFiles/dataset/imu_compensator.py --vectors).
//
//   tb_imu_compensate imu_comp_in.txt imu_comp_expected.txt
//
// in : one line per sample "ax ay az gx gy gz"
// exp: one line per sample "valid ax ay az gx gy gz gate tracking" (valid = 0 while initialising)
#include <cstdio>
#include <ap_int.h>

void imu_compensate(ap_uint<96> data_in, ap_uint<96> &data_out, ap_uint<2> &status);

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s INPUT EXPECTED\n", argv[0]);
        return 2;
    }
    const char *in_name = argv[1];
    const char *exp_name = argv[2];
    FILE *in = fopen(in_name, "r");
    FILE *exp = fopen(exp_name, "r");
    if (!in || !exp) {
        printf("cannot open %s / %s\n", in_name, exp_name);
        return 2;
    }

    int samples = 0, outputs = 0, wrong = 0;
    int v[6], e[9];
    while (fscanf(in, "%d %d %d %d %d %d", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 6) {
        if (fscanf(exp, "%d %d %d %d %d %d %d %d %d", &e[0], &e[1], &e[2], &e[3], &e[4], &e[5], &e[6], &e[7], &e[8]) != 9) {
            printf("expected file ended after %d samples\n", samples);
            return 1;
        }
        ap_uint<96> word;
        word(63, 48) = v[0];  word(79, 64) = v[1];  word(95, 80) = v[2];    // ax ay az
        word(15, 0) = v[3];   word(31, 16) = v[4];  word(47, 32) = v[5];    // gx gy gz
        ap_uint<96> out = 0;
        ap_uint<2> status = 0;
        imu_compensate(word, out, status);
        samples++;
        if (!e[0]) continue;                                                // still initialising: no output

        const int got[8] = {int(ap_int<16>(out(63, 48))), int(ap_int<16>(out(79, 64))), int(ap_int<16>(out(95, 80))),
                            int(ap_int<16>(out(15, 0))), int(ap_int<16>(out(31, 16))), int(ap_int<16>(out(47, 32))),
                            int(status[0]), int(status[1])};
        bool bad = false;
        for (int i = 0; i < 8; i++) bad |= got[i] != e[i + 1];
        if (bad && wrong++ < 5)
            printf("output %d differs: got %d %d %d %d %d %d | %d %d, expected %d %d %d %d %d %d | %d %d\n", outputs,
                   got[0], got[1], got[2], got[3], got[4], got[5], got[6], got[7],
                   e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8]);
        outputs++;
    }
    int extra;
    if (fscanf(exp, "%d", &extra) == 1) {
        printf("expected file has more samples than the input\n");
        return 1;
    }
    printf("%s: %d samples, %d outputs, %d differ\n", wrong ? "FAIL" : "PASS", samples, outputs, wrong);
    return wrong ? 1 : 0;
}
