// C-sim testbench shared by FIR_lowpass and IIR_lowpass (built with -DFILTER=<core>): replays test_data/<core>_in.txt
// and compares with the bit-exact model output (PCFiles/dataset/filterVectors.py). One line = six lanes GX GY GZ AX AY AZ.
// Each sample is applied as activate low, then high; a third call with activate still high must not take it again.
#include <cstdio>
#include <ap_int.h>

#ifndef FILTER
#error "build with -DFILTER=FIR_lowpass or -DFILTER=IIR_lowpass"
#endif

void FILTER(ap_uint<96> data_in, bool activate, ap_uint<96> &data_out, volatile bool &data_ready);

int main(int argc, char **argv) {
    if (argc != 3) {
        printf("usage: tb <in.txt> <expected.txt>\n");
        return 2;
    }
    const char *in_name = argv[1], *exp_name = argv[2];
    FILE *in = fopen(in_name, "r");
    FILE *exp = fopen(exp_name, "r");
    if (!in || !exp) {
        printf("cannot open %s / %s\n", in_name, exp_name);
        return 2;
    }

    int samples = 0, wrong = 0;
    int v[6], e[6];
    ap_uint<96> out = 0;
    volatile bool ready = false;
    while (fscanf(in, "%d %d %d %d %d %d", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 6) {
        if (fscanf(exp, "%d %d %d %d %d %d", &e[0], &e[1], &e[2], &e[3], &e[4], &e[5]) != 6) {
            printf("expected file ended after %d samples\n", samples);
            return 1;
        }
        ap_uint<96> word;
        for (int lane = 0; lane < 6; lane++) word(16 * lane + 15, 16 * lane) = v[lane];

        FILTER(word, false, out, ready);                // activate low: arms the edge detector
        FILTER(word, true, out, ready);                 // rising edge: the sample is filtered
        ap_uint<96> held = out;
        FILTER(word, true, held, ready);                // activate still high: no new sample
        samples++;

        bool bad = held != out;
        int got[6];
        for (int lane = 0; lane < 6; lane++) {
            got[lane] = int(ap_int<16>(out(16 * lane + 15, 16 * lane)));
            bad |= got[lane] != e[lane];
        }
        if (bad) {
            if (wrong < 5)
                printf("sample %d differs: got %d %d %d %d %d %d, expected %d %d %d %d %d %d%s\n", samples - 1,
                       got[0], got[1], got[2], got[3], got[4], got[5], e[0], e[1], e[2], e[3], e[4], e[5],
                       held != out ? " (taken again while activate was high)" : "");
            wrong++;
        }
    }
    int extra;
    if (fscanf(exp, "%d", &extra) == 1) {
        printf("expected file has more samples than the input\n");
        return 1;
    }
    printf("%s: %d samples, %d differ\n", wrong ? "FAIL" : "PASS", samples, wrong);
    return wrong ? 1 : 0;
}
