#include "snn.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
uint32_t read_unsigned(std::istream &input, int bytes) {
    uint32_t result = 0;
    for (int i = 0; i < bytes; ++i) {
        const int byte = input.get();
        if (byte == std::char_traits<char>::eof()) {
            throw std::runtime_error("Truncated golden vector file");
        }
        result |= static_cast<uint32_t>(byte) << (8 * i);
    }
    return result;
}

snn::Sample read_sample(std::istream &input) {
    snn::Sample sample = 0;
    // Archive order is AX,AY,AZ,GX,GY,GZ; emulate the actual VHDL producer.
    constexpr int physical_lanes[] = {3, 4, 5, 0, 1, 2};
    for (int lane : physical_lanes) {
        sample.range(16 * lane + 15, 16 * lane) = read_unsigned(input, 2);
    }
    return sample;
}
}  // namespace

int main(int argc, char **argv) {
    using namespace snn;
    constexpr const char *modes[] = {"FIR", "IIR", "unfiltered"};
    constexpr const char *labels[] = {"idle", "square", "triangle", "circle", "stroke"};
    constexpr int rows_per_mode = 299;
    const bool smoke = argc == 2 && std::string(argv[1]) == "--smoke";
    const bool class_only = argc == 2 && std::string(argv[1]) == "--class-only";
    if (argc != 1 && !smoke && !class_only) {
        std::cerr << "Usage: " << argv[0] << " [--smoke | --class-only]\n";
        return 2;
    }
    try {
        std::ifstream input("test_data/snn_vectors.bin", std::ios::binary);
        char magic[8] = {};
        if (!input.read(magic, sizeof magic) || std::string(magic, sizeof magic) != "SNNV3Q12") {
            throw std::runtime_error("Cannot read test_data/snn_vectors.bin. Run import_golden.py first.");
        }
        hls::stream<Sample> samples("samples");
        hls::stream<Result> results("results");
        int passed = 0, trace_count = 0;
        for (const char *mode : modes) {
            int mode_count = 0, mode_traces = 0;
            for (int row = 0; row < rows_per_mode; ++row) {
                Sample window[window_samples];
                for (auto &sample : window) sample = read_sample(input);
                int32_t expected[classes];
                for (auto &score : expected) {
                    const ap_int<32> signed_code(read_unsigned(input, 4));
                    score = signed_code.to_int();
                }
                const unsigned expected_class = read_unsigned(input, 1);
                const bool has_trace = read_unsigned(input, 1) != 0;
                if (has_trace) {
                    uint16_t encoder[encoder_channels] = {};
                    for (int tick = 0; tick < window_samples * ticks_per_sample; ++tick) {
                        const uint16_t expected_bits = read_unsigned(input, 2);
                        const uint16_t actual_bits = encode_tick(window[tick / ticks_per_sample], encoder);
                        if (actual_bits != expected_bits) {
                            std::cerr << mode << " window " << row << " encoder tick " << tick
                                      << " expected 0x" << std::hex << expected_bits
                                      << ", got 0x" << actual_bits << '\n';
                            return 1;
                        }
                    }
                    ++mode_traces;
                }
                // First traced row of each mode makes a short C/RTL smoke run.
                if (smoke && mode_count != 0) continue;
                for (const auto &sample : window) samples.write(sample);
                if (class_only) {
                    ap_uint<3> prediction = 0;
                    SNNClassify(samples, prediction);
                    if (!samples.empty() || prediction.to_uint() != expected_class + 1) {
                        std::cerr << mode << " window " << row << " expected prediction "
                                  << expected_class + 1 << ", got " << prediction.to_uint() << '\n';
                        return 1;
                    }
                    ++mode_count;
                    continue;
                }
                SNN(samples, results);
                if (!samples.empty() || results.empty()) {
                    throw std::runtime_error("Unexpected sample/result transaction length");
                }
                const Result packed = results.read();
                if (!results.empty()) throw std::runtime_error("Extra result word");
                for (int c = 0; c < classes; ++c) {
                    const ap_int<32> score = packed.range(32 * c + 31, 32 * c);
                    if (score.to_int() != expected[c]) {
                        std::cerr << mode << " window " << row << " class " << labels[c]
                                  << " expected Q12 score " << expected[c] << ", got " << score.to_int()
                                  << (has_trace ? " (encoder trace matched)" : " (no encoder trace for this row)")
                                  << '\n';
                        return 1;
                    }
                }
                const unsigned winner = ap_uint<8>(packed.range(167, 160)).to_uint();
                if (winner != expected_class) {
                    std::cerr << mode << " window " << row << " expected class " << expected_class
                              << ", got " << winner << '\n';
                    return 1;
                }
                ++mode_count;
            }
            passed += mode_count;
            trace_count += mode_traces;
            std::cout << mode << ": " << mode_count << " windows, ";
            if (!class_only) std::cout << mode_count * classes << " raw scores, ";
            std::cout << mode_traces << " encoder traces matched\n";
        }
        if (input.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("Unexpected trailing golden vector data");
        }
        std::cout << "PASS: " << passed << " windows, ";
        if (!class_only) std::cout << passed * classes << " raw scores, ";
        std::cout << trace_count << " encoder traces matched\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
    return 0;
}
