#ifndef CAPTURE_READER_H
#define CAPTURE_READER_H
#include <stdint.h>
#include "imu_stream.h"

#define CAPTURE_BASE UINT32_C(0x40000000)
#define CAPTURE_FORMAT UINT32_C(0x494D5531)
#define CAPTURE_SLOTS UINT32_C(256)
#define CAPTURE_HEADER_BYTES UINT32_C(64)
#define CAPTURE_SLOT_BYTES UINT32_C(40)
#define CAPTURE_DECIMATION UINT32_C(16)
#define RESULT_BASE (CAPTURE_HEADER_BYTES + CAPTURE_SLOTS*CAPTURE_SLOT_BYTES)
#define RESULT_HEADER_BYTES UINT32_C(16)
#define RESULT_SLOT_BYTES UINT32_C(8)

enum capture_result {
    CAPTURE_OK, CAPTURE_WAIT, CAPTURE_OVERRUN, CAPTURE_FAULT, CAPTURE_RESET
};
struct capture_sample {
    uint32_t sequence;
    uint32_t source_index;
    int16_t q6[3][6]; /* Raw/FIR/IIR; AX AY AZ GX GY GZ. */
};
typedef uint32_t (*capture_read_word)(uint32_t byte_offset);

static inline int capture_ready(capture_read_word read)
{
    return read(8) == CAPTURE_FORMAT && read(12) == CAPTURE_SLOTS;
}

static inline enum capture_result capture_read(capture_read_word read,
                                               uint32_t sequence,
                                               struct capture_sample *sample)
{
    if (!capture_ready(read)) return CAPTURE_WAIT;
    if (read(4)) return CAPTURE_FAULT;
    uint32_t before = read(0);
    uint32_t age = before - sequence;
    if (!age) return CAPTURE_WAIT;
    if (age >= UINT32_C(0x80000000)) return CAPTURE_RESET;
    /* The oldest physical slot may be in the process of being overwritten. */
    if (age >= CAPTURE_SLOTS) return CAPTURE_OVERRUN;

    const uint32_t base = CAPTURE_HEADER_BYTES
                        + CAPTURE_SLOT_BYTES * (sequence % CAPTURE_SLOTS);
    uint32_t source = read(base);
    for (unsigned mode = 0; mode < 3; ++mode) {
        uint32_t a = read(base + 4 + 12*mode);
        uint32_t b = read(base + 8 + 12*mode);
        uint32_t c = read(base + 12 + 12*mode);
        /* PL word ordering: GX/GY, GZ/AX, AY/AZ (low/high halfwords). */
        sample->q6[mode][0] = (int16_t)(b >> 16);
        sample->q6[mode][1] = (int16_t)c;
        sample->q6[mode][2] = (int16_t)(c >> 16);
        sample->q6[mode][3] = (int16_t)a;
        sample->q6[mode][4] = (int16_t)(a >> 16);
        sample->q6[mode][5] = (int16_t)b;
    }
    uint32_t after = read(0);
    if (read(4)) return CAPTURE_FAULT;
    if ((after-before) >= UINT32_C(0x80000000)) return CAPTURE_RESET;
    age = after-sequence;
    if (!age || age >= UINT32_C(0x80000000)) return CAPTURE_RESET;
    if (age >= CAPTURE_SLOTS) return CAPTURE_OVERRUN;
    if (source != sequence*CAPTURE_DECIMATION) return CAPTURE_RESET;
    sample->sequence = sequence;
    sample->source_index = source;
    return CAPTURE_OK;
}
struct inference_result {
    uint32_t sequence;
    uint32_t bits;
};

static inline int result_ready(capture_read_word read)
{
    return read(RESULT_BASE+8) == CAPTURE_FORMAT &&
           read(RESULT_BASE+12) == CAPTURE_SLOTS;
}

static inline enum capture_result result_read(capture_read_word read,
                                              uint32_t ordinal,
                                              struct inference_result *result)
{
    if (!result_ready(read)) return CAPTURE_WAIT;
    if (read(RESULT_BASE+4)) return CAPTURE_FAULT;
    uint32_t before = read(RESULT_BASE);
    uint32_t age = before-ordinal;
    if (!age) return CAPTURE_WAIT;
    if (age >= UINT32_C(0x80000000)) return CAPTURE_RESET;
    if (age >= CAPTURE_SLOTS) return CAPTURE_OVERRUN;

    uint32_t base = RESULT_BASE + RESULT_HEADER_BYTES
                  + RESULT_SLOT_BYTES*(ordinal % CAPTURE_SLOTS);
    uint32_t sequence = read(base);
    uint32_t bits = read(base+4);
    uint32_t after = read(RESULT_BASE);
    if (read(RESULT_BASE+4)) return CAPTURE_FAULT;
    if (imu_counter_reset(before,after)) return CAPTURE_RESET;
    age = after-ordinal;
    if (!age || age >= UINT32_C(0x80000000)) return CAPTURE_RESET;
    if (age >= CAPTURE_SLOTS) return CAPTURE_OVERRUN;
    if (!(bits & (UINT32_C(1)<<27))) return CAPTURE_RESET;
    for (unsigned i=0; i<9; ++i)
        if (((bits>>(3*i))&7U)>4U && ((bits>>(3*i))&7U)!=7U) return CAPTURE_RESET;
    result->sequence = sequence;
    result->bits = bits;
    return CAPTURE_OK;
}

/* Gesture UART protocol v1: D3 91, type, LE uint32 sequence, payload, CRC16.
 * SAMPLE payload: source_index + 18 signed Q6 channels.
 * RESULT payload: the nine packed classes and scheduler status.
 * RESET payload: next result ordinal; FAULT payload: source/code.
 */
enum gesture_packet { GESTURE_SAMPLE=1, GESTURE_RESULT=2, GESTURE_RESET=3, GESTURE_FAULT=4 };
#define GESTURE_SAMPLE_SIZE 49U
#define GESTURE_EVENT_SIZE 13U

static inline void put_le32(uint8_t *p, uint32_t word)
{
    for (unsigned i=0; i<4; ++i) p[i] = (uint8_t)(word>>(8*i));
}
static inline void gesture_header(uint8_t *p, uint8_t type, uint32_t sequence, uint32_t value)
{
    p[0]=0xD3; p[1]=0x91; p[2]=type;
    put_le32(p+3,sequence);
    put_le32(p+7,value);
}
static inline void gesture_crc(uint8_t *p, unsigned size)
{
    uint16_t crc=imu_crc16(p,size-2);
    p[size-2]=(uint8_t)crc;
    p[size-1]=(uint8_t)(crc>>8);
}
static inline void gesture_sample_packet(uint8_t *p, const struct capture_sample *sample)
{
    gesture_header(p,GESTURE_SAMPLE,sample->sequence,sample->source_index);
    unsigned n=11;
    for (unsigned m=0;m<3;++m)
        for (unsigned c=0;c<6;++c) {
            uint16_t value=(uint16_t)sample->q6[m][c];
            p[n++]=(uint8_t)value;
            p[n++]=(uint8_t)(value>>8);
        }
    gesture_crc(p,GESTURE_SAMPLE_SIZE);
}
static inline void gesture_event_packet(uint8_t *p, uint8_t type, uint32_t sequence, uint32_t value)
{
    gesture_header(p,type,sequence,value);
    gesture_crc(p,GESTURE_EVENT_SIZE);
}
#endif
