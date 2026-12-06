#ifndef IMU_STREAM_H
#define IMU_STREAM_H

#include <stdint.h>

/* UART wire format (19 bytes, little-endian):
 *   [0] sync/type: A5 data, 5A stream start/reset
 *   [1..4] zero-based BRAM producer sequence
 *   [5..16] AX AY AZ GX GY GZ, signed int16 bit patterns
 *   [17..18] CRC-16/CCITT-FALSE of bytes 0..16 (poly 1021, init FFFF)
 */
#define IMU_SYNC_DATA       0xA5U
#define IMU_SYNC_RESET      0x5AU
#define IMU_PACKET_SIZE     19U
#define IMU_BUFFER_SAMPLES  512U

static inline uint16_t imu_crc16(const uint8_t *data, unsigned length)
{
    uint16_t crc = 0xFFFFU;
    /* Equivalent byte-wise CCITT update: no bit loop or lookup table. */
    while (length--)
    {
        uint16_t x = (crc >> 8) ^ *data++;
        x ^= x >> 4;
        crc = (uint16_t)((crc << 8) ^ (x << 12) ^ (x << 5) ^ x);
    }
    return crc;
}

static inline void imu_encode_packet(uint8_t *packet, uint8_t type,
                                      uint32_t sequence, const uint16_t values[6])
{
    packet[0] = type;
    for (unsigned i = 0; i < 4; i++)
        packet[1 + i] = (uint8_t)(sequence >> (8U * i));
    for (unsigned i = 0; i < 6; i++)
    {
        packet[5 + 2*i] = (uint8_t)values[i];
        packet[6 + 2*i] = (uint8_t)(values[i] >> 8);
    }
    uint16_t crc = imu_crc16(packet, 17);
    packet[17] = (uint8_t)crc;
    packet[18] = (uint8_t)(crc >> 8);
}

static inline void imu_unpack_words(uint32_t w0, uint32_t w1, uint32_t w2,
                                     uint16_t values[6])
{
    values[0] = (uint16_t)(w1 >> 16);  /* AX */
    values[1] = (uint16_t)w2;          /* AY */
    values[2] = (uint16_t)(w2 >> 16);  /* AZ */
    values[3] = (uint16_t)w0;          /* GX */
    values[4] = (uint16_t)(w0 >> 16);  /* GY */
    values[5] = (uint16_t)w1;          /* GZ */
}

/* A modular forward step below 2^31 includes ordinary counter rollover.
 * Reset exactly near rollover is inherently ambiguous without an FPGA epoch.
 */
static inline int imu_counter_reset(uint32_t previous, uint32_t current)
{
    return (uint32_t)(current - previous) >= UINT32_C(0x80000000);
}

/* Leave one slot unused by the consumer: the producer can be writing it
 * even before the next commit increments the counter.
 */
static inline uint32_t imu_safe_read_sequence(uint32_t read, uint32_t write)
{
    return (uint32_t)(write - read) >= IMU_BUFFER_SAMPLES
        ? write - (IMU_BUFFER_SAMPLES - 1U) : read;
}

static inline int imu_snapshot_valid(uint32_t read, uint32_t write)
{
    uint32_t age = write - read;
    return age > 0U && age < IMU_BUFFER_SAMPLES;
}
#endif
