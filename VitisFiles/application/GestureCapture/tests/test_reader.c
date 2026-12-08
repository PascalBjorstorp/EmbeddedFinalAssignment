#include "capture_reader.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint32_t ram[4096];
static uint32_t change_after;
static unsigned reads;
static uint32_t read_word(uint32_t address)
{
    if (change_after && ++reads == 8) ram[0] = change_after;
    return ram[address/4];
}
static void fill(uint32_t sequence)
{
    uint32_t *p = ram + (CAPTURE_HEADER_BYTES+CAPTURE_SLOT_BYTES*(sequence%CAPTURE_SLOTS))/4;
    p[0] = sequence*CAPTURE_DECIMATION;
    for (unsigned m=0;m<3;m++) {
        p[1+3*m] = UINT32_C(0x0005FFFC);
        p[2+3*m] = UINT32_C(0x0001FFFA);
        p[3+3*m] = UINT32_C(0x0003FFFE);
    }
}
int main(void)
{
    struct capture_sample s;
    ram[2]=CAPTURE_FORMAT; ram[3]=CAPTURE_SLOTS;
    fill((CAPTURE_SLOTS+1)); ram[0]=(CAPTURE_SLOTS+2);
    assert(capture_read(read_word,(CAPTURE_SLOTS+1),&s)==CAPTURE_OK);
    assert(s.sequence==(CAPTURE_SLOTS+1) && s.source_index==((CAPTURE_SLOTS+1)*CAPTURE_DECIMATION));
    const int16_t expected[6]={1,-2,3,-4,5,-6};
    for (unsigned m=0;m<3;m++) assert(!memcmp(s.q6[m],expected,sizeof expected));
    assert(capture_read(read_word,(CAPTURE_SLOTS+2),&s)==CAPTURE_WAIT);
    assert(capture_read(read_word,2,&s)==CAPTURE_OVERRUN);
    ram[1]=3; assert(capture_read(read_word,(CAPTURE_SLOTS+1),&s)==CAPTURE_FAULT); ram[1]=0;
    ram[0]=0; assert(capture_read(read_word,(CAPTURE_SLOTS+1),&s)==CAPTURE_RESET);
    ram[0]=(CAPTURE_SLOTS+2); change_after=(2*CAPTURE_SLOTS+1); reads=0;
    assert(capture_read(read_word,(CAPTURE_SLOTS+1),&s)==CAPTURE_OVERRUN);
    change_after=0; ram[0]=0; fill(UINT32_MAX);
    assert(capture_read(read_word,UINT32_MAX,&s)==CAPTURE_OK);
    struct inference_result r;
    uint32_t base=RESULT_BASE/4;
    ram[base+2]=CAPTURE_FORMAT; ram[base+3]=CAPTURE_SLOTS;
    ram[base]=257;
    uint32_t bits=UINT32_C(1)<<27;
    for (unsigned i=0;i<9;++i) bits|=(i%5)<<(3*i);
    ram[base+4]=UINT32_MAX; ram[base+5]=bits;
    assert(result_read(read_word,256,&r)==CAPTURE_OK);
    assert(r.sequence==UINT32_MAX && r.bits==bits);
    assert(result_read(read_word,257,&r)==CAPTURE_WAIT);
    assert(result_read(read_word,1,&r)==CAPTURE_OVERRUN);
    ram[base+1]=5; assert(result_read(read_word,256,&r)==CAPTURE_FAULT); ram[base+1]=0;
    uint8_t packet[GESTURE_SAMPLE_SIZE];
    gesture_sample_packet(packet,&s);
    assert(packet[0]==0xD3 && packet[1]==0x91 && packet[2]==GESTURE_SAMPLE);
    assert(imu_crc16(packet,GESTURE_SAMPLE_SIZE-2)==(uint16_t)(packet[47]|(packet[48]<<8)));
    gesture_event_packet(packet,GESTURE_RESULT,r.sequence,r.bits);
    assert(imu_crc16(packet,GESTURE_EVENT_SIZE-2)==(uint16_t)(packet[11]|(packet[12]<<8)));
    puts("PASS: result ring and binary packet encoding");
    puts("PASS: PS ring reader, signed channel order, overwrite, reset, rollover and fault");
}

