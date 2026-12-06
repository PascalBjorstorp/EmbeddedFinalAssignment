/*
 * IMU_BRAM_UART.c
 *
 * CPU-side application for reading every new IMU sample
 * from FPGA BRAM and transmitting it over UART.
 *
 * BRAM layout:
 *
 *   Word 0:
 *      write_count
 *
 *
 *   Each IMU sample occupies 3 x 32-bit words:
 *      Word 0: [31:16] GY | [15:0] GX
 *      Word 1: [31:16] AX | [15:0] GZ
 *      Word 2: [31:16] AZ | [15:0] AY
 *
 *
 * Circular buffer:
 *      512 samples
 *
 * UART:
 *      4000000 baud, 8N1; binary sequence + payload + CRC16
 */

#include "platform.h"
#include "xil_printf.h"
#include "xparameters.h"
#include "xil_types.h"
#include "xstatus.h"
#include "xbram.h"
#include "sleep.h"
#include "xuartps.h"
#include "imu_stream.h"


/*  --------
 * Configuration
 *  -------- */
#define UART_BASEADDR STDOUT_BASEADDRESS
#ifndef UART_BAUD_RATE
#define UART_BAUD_RATE      4000000U
#endif
#define BUFFER_SAMPLES      IMU_BUFFER_SAMPLES
#define WORDS_PER_SAMPLE    3U

#define POLL_PERIOD_US      50U
/*
 * CPU read/output frequency.
 * Poll only when caught up; drain pending samples without an artificial delay.
 */

/*  --------
 * BRAM driver
 *  -------- */
XBram Bram;
XBram_Config *ConfigPtr;

/*
 * Access BRAM using 32-bit word indices.
 * MYMEM_u(0) -> byte address 0x0000
 * MYMEM_u(1) -> byte address 0x0004
 * MYMEM_u(2) -> byte address 0x0008
 */
#define MYMEM_u(A) ((volatile u32 *)ConfigPtr->BaseAddress)[A]

int initBRAM(void);
static int initUART(void);
static void sendPacket(const u8 *packet);
static void resetStream(u32 *read_sequence, u32 *last_write, u32 sequence);
static u32 readBRAMWord(u32 index);
static u32 readProducerSequence(void);
static int observeProducer(u32 *read_sequence, u32 *last_write, u32 *write_sequence);
/* =============================================================
 * MAIN
 * ============================================================= */
int main(void)
{
    // Variables for producer/consumer synchronization
    u32 write_sequence;
    u32 read_sequence;
    u32 last_write;
    // Variables for locating samples in buffer
    u32 word_index;

    // Raw 32-bit BRAM words
    u32 word0;
    u32 word1;
    u32 word2;

    // Unpacked signed 16-bit data (raw two's-complement bit patterns)
    uint16_t values[6];
    u8 packet[IMU_PACKET_SIZE];

    /* Initialize Zynq platform */
    init_platform();

    /* Initialize BRAM */
    if (initBRAM() != XST_SUCCESS || initUART() != XST_SUCCESS)
    {
        cleanup_platform();
        return XST_FAILURE;
    }

    // Makes sure only data after CPU side boot is loaded.
    // Send a CRC-protected stream-start marker instead of ASCII on the binary UART.
    resetStream(&read_sequence, &last_write, readProducerSequence());

    while (1)
    {
        // Unsigned subtraction supports natural 32-bit counter rollover.
        // A backwards jump outside the forward half-range denotes a new epoch.
        if (!observeProducer(&read_sequence, &last_write, &write_sequence))
            continue;

        // Reserve the oldest slot: it may already be undergoing a producer write.
        // A skipped sequence remains visible as a gap on the PC.
        read_sequence = imu_safe_read_sequence(read_sequence, write_sequence);
        if (read_sequence == write_sequence)
        {
            usleep(POLL_PERIOD_US);
            continue;
        }

        word_index = 1U + (read_sequence % BUFFER_SAMPLES) * WORDS_PER_SAMPLE;

        word0 = readBRAMWord(word_index);
        word1 = readBRAMWord(word_index + 1U);
        word2 = readBRAMWord(word_index + 2U);

        // Recheck the producer counter AFTER reading all three words.
        // If the producer reached this slot, discard the local snapshot.
        if (!observeProducer(&read_sequence, &last_write, &write_sequence) ||
            !imu_snapshot_valid(read_sequence, write_sequence))
            continue;

        // Unpack raw signed 16-bit channels in PC order: AX AY AZ GX GY GZ.
        imu_unpack_words(word0, word1, word2, values);
        imu_encode_packet(packet, IMU_SYNC_DATA, read_sequence, values);
        read_sequence++;
        sendPacket(packet);
    }
}

/* Device-memory reads, ordered across the producer-counter checks. */
static u32 readBRAMWord(u32 index)
{
    u32 value = MYMEM_u(index);
    __asm__ volatile ("dmb sy" ::: "memory");
    return value;
}

/* The producer counter is in dual-port BRAM. Two matching reads reduce
 * the chance of accepting a transient value during a concurrent commit.
 * Payload safety is checked separately using the before/after counters.
 */
static u32 readProducerSequence(void)
{
    u32 previous = readBRAMWord(0);
    for (;;)
    {
        u32 current = readBRAMWord(0);
        if (previous == current)
            return current;
        previous = current;
    }
}

static void sendPacket(const u8 *packet)
{
    // Drain the pending packet into the TX FIFO without waiting on each byte.
    // Never start a new packet until all bytes of the previous one are queued.
    for (u32 sent = 0; sent < IMU_PACKET_SIZE;)
        if (!XUartPs_IsTransmitFull(UART_BASEADDR))
            XUartPs_WriteReg(UART_BASEADDR, XUARTPS_FIFO_OFFSET, packet[sent++]);
}

static void resetStream(u32 *read_sequence, u32 *last_write, u32 sequence)
{
    const uint16_t values[6] = {0};
    u8 packet[IMU_PACKET_SIZE];
    *read_sequence = *last_write = sequence;
    imu_encode_packet(packet, IMU_SYNC_RESET, sequence, values);
    sendPacket(packet);
}

static int observeProducer(u32 *read_sequence, u32 *last_write, u32 *write_sequence)
{
    *write_sequence = readProducerSequence();
    if (imu_counter_reset(*last_write, *write_sequence))
    {
        resetStream(read_sequence, last_write, *write_sequence);
        return 0;
    }
    *last_write = *write_sequence;
    return 1;
}

/* =============================================================
 * BRAM INITIALIZATION
 * ============================================================= */
int initBRAM(void)
{
    xil_printf("Initializing block RAM...\r\n");

    ConfigPtr = XBram_LookupConfig(XPAR_AXI_BRAM_CTRL_0_BASEADDR);

    if (ConfigPtr == NULL)
    {
        xil_printf(
            "ERROR: Could not find AXI BRAM configuration.\r\n"
        );

        return XST_FAILURE;
    }

    if (XBram_CfgInitialize(&Bram, ConfigPtr, ConfigPtr->CtrlBaseAddress) != XST_SUCCESS)
    {
        xil_printf(
            "ERROR: XBram_CfgInitialize failed.\r\n"
        );

        return XST_FAILURE;
    }

    xil_printf("BRAM initialization complete.\r\n");

    return XST_SUCCESS;
}


/* =============================================================
 * UART INITIALIZATION
 * ============================================================= */
static int initUART(void)
{
    XUartPs uart;
    XUartPs_Config *config = XUartPs_LookupConfig(UART_BASEADDR);
    u32 generator = 0;
    u32 divider;

    if (config == NULL ||
        XUartPs_CfgInitialize(&uart, config, config->BaseAddress) != XST_SUCCESS)
    {
        xil_printf("ERROR: UART initialization failed.\r\n");
        return XST_FAILURE;
    }

    // Select an exact integer baud divisor. The 100 MHz UART reference
    // clock supports 4 Mbaud with generator=5, divider=4.
    // Avoid zero divisors in the BSP baud-rate search at high baud rates.
    for (divider = 4U; divider <= 254U; divider++)
    {
        uint64_t denominator = (uint64_t)UART_BAUD_RATE * (divider + 1U);
        if (denominator && config->InputClockHz % denominator == 0U)
        {
            generator = (u32)(config->InputClockHz / denominator);
            if (generator > 0U && generator <= 65535U)
                break;
            generator = 0U;
        }
    }
    if (!generator)
    {
        xil_printf("ERROR: no exact UART baud divisor.\r\n");
        return XST_FAILURE;
    }

    // After this point, send only binary packets on the UART.
    XUartPs_DisableUart(&uart);
    XUartPs_WriteReg(UART_BASEADDR, XUARTPS_IDR_OFFSET, XUARTPS_IXR_MASK);
    XUartPs_WriteReg(UART_BASEADDR, XUARTPS_MR_OFFSET,
                     XUARTPS_MR_CHARLEN_8_BIT | XUARTPS_MR_PARITY_NONE |
                     XUARTPS_MR_STOPMODE_1_BIT);
    XUartPs_WriteReg(UART_BASEADDR, XUARTPS_BAUDGEN_OFFSET, generator);
    XUartPs_WriteReg(UART_BASEADDR, XUARTPS_BAUDDIV_OFFSET, divider);
    XUartPs_WriteReg(UART_BASEADDR, XUARTPS_CR_OFFSET,
                     XUARTPS_CR_TXRST | XUARTPS_CR_RXRST);
    XUartPs_EnableUart(&uart);
    return XST_SUCCESS;
}
