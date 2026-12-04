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
 *      115200 baud
 */

#include "platform.h"
#include "xil_printf.h"
#include "xparameters.h"
#include "xil_types.h"
#include "xstatus.h"
#include "xbram.h"
#include "sleep.h"
#include "xuartps.h"


/*  --------
 * Configuration
 *  -------- */
#define UART_BASEADDR STDOUT_BASEADDRESS
#define BUFFER_SAMPLES      512U
#define WORDS_PER_SAMPLE    3U

#define POLL_PERIOD_US      1000U
/*
 * CPU read/output frequency.
 *
 * Examples:
 *      1 Hz   -> once per second
 *      10 Hz  -> every 100 ms
 *      100 Hz -> every 10 ms
 */
//#define READ_FREQUENCY_HZ   1U
//#define READ_PERIOD_US      (1000000U / READ_FREQUENCY_HZ)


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
void sendIMUPacket(s16 ax, s16 ay, s16 az,
                   s16 gx, s16 gy, s16 gz);
/* =============================================================
 * MAIN
 * ============================================================= */
int main(void)
{
    // Variables for producer/consumer synchronization
    u32 write_sequence;
    u32 read_sequence = 0;
    // Variables for locating samples in buffer
    u32 slot;
    u32 word_index;

    // Raw 32-bit BRAM words
    u32 word0;
    u32 word1;
    u32 word2;

    // Unpacked signed 16-bit data
    s16 ax;
    s16 ay;
    s16 az;
    s16 gx;
    s16 gy;
    s16 gz;

    /* Initialize Zynq platform */
    init_platform();

    /* Initialize BRAM */
    if (initBRAM() != XST_SUCCESS)
    {
        xil_printf("ERROR: BRAM initialization failed.\r\n");
        cleanup_platform();
        return XST_FAILURE;
    }
    read_sequence = MYMEM_u(0); // Makes sure only data after CPU side boot is loaded
    xil_printf("\r\n");
    xil_printf("============================================\r\n");
    xil_printf("        IMU BRAM UART STREAM STARTED        \r\n");
    xil_printf("============================================\r\n");

    while (1)
    {
        write_sequence = MYMEM_u(0);

        if ((write_sequence - read_sequence) > BUFFER_SAMPLES)
        {
            read_sequence = write_sequence - BUFFER_SAMPLES;
        }

        while (read_sequence < write_sequence)
        {
            slot = read_sequence % BUFFER_SAMPLES;

            word_index = 1U + (slot * WORDS_PER_SAMPLE);

            word0 = MYMEM_u(word_index);
            word1 = MYMEM_u(word_index + 1U);
            word2 = MYMEM_u(word_index + 2U);

            gx = (s16)(word0 & 0xFFFFU);
            gy = (s16)((word0 >> 16) & 0xFFFFU);
            gz = (s16)(word1 & 0xFFFFU);
            ax = (s16)((word1 >> 16) & 0xFFFFU);
            ay = (s16)(word2 & 0xFFFFU);
            az = (s16)((word2 >> 16) & 0xFFFFU);

            sendIMUPacket(ax, ay, az, gx, gy, gz);

            read_sequence++;
        }

        usleep(POLL_PERIOD_US);
    }


    cleanup_platform();

    return XST_SUCCESS;
}


/* =============================================================
 * BRAM INITIALIZATION
 * ============================================================= */
int initBRAM(void)
{
    int Status;
    xil_printf("Initializing block RAM...\r\n");

    ConfigPtr = XBram_LookupConfig(XPAR_AXI_BRAM_CTRL_0_BASEADDR);

    if (ConfigPtr == NULL)
    {
        xil_printf(
            "ERROR: Could not find AXI BRAM configuration.\r\n"
        );

        return XST_FAILURE;
    }

    Status = XBram_CfgInitialize(
        &Bram,
        ConfigPtr,
        ConfigPtr->CtrlBaseAddress
    );

    if (Status != XST_SUCCESS)
    {
        xil_printf(
            "ERROR: XBram_CfgInitialize failed.\r\n"
        );

        return XST_FAILURE;
    }

    xil_printf("BRAM initialization complete.\r\n");

    return XST_SUCCESS;
}


void sendIMUPacket(s16 ax, s16 ay, s16 az,
                   s16 gx, s16 gy, s16 gz)
{
    u8 packet[13];
    u16 value;

    packet[0] = 0xA5;

    value = (u16)ax;
    packet[1] = (u8)(value & 0xFF);
    packet[2] = (u8)((value >> 8) & 0xFF);

    value = (u16)ay;
    packet[3] = (u8)(value & 0xFF);
    packet[4] = (u8)((value >> 8) & 0xFF);

    value = (u16)az;
    packet[5] = (u8)(value & 0xFF);
    packet[6] = (u8)((value >> 8) & 0xFF);

    value = (u16)gx;
    packet[7] = (u8)(value & 0xFF);
    packet[8] = (u8)((value >> 8) & 0xFF);

    value = (u16)gy;
    packet[9] = (u8)(value & 0xFF);
    packet[10] = (u8)((value >> 8) & 0xFF);

    value = (u16)gz;
    packet[11] = (u8)(value & 0xFF);
    packet[12] = (u8)((value >> 8) & 0xFF);

    for (int i = 0; i < 13; i++)
    {
        XUartPs_SendByte(UART_BASEADDR, packet[i]);
    }
}