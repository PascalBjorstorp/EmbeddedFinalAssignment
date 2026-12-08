/* Stream the two static BRAM rings independently. All inference and DFX are PL-owned. */
#include "capture_reader.h"
#include "platform.h"
#include "xil_io.h"
#include "xparameters.h"
#include "xstatus.h"
#include "xuartps.h"
#include "sleep.h"

/* Firmware with matching partial bitstreams provisions and arms the DFX slot.
 * The capture-only build contains no partial bitstreams and never arms it. */
#define DFX_REG_BASE 0x40020000U
#define DFX_ARM_BASE 0x40030000U
#ifdef GESTURE_DFX_BITSTREAMS
#include "xdevcfg.h"
#include "xprc.h"
#include "xil_cache.h"
#include "dfx_bitstreams.h"

static int dfx_init(void)
{
    static XDcfg devcfg;
    static XPrc prc;
    XDcfg_Config *dcfg=XDcfg_LookupConfig(XPAR_DEVCFG_BASEADDR);
    XPrc_Config *pcfg=XPrc_LookupConfig(DFX_REG_BASE);
    if (!dcfg || !pcfg) return XST_FAILURE;

    /* Vitis 2025.2 SDT generates a flat initializer for XPrc_Config's
     * per-VSM arrays. Restore the actual single-socket configuration
     * using the matching hardware platform's constants. */
    XPrc_Config cfg=*pcfg;
    cfg.NumberOfRms[0]=XPAR_XPRC_0_NUM_RMS;
    cfg.NumberOfRmsAllocated[0]=XPAR_XPRC_0_NUM_RMS_ALLOC;
    cfg.Start_In_Shutdown[0]=XPAR_XPRC_0_START_IN_SHUTDOWN;
    cfg.No_Of_Triggers_Allocated[0]=XPAR_XPRC_0_NUM_TRIGGER_ALLOC;
    cfg.Shutdown_On_Error[0]=XPAR_XPRC_0_SHUTDOWN_ON_ERR;
    cfg.Has_Por_Rm[0]=XPAR_XPRC_0_HAS_POR_RM;
    cfg.Por_Rm[0]=XPAR_XPRC_0_POR_RM;
    cfg.Has_Axis_Status[0]=XPAR_XPRC_0_HAS_AXIS_STATUS;
    cfg.Has_Axis_Control[0]=XPAR_XPRC_0_HAS_AXIS_CONTROL;
    cfg.Skip_Rm_Startup_After_Reset[0]=XPAR_XPRC_0_SKIP_RM_STARTUP_AFTER_RESET;
    cfg.Num_Hw_Triggers[0]=XPAR_XPRC_0_NUM_HW_TRIGGERS;
    cfg.RegVsmMsb=XPAR_XPRC_0_VSM_MSB;
    cfg.RegVsmLsb=XPAR_XPRC_0_VSM_LSB;
    cfg.RegBankMsb=XPAR_XPRC_0_BANK_MSB;
    cfg.RegBankLsb=XPAR_XPRC_0_BANK_LSB;
    cfg.RegSelectMsb=XPAR_XPRC_0_REG_SELECT_MSB;
    cfg.RegSelectLsb=XPAR_XPRC_0_REG_SELECT_LSB;

    if (XDcfg_CfgInitialize(&devcfg,dcfg,dcfg->BaseAddr)!=XST_SUCCESS ||
        XPrc_CfgInitialize(&prc,&cfg,cfg.BaseAddress)!=XST_SUCCESS)
        return XST_FAILURE;

    /* Refuse to reinitialize a running slot from a restarted ELF. */
    if (Xil_In32(DFX_ARM_BASE)&1U) {
        Xil_Out32(DFX_ARM_BASE,0);
        return XST_FAILURE;
    }
    /* Only valid after loading the matching full bitstream, which holds GeoCNN. */
    XDcfg_SelectIcapInterface(&devcfg);
    if (!XPrc_IsVsmInShutdown(&prc,0)) {
        XPrc_SendShutdownCommand(&prc,0);
        unsigned n=1000;
        while (!XPrc_IsVsmInShutdown(&prc,0) && n) { --n; usleep(100); }
        if (!XPrc_IsVsmInShutdown(&prc,0)) return XST_FAILURE;
    }
    for (unsigned id=0;id<sizeof dfx_bitstreams/sizeof dfx_bitstreams[0];++id) {
        UINTPTR addr=(UINTPTR)dfx_bitstreams[id].data;
        u32 size=dfx_bitstreams[id].size;
        if ((addr&3U) || !size || (size&3U) || addr>=0x20000000U ||
            size>0x20000000U-addr) return XST_FAILURE;
        Xil_DCacheFlushRange(addr,size);
        XPrc_SetRmBsIndex(&prc,0,id,id);
        XPrc_SetRmControl(&prc,0,id,0,0,XPRC_RM_CR_LOW_RESET_REQUIRED,16);
        XPrc_SetBsId(&prc,0,id,id);
        XPrc_SetBsAddress(&prc,0,id,(u32)addr);
        XPrc_SetBsSize(&prc,0,id,size);
        XPrc_SetTriggerToRmMapping(&prc,0,id,id);
        if (XPrc_GetBsAddress(&prc,0,id)!=(u32)addr ||
            XPrc_GetBsSize(&prc,0,id)!=size ||
            XPrc_GetRmBsIndex(&prc,0,id)!=id ||
            XPrc_GetTriggerToRmMapping(&prc,0,id)!=id) return XST_FAILURE;
    }
    XPrc_SendRestartWithStatusCommand(&prc,0,1,0);
    for (unsigned n=0;n<1000;++n) {
        if (!XPrc_IsVsmInShutdown(&prc,0) &&
            XPrc_GetVsmState(&prc,0)==XPRC_SR_STATE_FULL &&
            XPrc_GetVsmErrorStatus(&prc,0)==0 &&
            XPrc_GetRmIdFromStatus(&prc,0)==0) {
            Xil_Out32(DFX_ARM_BASE,1);
            return XST_SUCCESS;
        }
        usleep(100);
    }
    return XST_FAILURE;
}
#endif

#define UART_BASE STDOUT_BASEADDRESS
#define UART_BAUD 4000000U

static uint32_t read_word(uint32_t offset)
{
    uint32_t value = Xil_In32(CAPTURE_BASE + offset);
    __asm__ volatile ("dmb sy" ::: "memory");
    if (offset == 0 || offset == RESULT_BASE) {
        uint32_t next;
        do {
            next = value;
            value = Xil_In32(CAPTURE_BASE + offset);
            __asm__ volatile ("dmb sy" ::: "memory");
        } while (next != value);
    }
    return value;
}

static int init_uart(void)
{
    XUartPs uart;
    XUartPs_Config *config = XUartPs_LookupConfig(UART_BASE);
    if (!config || XUartPs_CfgInitialize(&uart,config,config->BaseAddress)!=XST_SUCCESS)
        return XST_FAILURE;

    /* Same exact baud divisor selection as the existing IMU transmitter. */
    unsigned divider, generator=0;
    for (divider=4;divider<=254;++divider) {
        uint64_t denominator=(uint64_t)UART_BAUD*(divider+1);
        if (config->InputClockHz%denominator==0) {
            generator=(unsigned)(config->InputClockHz/denominator);
            if (generator && generator<=65535) break;
            generator=0;
        }
    }
    if (!generator) return XST_FAILURE;
    XUartPs_DisableUart(&uart);
    XUartPs_WriteReg(UART_BASE,XUARTPS_IDR_OFFSET,XUARTPS_IXR_MASK);
    XUartPs_WriteReg(UART_BASE,XUARTPS_MR_OFFSET,
                    XUARTPS_MR_CHARLEN_8_BIT | XUARTPS_MR_PARITY_NONE | XUARTPS_MR_STOPMODE_1_BIT);
    XUartPs_WriteReg(UART_BASE,XUARTPS_BAUDGEN_OFFSET,generator);
    XUartPs_WriteReg(UART_BASE,XUARTPS_BAUDDIV_OFFSET,divider);
    XUartPs_WriteReg(UART_BASE,XUARTPS_CR_OFFSET,XUARTPS_CR_TXRST | XUARTPS_CR_RXRST);
    XUartPs_EnableUart(&uart);
    return XST_SUCCESS;
}

static void send(const uint8_t *packet,unsigned size)
{
    for (unsigned i=0;i<size;)
        if (!XUartPs_IsTransmitFull(UART_BASE))
            XUartPs_WriteReg(UART_BASE,XUARTPS_FIFO_OFFSET,packet[i++]);
}
static void event(uint8_t kind,uint32_t sequence,uint32_t value)
{
    uint8_t packet[GESTURE_EVENT_SIZE];
    gesture_event_packet(packet,kind,sequence,value);
    send(packet,sizeof packet);
}

int main(void)
{
    init_platform();
    if (init_uart()!=XST_SUCCESS) return XST_FAILURE;
#ifdef GESTURE_DFX_BITSTREAMS
    if (dfx_init()!=XST_SUCCESS) event(GESTURE_FAULT,0,0x50001U);
#endif
    uint32_t sample_cursor, result_cursor, previous_samples, previous_results;
    uint32_t old_sample_fault, old_result_fault;
    struct capture_sample sample;
    struct inference_result result;
    uint8_t packet[GESTURE_SAMPLE_SIZE];

    for (;;) {
        while (!capture_ready(read_word) || !result_ready(read_word)) usleep(1000);
        sample_cursor=previous_samples=read_word(0);
        result_cursor=previous_results=read_word(RESULT_BASE);
        old_sample_fault=old_result_fault=0;
        event(GESTURE_RESET,sample_cursor,result_cursor);

        for (;;) {
            uint32_t samples=read_word(0), results=read_word(RESULT_BASE);
            if (!capture_ready(read_word) || !result_ready(read_word) ||
                imu_counter_reset(previous_samples,samples) || imu_counter_reset(previous_results,results))
                break;
            previous_samples=samples;
            previous_results=results;
            uint32_t sf=read_word(4), rf=read_word(RESULT_BASE+4);
            if (sf && sf!=old_sample_fault) event(GESTURE_FAULT,sample_cursor,0x10000U|sf);
            if (rf && rf!=old_result_fault) event(GESTURE_FAULT,result_cursor,0x20000U|rf);
            old_sample_fault=sf; old_result_fault=rf;

            enum capture_result a=capture_read(read_word,sample_cursor,&sample);
            enum capture_result r=result_read(read_word,result_cursor,&result);
            if (a==CAPTURE_RESET || r==CAPTURE_RESET) break;

            if (a==CAPTURE_OK) {
                gesture_sample_packet(packet,&sample);
                send(packet,sizeof packet);
                ++sample_cursor;
            } else if (a==CAPTURE_OVERRUN) {
                event(GESTURE_FAULT,sample_cursor,0x30000U);
                sample_cursor=read_word(0)-(CAPTURE_SLOTS-1);
            }

            if (r==CAPTURE_OK) {
                event(GESTURE_RESULT,result.sequence,result.bits);
                ++result_cursor;
            } else if (r==CAPTURE_OVERRUN) {
                event(GESTURE_FAULT,result_cursor,0x40000U);
                result_cursor=read_word(RESULT_BASE)-(CAPTURE_SLOTS-1);
            }

            if (a!=CAPTURE_OK && r!=CAPTURE_OK) usleep(50);
        }
    }
}
