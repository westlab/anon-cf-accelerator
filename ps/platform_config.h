/******************************************************************************
* platform_config.h for BSPs that are not SDT-based.
*
* platform.h and platform.c include this header when SDT is not defined.
* On Zynq UltraScale+ (Cortex-A53), none of STDOUT_IS_16550, __PPC__, and
* __MICROBLAZE__ applies, and the PS UART is already configured to 115200 bps
* by the boot ROM and the BSP, so nothing needs to be defined here.
******************************************************************************/

#ifndef __PLATFORM_CONFIG_H_
#define __PLATFORM_CONFIG_H_

#endif /* __PLATFORM_CONFIG_H_ */
