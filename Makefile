#---------------------------------------------------------------------------------
.SUFFIXES:
#---------------------------------------------------------------------------------
# Cible PC Linux (validation Brique 2 : `make pc`, `make clean-pc`)
#---------------------------------------------------------------------------------
ifneq (build,$(notdir $(CURDIR)))

.DEFAULT_GOAL := all

HOST_CC    ?= gcc
PC_BUILD   := build_pc
PC_TARGET  := $(PC_BUILD)/llemon_pc
PC_CFLAGS  := -O3 -Wall -Wextra -std=c11 -Isource
PC_SOURCES := tools/run_pc.c source/llm_engine.c source/tokenizer.c source/console_utf8.c

.PHONY: pc clean-pc

pc: $(PC_TARGET)

$(PC_TARGET): $(PC_SOURCES) source/llm_engine.h source/tokenizer.h source/console_utf8.h
	@mkdir -p $(PC_BUILD)
	$(HOST_CC) $(PC_CFLAGS) $(PC_SOURCES) -o $@ -lm

clean-pc:
	@rm -rf $(PC_BUILD)

endif

#---------------------------------------------------------------------------------
# Cible Nintendo 3DS (devkitARM / 3ds_rules)
#---------------------------------------------------------------------------------
ifneq ($(filter-out pc clean-pc,$(MAKECMDGOALS))$(if $(MAKECMDGOALS),,all),)

DEVKITPRO ?= /opt/devkitpro
DEVKITARM ?= $(DEVKITPRO)/devkitARM
export DEVKITPRO DEVKITARM

ifeq ($(strip $(DEVKITARM)),)
$(error "Please set DEVKITARM in your environment. export DEVKITARM=/opt/devkitpro/devkitARM")
endif

export APP_TITLE       := LLeMon
export APP_DESCRIPTION := Mini-LLM bilingue FR/EN embarqué sur Nintendo 3DS
export APP_AUTHOR      := Anchorwave
APP_VERSION_MAJOR      := 0
APP_VERSION_MINOR      := 6
APP_VERSION_MICRO      := 0

TOPDIR ?= $(CURDIR)
include $(DEVKITARM)/3ds_rules

#---------------------------------------------------------------------------------
# Configuration des répertoires et de la cible
#---------------------------------------------------------------------------------
TARGET   := $(notdir $(CURDIR))
BUILD    := build
SOURCES  := source
DATA     := data
INCLUDES := source

#---------------------------------------------------------------------------------
# Options de génération de code (ARM11 MPCore : ARMv6K + VFPv2 hard-float)
#---------------------------------------------------------------------------------
ARCH := -march=armv6k -mtune=mpcore -mfloat-abi=hard -mtp=soft

CFLAGS := -g -Wall -Wextra -O3 -std=gnu11 -mword-relocations \
          -ffunction-sections -fdata-sections \
          $(ARCH) $(INCLUDE) -D__3DS__

CXXFLAGS := $(CFLAGS) -fno-rtti -fno-exceptions -std=gnu++17

ASFLAGS := -g $(ARCH)
LDFLAGS  = -specs=3dsx.specs -g $(ARCH) -Wl,-Map,$(notdir $*.map) -Wl,--gc-sections

LIBS    := -lctru -lm
LIBDIRS := $(CTRULIB)

#---------------------------------------------------------------------------------
ifneq ($(BUILD),$(notdir $(CURDIR)))
#---------------------------------------------------------------------------------

export OUTPUT  := $(CURDIR)/$(TARGET)
export TOPDIR  := $(CURDIR)

export VPATH   := $(foreach dir,$(SOURCES),$(CURDIR)/$(dir)) \
                  $(foreach dir,$(DATA),$(CURDIR)/$(dir))

export DEPSDIR := $(CURDIR)/$(BUILD)

CFILES   := $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.c)))
CPPFILES := $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.cpp)))
SFILES   := $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.s)))
BINFILES := $(foreach dir,$(DATA),$(notdir $(wildcard $(dir)/*.*)))

ifeq ($(strip $(CPPFILES)),)
	export LD := $(CC)
else
	export LD := $(CXX)
endif

export OFILES_SOURCES := $(CPPFILES:.cpp=.o) $(CFILES:.c=.o) $(SFILES:.s=.o)
export OFILES_BIN     := $(addsuffix .o,$(BINFILES))
export OFILES         := $(OFILES_BIN) $(OFILES_SOURCES)

export HFILES := $(addsuffix .h,$(subst .,_,$(BINFILES)))

export INCLUDE := $(foreach dir,$(INCLUDES),-I$(CURDIR)/$(dir)) \
                  $(foreach dir,$(LIBDIRS),-I$(dir)/include) \
                  -I$(CURDIR)/$(BUILD)

export LIBPATHS := $(foreach dir,$(LIBDIRS),-L$(dir)/lib)

export _3DSXDEPS := $(if $(NO_SMDH),,$(OUTPUT).smdh)

ifeq ($(strip $(ICON)),)
	icons := $(wildcard *.png) $(wildcard packaging/*.png)
	ifneq (,$(findstring $(TARGET).png,$(icons)))
		export APP_ICON := $(TOPDIR)/$(TARGET).png
	else ifneq (,$(findstring packaging/icon.png,$(icons)))
		export APP_ICON := $(TOPDIR)/packaging/icon.png
	else ifneq (,$(findstring icon.png,$(icons)))
		export APP_ICON := $(TOPDIR)/icon.png
	endif
else
	export APP_ICON := $(TOPDIR)/$(ICON)
endif

ifeq ($(strip $(NO_SMDH)),)
	export _3DSXFLAGS += --smdh=$(CURDIR)/$(TARGET).smdh
endif

ifneq ($(ROMFS),)
	export _3DSXFLAGS += --romfs=$(CURDIR)/$(ROMFS)
endif

.PHONY: all clean run cia

all: $(BUILD)
	@$(MAKE) --no-print-directory -C $(BUILD) -f $(CURDIR)/Makefile

$(BUILD):
	@mkdir -p $@

cia: all
	@if [ -f packaging/audio.wav ]; then \
		bannertool makebanner -i packaging/banner.png -a packaging/audio.wav -o $(BUILD)/banner.bnr; \
	else \
		python3 -c "import wave; w=wave.open('$(BUILD)/silent.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(32000); w.writeframes(b'\x00'*16000); w.close()"; \
		bannertool makebanner -i packaging/banner.png -a $(BUILD)/silent.wav -o $(BUILD)/banner.bnr; \
	fi
	bannertool makesmdh -s "$(APP_TITLE)" -l "$(APP_DESCRIPTION)" -p "$(APP_AUTHOR)" -i packaging/icon.png -o $(BUILD)/icon.icn
	makerom -f cia -o $(TARGET).cia -elf $(TARGET).elf -rsf packaging/llemon.rsf -desc SDApp:5 -icon $(BUILD)/icon.icn -banner $(BUILD)/banner.bnr -major $(APP_VERSION_MAJOR) -minor $(APP_VERSION_MINOR) -micro $(APP_VERSION_MICRO) -DAPP_ENCRYPTED=false

run: all
	$(DEVKITPRO)/tools/bin/3dslink $(TARGET).3dsx

clean:
	@echo clean ...
	@rm -fr $(BUILD) $(PC_BUILD) $(TARGET).3dsx $(OUTPUT).smdh $(TARGET).elf $(TARGET).lst $(TARGET).cia

#---------------------------------------------------------------------------------
else
#---------------------------------------------------------------------------------

$(OUTPUT).3dsx : $(OUTPUT).elf $(_3DSXDEPS)

$(OFILES_SOURCES) : $(HFILES)

$(OUTPUT).elf : $(OFILES)

%.bin.o %_bin.h : %.bin
	@echo $(notdir $<)
	@$(bin2o)

-include $(DEPSDIR)/*.d

#---------------------------------------------------------------------------------
endif
#---------------------------------------------------------------------------------
endif
