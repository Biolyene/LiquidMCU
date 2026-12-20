LNN_DIR := $(USERMOD_DIR)
ifndef LNN_LIB
$(error Set LNN_LIB to the path to libliquidmcu.a)
endif
SRC_USERMOD_C += $(LNN_DIR)/modlnn.c
CFLAGS_USERMOD += -I$(LNN_DIR)/../../c
# Place archive after object files (stm32 uses LIBS, windows/unix use LIB).
LIBS += $(LNN_LIB)
LIB += $(LNN_LIB)
