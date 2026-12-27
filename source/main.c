#include <3ds.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "console_utf8.h"

/* 256 caractères max (~seq_len) en UTF-8 (jusqu'à 3-4 octets par caractère) */
#define PROMPT_MAX_CHARS 256
#define PROMPT_BUF_SIZE  768

typedef struct {
    bool is_new3ds;
    u32  syscore_limit_pct;
    u32  app_ram_total_bytes;
    u32  app_ram_free_bytes;
    u32  linear_free_bytes;
    u32  mem_layout_id;
} HardwareInfo;

static void detect_and_configure_hardware(HardwareInfo *hw)
{
    memset(hw, 0, sizeof(*hw));

    if (R_FAILED(APT_CheckNew3DS(&hw->is_new3ds))) {
        hw->is_new3ds = false;
    }

    if (hw->is_new3ds) {
        /* Débloque les 804 MHz + le cache L2 de 2 Mo sur New 3DS / New 2DS XL */
        osSetSpeedupEnable(true);
    }

    /* Demande une tranche CPU sur le Cœur 1 (Syscore) pour le futur multithreading */
    APT_SetAppCpuTimeLimit(30);
    if (R_FAILED(APT_GetAppCpuTimeLimit(&hw->syscore_limit_pct))) {
        hw->syscore_limit_pct = 0;
    }

    hw->app_ram_total_bytes = osGetMemRegionSize(MEMREGION_APPLICATION);
    u32 app_ram_used        = osGetMemRegionUsed(MEMREGION_APPLICATION);
    /* Garde-fou contre l'underflow de osGetMemRegionFree() sur Azahar/Citra */
    hw->app_ram_free_bytes  = (app_ram_used <= hw->app_ram_total_bytes)
                                  ? (hw->app_ram_total_bytes - app_ram_used)
                                  : 0;
    hw->linear_free_bytes   = linearSpaceFree();
    hw->mem_layout_id       = osGetApplicationMemType();
}

static void print_header(const HardwareInfo *hw)
{
    consoleClear();
    console_utf8_reset();

    console_printf_utf8(CONSOLE_CYAN "=== CitraLLM — Mini-LLM sur 3DS ===" CONSOLE_RESET "\n");

    if (hw->is_new3ds) {
        console_printf_utf8("Modèle  : " CONSOLE_GREEN "New 3DS (804 MHz + 2 Mo L2)" CONSOLE_RESET "\n");
    } else {
        console_printf_utf8("Modèle  : " CONSOLE_YELLOW "Old 3DS / 2DS (268 MHz)" CONSOLE_RESET "\n");
    }

    console_printf_utf8(
        "RAM App : %.1f / %.1f Mo (layout %lu)\n",
        (double)hw->app_ram_free_bytes / (1024.0 * 1024.0),
        (double)hw->app_ram_total_bytes / (1024.0 * 1024.0),
        (unsigned long)hw->mem_layout_id
    );
    console_printf_utf8(
        "Linéaire: %.1f Mo | Syscore: %lu%%\n",
        (double)hw->linear_free_bytes / (1024.0 * 1024.0),
        (unsigned long)hw->syscore_limit_pct
    );
    console_printf_utf8("Accents : é è ê ë à â ù û ç î ï ô œ «»\n");
    console_printf_utf8("---------------------------------------\n");
    console_printf_utf8("[A] Saisir un prompt  [X] Effacer\n");
    console_printf_utf8("[START] Quitter\n");
    console_printf_utf8("---------------------------------------\n\n");
}

static bool prompt_user_swkbd(char *out_buf, size_t out_buf_size)
{
    static SwkbdState swkbd;
    static SwkbdStatusData swkbd_status;
    static bool status_loaded = false;

    swkbdInit(&swkbd, SWKBD_TYPE_NORMAL, 2, PROMPT_MAX_CHARS);
    swkbdSetValidation(&swkbd, SWKBD_NOTEMPTY_NOTBLANK, 0, 0);
    swkbdSetFeatures(&swkbd, SWKBD_PREDICTIVE_INPUT | SWKBD_DEFAULT_QWERTY | SWKBD_DARKEN_TOP_SCREEN);
    swkbdSetHintText(&swkbd, "Entrez un prompt (FR / EN)...");
    swkbdSetButton(&swkbd, SWKBD_BUTTON_LEFT, "Annuler", false);
    swkbdSetButton(&swkbd, SWKBD_BUTTON_RIGHT, "Envoyer", true);
    swkbdSetStatusData(&swkbd, &swkbd_status, status_loaded, true);
    status_loaded = true;

    SwkbdButton button = swkbdInputText(&swkbd, out_buf, out_buf_size);
    return (button == SWKBD_BUTTON_RIGHT);
}

int main(void)
{
    gfxInitDefault();
    consoleInit(GFX_TOP, NULL);

    HardwareInfo hw;
    detect_and_configure_hardware(&hw);
    print_header(&hw);

    char prompt_buf[PROMPT_BUF_SIZE];
    memset(prompt_buf, 0, sizeof(prompt_buf));

    while (aptMainLoop()) {
        hidScanInput();
        u32 kDown = hidKeysDown();

        if (kDown & KEY_START) {
            break;
        }

        if (kDown & KEY_X) {
            detect_and_configure_hardware(&hw);
            print_header(&hw);
        }

        if (kDown & KEY_A) {
            if (prompt_user_swkbd(prompt_buf, sizeof(prompt_buf))) {
                console_printf_utf8(CONSOLE_GREEN "> " CONSOLE_RESET "%s\n", prompt_buf);
                console_printf_utf8(
                    CONSOLE_YELLOW "[Brique 1 OK — %zu octets UTF-8 reçus]\n\n" CONSOLE_RESET,
                    strlen(prompt_buf)
                );
            } else {
                console_printf_utf8(CONSOLE_RED "[Saisie annulée]\n" CONSOLE_RESET);
            }
        }

        gfxFlushBuffers();
        gfxSwapBuffers();
        gspWaitForVBlank();
    }

    if (hw.is_new3ds) {
        osSetSpeedupEnable(false);
    }

    gfxExit();
    return 0;
}
