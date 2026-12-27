#include "console_utf8.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __3DS__

/* État persistant pour supporter les tokens UTF-8 coupés au milieu d'un codepoint */
static uint32_t s_codepoint = 0;
static uint8_t  s_remaining = 0;

void console_utf8_reset(void)
{
    s_codepoint = 0;
    s_remaining = 0;
}

static void emit_codepoint_cp437(uint32_t cp)
{
    if (cp < 0x80) {
        putchar((int)cp);
        return;
    }

    switch (cp) {
        /* Minuscules accentuées & cédille (présentes nativement en CP437) */
        case 0x00E0: putchar(0x85); break; /* à */
        case 0x00E1: putchar(0xA0); break; /* á */
        case 0x00E2: putchar(0x83); break; /* â */
        case 0x00E4: putchar(0x84); break; /* ä */
        case 0x00E5: putchar(0x86); break; /* å */
        case 0x00E6: putchar(0x91); break; /* æ */
        case 0x00E7: putchar(0x87); break; /* ç */
        case 0x00E8: putchar(0x8A); break; /* è */
        case 0x00E9: putchar(0x82); break; /* é */
        case 0x00EA: putchar(0x88); break; /* ê */
        case 0x00EB: putchar(0x89); break; /* ë */
        case 0x00EC: putchar(0x8D); break; /* ì */
        case 0x00ED: putchar(0xA1); break; /* í */
        case 0x00EE: putchar(0x8C); break; /* î */
        case 0x00EF: putchar(0x8B); break; /* ï */
        case 0x00F1: putchar(0xA4); break; /* ñ */
        case 0x00F2: putchar(0x95); break; /* ò */
        case 0x00F3: putchar(0xA2); break; /* ó */
        case 0x00F4: putchar(0x93); break; /* ô */
        case 0x00F6: putchar(0x94); break; /* ö */
        case 0x00F9: putchar(0x97); break; /* ù */
        case 0x00FA: putchar(0xA3); break; /* ú */
        case 0x00FB: putchar(0x96); break; /* û */
        case 0x00FC: putchar(0x81); break; /* ü */
        case 0x00FF: putchar(0x98); break; /* ÿ */

        /* Majuscules présentes en CP437 */
        case 0x00C4: putchar(0x8E); break; /* Ä */
        case 0x00C5: putchar(0x8F); break; /* Å */
        case 0x00C6: putchar(0x92); break; /* Æ */
        case 0x00C7: putchar(0x80); break; /* Ç */
        case 0x00C9: putchar(0x90); break; /* É */
        case 0x00D1: putchar(0xA5); break; /* Ñ */
        case 0x00D6: putchar(0x99); break; /* Ö */
        case 0x00DC: putchar(0x9A); break; /* Ü */

        /* Majuscules accentuées FR absentes de CP437 -> repli lisible */
        case 0x00C0: /* À */
        case 0x00C1: /* Á */
        case 0x00C2: /* Â */
        case 0x00C3: /* Ã */
            putchar('A');
            break;
        case 0x00C8: /* È */
        case 0x00CA: /* Ê */
        case 0x00CB: /* Ë */
            putchar('E');
            break;
        case 0x00CC: /* Ì */
        case 0x00CD: /* Í */
        case 0x00CE: /* Î */
        case 0x00CF: /* Ï */
            putchar('I');
            break;
        case 0x00D2: /* Ò */
        case 0x00D3: /* Ó */
        case 0x00D4: /* Ô */
        case 0x00D5: /* Õ */
            putchar('O');
            break;
        case 0x00D9: /* Ù */
        case 0x00DA: /* Ú */
        case 0x00DB: /* Û */
            putchar('U');
            break;
        case 0x0178: /* Ÿ */
            putchar('Y');
            break;

        /* Ligatures françaises */
        case 0x0153: fputs("oe", stdout); break; /* œ */
        case 0x0152: fputs("OE", stdout); break; /* Œ */

        /* Ponctuation & symboles typographiques fréquents */
        case 0x00A0: /* Espace insécable */
        case 0x202F: /* Espace fine insécable (typographie FR) */
            putchar(' ');
            break;
        case 0x00AB: /* « */
        case 0x00BB: /* » */
            putchar('"');
            break;
        case 0x00A3: putchar(0x9C); break; /* £ */
        case 0x00B0: putchar(0xF8); break; /* ° */
        case 0x00B2: putchar(0xFD); break; /* ² */
        case 0x00B5: putchar(0xE6); break; /* µ */
        case 0x00BF: putchar(0xA8); break; /* ¿ */
        case 0x00A1: putchar(0xAD); break; /* ¡ */
        case 0x00DF: putchar(0xE1); break; /* ß */
        case 0x2018: /* ‘ */
        case 0x2019: /* ’ */
            putchar('\'');
            break;
        case 0x201C: /* “ */
        case 0x201D: /* ” */
            putchar('"');
            break;
        case 0x2013: /* – */
        case 0x2014: /* — */
            putchar('-');
            break;
        case 0x2026: /* … */
            fputs("...", stdout);
            break;
        case 0x20AC: /* € */
            fputs("EUR", stdout);
            break;

        default:
            putchar('?');
            break;
    }
}

void console_write_utf8(const char *utf8, size_t len)
{
    if (!utf8) {
        return;
    }

    for (size_t i = 0; i < len; i++) {
        uint8_t b = (uint8_t)utf8[i];

        if (s_remaining > 0) {
            if ((b & 0xC0) == 0x80) {
                s_codepoint = (s_codepoint << 6) | (b & 0x3F);
                s_remaining--;
                if (s_remaining == 0) {
                    emit_codepoint_cp437(s_codepoint);
                }
                continue;
            }
            /* Séquence interrompue : on réinitialise et on re-traite l'octet courant */
            putchar('?');
            s_remaining = 0;
        }

        if (b < 0x80) {
            putchar((int)b);
        } else if ((b & 0xE0) == 0xC0) {
            s_codepoint = b & 0x1F;
            s_remaining = 1;
        } else if ((b & 0xF0) == 0xE0) {
            s_codepoint = b & 0x0F;
            s_remaining = 2;
        } else if ((b & 0xF8) == 0xF0) {
            s_codepoint = b & 0x07;
            s_remaining = 3;
        } else {
            putchar('?');
        }
    }
}

#else /* PC / Linux : le terminal gère nativement l'UTF-8 */

void console_utf8_reset(void) {}

void console_write_utf8(const char *utf8, size_t len)
{
    if (utf8 && len > 0) {
        fwrite(utf8, 1, len, stdout);
    }
}

#endif /* __3DS__ */

void console_print_utf8(const char *utf8)
{
    if (!utf8) {
        return;
    }
    console_write_utf8(utf8, strlen(utf8));
}

void console_printf_utf8(const char *fmt, ...)
{
    char buf[1024];
    va_list args;

    va_start(args, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);

    if (n <= 0) {
        return;
    }

    size_t len = (size_t)n < sizeof(buf) ? (size_t)n : (sizeof(buf) - 1);
    console_write_utf8(buf, len);
}
