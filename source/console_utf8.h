#ifndef CONSOLE_UTF8_H
#define CONSOLE_UTF8_H

#include <stddef.h>

/**
 * Affiche une chaîne UTF-8 sur la console texte 3DS (police bitmap CP437).
 *
 * Gère les accents français, ligatures (œ -> oe), apostrophes et guillemets
 * typographiques, ainsi que les séquences UTF-8 éventuellement coupées entre
 * deux appels successifs (streaming token par token).
 */
void console_write_utf8(const char *utf8, size_t len);

/**
 * Affiche une chaîne UTF-8 terminée par '\0'.
 */
void console_print_utf8(const char *utf8);

/**
 * Équivalent de printf() avec transcodage UTF-8 -> CP437 sur 3DS.
 */
void console_printf_utf8(const char *fmt, ...)
    __attribute__((format(printf, 1, 2)));

/**
 * Réinitialise l'état interne du décodeur UTF-8 streaming.
 */
void console_utf8_reset(void);

#endif /* CONSOLE_UTF8_H */
