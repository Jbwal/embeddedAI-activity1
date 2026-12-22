// Budget memoire du reseau 784 -> 100 -> 10. Tout est CALCULE, rien n'est mesure.
#include <stdio.h>
#include "reseau.h"

#define SRAM_PICO  (264 * 1024)        // 264 Kio, documentation RP2040
#define FLASH_PICO (2 * 1024 * 1024)   // 2 Mio, documentation Pico

void ligne(const char *nom, int octets) {
    printf("| %-40s | %7d | %6.1f %% | %6.1f %% |\n", nom, octets,
           100.0 * octets / SRAM_PICO, 100.0 * octets / FLASH_PICO);
}

int main(void) {

    int poids   = HIDDEN_SIZE * INPUT_SIZE + OUTPUT_SIZE * HIDDEN_SIZE;
    int biais   = HIDDEN_SIZE + OUTPUT_SIZE;
    int tampons = (INPUT_SIZE + HIDDEN_SIZE + OUTPUT_SIZE) * 4;

    printf("Poids : %d ; biais : %d ; total : %d parametres\n\n",
           poids, biais, poids + biais);

    printf("| %-40s | %7s | %8s | %8s |\n", "Calcule", "octets", "SRAM", "Flash");
    printf("|---|---:|---:|---:|\n");
    ligne("Matrices W en float32", poids * 4);
    ligne("Matrices W en int8", poids);
    ligne("Biais en float32", biais * 4);
    ligne("Echelle globale (1 float32)", 4);
    ligne("Echelles par couche (2 float32)", 8);
    ligne("Tampons entree+cachee+sortie (float32)", tampons);
    ligne("TOTAL parametres float32", (poids + biais) * 4);
    ligne("TOTAL parametres tout en int8", poids + biais);
    ligne("TOTAL W int8 + biais + 2 echelles", poids + biais * 4 + 8);
    ligne("  ... + tampons, tout en RAM", poids + biais * 4 + 8 + tampons);

    return 0;
}
