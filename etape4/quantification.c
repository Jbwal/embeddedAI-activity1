// Recherche : a partir de combien de bits la reconnaissance se degrade-t-elle ?
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "reseau.h"

#define TEST_SIZE 10000
#define NUM_FLIPS 78        // 10 % de 784 pixels
#define NOISE_SEED 2026

// Plus grande valeur absolue d'un tableau
float max_abs(const float *w, int n) {

    float max = 0.0f;

    for (int i = 0; i < n; i++) {
        if (fabsf(w[i]) > max) max = fabsf(w[i]);
    }

    return max;
}

// w -> q (entier entre -Q et Q) -> s*q : on garde l'erreur d'arrondi
void quantize(float *w, int n, float max, int bits) {

    int Q = (1 << (bits - 1)) - 1;
    float s = max > 0.0f ? max / Q : 1.0f;

    for (int i = 0; i < n; i++) {
        float q = roundf(w[i] / s);     // a mi-distance : en s'eloignant de zero
        if (q > Q) q = Q;
        if (q < -Q) q = -Q;
        w[i] = s * q;
    }
}

// Generateur du sujet (tools.py : next_u32)
uint32_t next_u32(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

// Inverse 78 pixels DISTINCTS par image, exactement comme tools.py
void add_noise(uint8_t *pixels, int count) {

    uint32_t state = NOISE_SEED;

    for (int r = 0; r < count; r++) {

        int ids[IMAGE_SIZE];
        for (int i = 0; i < IMAGE_SIZE; i++) ids[i] = i;

        for (int j = 0; j < NUM_FLIPS; j++) {
            state = next_u32(state);
            int k = j + state % (IMAGE_SIZE - j);
            int temp = ids[j]; ids[j] = ids[k]; ids[k] = temp;

            uint8_t *p = &pixels[r * IMAGE_SIZE + ids[j]];
            *p = 255 - *p;
        }
    }
}

// Pourcentage de bonnes reponses
float accuracy(NeuralNetwork *nn, const uint8_t *pixels, const uint8_t *labels) {

    float input[INPUT_SIZE], hidden[HIDDEN_SIZE], output[OUTPUT_SIZE];
    int correct = 0;

    for (int r = 0; r < TEST_SIZE; r++) {

        for (int j = 0; j < INPUT_SIZE; j++) {
            input[j] = pixels[r * IMAGE_SIZE + j] / 255.0f;
        }

        forward(&nn->W1[0][0], nn->b1, &nn->W2[0][0], nn->b2,
                INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, input, hidden, output);

        if (predict(output) == labels[r]) correct++;
    }

    return 100.0f * correct / TEST_SIZE;
}

// Lit un fichier IDX en sautant son en-tete
void read_file(const char *filename, long header, uint8_t *data, size_t size) {

    FILE *file = fopen(filename, "rb");

    if (file == NULL || fseek(file, header, SEEK_SET) != 0
        || fread(data, 1, size, file) != size) {
        fprintf(stderr, "Erreur de lecture : %s\n", filename);
        exit(EXIT_FAILURE);
    }

    fclose(file);
}

int main(void) {

    static uint8_t clean[TEST_SIZE * IMAGE_SIZE];
    static uint8_t noisy[TEST_SIZE * IMAGE_SIZE];
    static uint8_t labels[TEST_SIZE];

    read_file("data/t10k-images-idx3-ubyte", 16, clean, sizeof(clean));
    read_file("data/t10k-images-idx3-ubyte", 16, noisy, sizeof(noisy));
    read_file("data/t10k-labels-idx1-ubyte", 8, labels, sizeof(labels));
    add_noise(noisy, TEST_SIZE);

    int bits_list[4] = {32, 8, 4, 2};
    const char *modes[2] = {"global", "layer"};
    int n1 = HIDDEN_SIZE * INPUT_SIZE;
    int n2 = OUTPUT_SIZE * HIDDEN_SIZE;

    printf("seed,bits,scale_mode,acc_clean,acc_noisy,n\n");

    for (int seed = 42; seed <= 44; seed++) {

        char filename[100];
        NeuralNetwork original;
        sprintf(filename, "resultats/poids_eta0.3_graine%d.bin", seed);
        load_network(filename, &original);

        for (int b = 0; b < 4; b++) {
            for (int layer = 0; layer < 2; layer++) {

                int bits = bits_list[b];
                if (bits == 32 && layer == 1) continue;   // une seule reference

                NeuralNetwork nn = original;    // toujours repartir des vrais poids

                if (bits < 32) {
                    float max1 = max_abs(&nn.W1[0][0], n1);
                    float max2 = max_abs(&nn.W2[0][0], n2);

                    if (!layer) max1 = max2 = fmaxf(max1, max2);

                    quantize(&nn.W1[0][0], n1, max1, bits);
                    quantize(&nn.W2[0][0], n2, max2, bits);
                }

                printf("%d,%d,%s,%.2f,%.2f,%d\n", seed, bits,
                       bits == 32 ? "none" : modes[layer],
                       accuracy(&nn, clean, labels),
                       accuracy(&nn, noisy, labels), TEST_SIZE);
                fflush(stdout);
            }
        }
    }

    return 0;
}
