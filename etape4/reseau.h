#ifndef RESEAU_H
#define RESEAU_H

#include <stdio.h>
#include <stdint.h>

#define IMAGE_SIZE 784
#define ROWS 28
#define COLS 28
#define NUM_CLASSES 10

#define INPUT_SIZE 784
#define HIDDEN_SIZE 100
#define OUTPUT_SIZE 10

typedef struct {

    // poids entre entrée et cachée
    float W1[HIDDEN_SIZE][INPUT_SIZE];

    // biais cachée
    float b1[HIDDEN_SIZE];

    // poids entre cachée et sortie
    float W2[OUTPUT_SIZE][HIDDEN_SIZE];

    // biais sortie
    float b2[OUTPUT_SIZE];

} NeuralNetwork;

typedef struct {
    float loss;
    float accuracy;
} Metrics;

uint32_t read_uint32_be(FILE *file);
void load_image(const char *filename, int index, float image[IMAGE_SIZE]);
int load_label(const char *filename, int index);
void create_target(int label, float target[NUM_CLASSES]);
void display_image(float image[IMAGE_SIZE]);
float random_weight(float limit);
void initialize_network(NeuralNetwork *nn);
float sigmoid(float x);
void forward(float *W1, float *b1, float *W2, float *b2, int input_size, int hidden_size, int output_size, float *input, float *hidden, float *output);
int predict(float output[OUTPUT_SIZE]);
float compute_loss(float output[OUTPUT_SIZE], float target[OUTPUT_SIZE]);
void backward(float *W1, float *b1, float *W2, float *b2, int input_size, int hidden_size, int output_size, float *input, float *hidden, float *output, float *target, float eta);
void test_small_network(void);
void shuffle_indices(int indices[], int size);
void read_image(FILE *file, int index, float image[IMAGE_SIZE]);
int read_label(FILE *file, int index);
void train_epoch(NeuralNetwork *nn, FILE *images_file, FILE *labels_file, int indices[], int count, float eta);
Metrics evaluate(NeuralNetwork *nn, FILE *images_file, FILE *labels_file, int start_index, int count);
void save_network(const char *filename, const NeuralNetwork *nn);
void load_network(const char *filename, NeuralNetwork *nn);

#endif
