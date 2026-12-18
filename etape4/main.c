#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <float.h>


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

/*
   Lit un entier encodé en BE
 */
uint32_t read_uint32_be(FILE *file) {

    unsigned char bytes[4];

    if (fread(bytes, 1, 4, file) != 4) {
        fprintf(stderr, "Erreur de lecture du fichier IDX\n");
        exit(EXIT_FAILURE);
    }

    return ((uint32_t)bytes[0] << 24) |
           ((uint32_t)bytes[1] << 16) |
           ((uint32_t)bytes[2] << 8)  |
           ((uint32_t)bytes[3]);
}

void load_image(const char *filename, int index, float image[IMAGE_SIZE]) {

    FILE *file = fopen(filename, "rb");

    if (file == NULL) {
        perror("Impossible d'ouvrir le fichier images");
        exit(EXIT_FAILURE);
    }

    uint32_t magic = read_uint32_be(file);
    uint32_t number_images = read_uint32_be(file);
    uint32_t rows = read_uint32_be(file);
    uint32_t cols = read_uint32_be(file);

    if (magic != 2051 || rows != ROWS || cols != COLS) {
        fprintf(stderr, "Format IDX invalide\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    if (index < 0 || (uint32_t)index >= number_images) {
        fprintf(stderr, "Indice image invalide\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    long offset = 16L + (long)index * IMAGE_SIZE;

    if (fseek(file, offset, SEEK_SET) != 0) {
        fprintf(stderr, "Erreur de positionnement\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    unsigned char pixels[IMAGE_SIZE];

    if (fread(pixels, 1, IMAGE_SIZE, file) != IMAGE_SIZE) {
        fprintf(stderr, "Erreur de lecture des pixels\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < IMAGE_SIZE; i++) {
        image[i] = pixels[i] / 255.0f;
    }

    fclose(file);
}

int load_label(const char *filename, int index) {

    FILE *file = fopen(filename, "rb");

    if (file == NULL) {
        perror("Impossible d'ouvrir le fichier labels");
        exit(EXIT_FAILURE);
    }

    uint32_t magic = read_uint32_be(file);
    uint32_t number_labels = read_uint32_be(file);

    if (magic != 2049) {
        fprintf(stderr, "Format IDX labels invalide\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    if (index < 0 || (uint32_t)index >= number_labels) {
        fprintf(stderr, "Indice label invalide\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    if (fseek(file, 8L + index, SEEK_SET) != 0) {
        fprintf(stderr, "Erreur de positionnement\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    unsigned char label;

    if (fread(&label, 1, 1, file) != 1) {
        fprintf(stderr, "Erreur de lecture du label\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    fclose(file);

    return (int)label;
}

// One-Hot Encoding
void create_target(int label, float target[NUM_CLASSES]) {

    for (int i = 0; i < NUM_CLASSES; i++) {
        target[i] = 0.0f;
    }

    target[label] = 1.0f;
}

void display_image(float image[IMAGE_SIZE]) {

    for (int row = 0; row < ROWS; row++) {

        for (int col = 0; col < COLS; col++) {

            float pixel = image[row * COLS + col];

            if (pixel > 0.5f) {
                printf("##");
            } else {
                printf("  ");
            }
        }

        printf("\n");
    }
}

float random_weight(float limit) {

    float random_value = (float)rand() / RAND_MAX;

    return -limit + 2.0f * limit * random_value;
}

void initialize_network(NeuralNetwork *nn) {

    float limit1 = 1.0f / sqrtf(INPUT_SIZE);
    float limit2 = 1.0f / sqrtf(HIDDEN_SIZE);

    // Initialisation W1 et b1
    for (int h = 0; h < HIDDEN_SIZE; h++) {

        nn->b1[h] = 0.0f;

        for (int j = 0; j < INPUT_SIZE; j++) {

            nn->W1[h][j] = random_weight(limit1);

        }
    }

    // Initialisation W2 et b2
    for (int i = 0; i < OUTPUT_SIZE; i++) {

        nn->b2[i] = 0.0f;

        for (int h = 0; h < HIDDEN_SIZE; h++) {

            nn->W2[i][h] = random_weight(limit2);

        }
    }
}

float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void forward(
    float *W1,
    float *b1,
    float *W2,
    float *b2,
    int input_size,
    int hidden_size,
    int output_size,
    float *input,
    float *hidden,
    float *output
) {
    //calcul couche cachée
    for (int h = 0; h < hidden_size; h++) {
        float u = b1[h];

        for (int j = 0; j < input_size; j++) {
            u += W1[h * input_size + j] * input[j];
        }

        hidden[h] = sigmoid(u);
    }
    // calcul couche sortie
    for (int i = 0; i < output_size; i++) {
        float v = b2[i];

        for (int h = 0; h < hidden_size; h++) {
            v += W2[i * hidden_size + h] * hidden[h];
        }

        output[i] = sigmoid(v);
    }
}

int predict(float output[OUTPUT_SIZE]) {

    int predicted = 0;

    for (int i = 1; i < OUTPUT_SIZE; i++) {

        if (output[i] > output[predicted]) {
            predicted = i;
        }
    }

    return predicted;
}


float compute_loss(
    float output[OUTPUT_SIZE],
    float target[OUTPUT_SIZE]
) {
    float loss = 0.0f;

    for (int i = 0; i < OUTPUT_SIZE; i++) {
        float error = target[i] - output[i];
        loss += 0.5f * error * error;
    }

    return loss;
}


void backward(
    float *W1,
    float *b1,
    float *W2,
    float *b2,
    int input_size,
    int hidden_size,
    int output_size,
    float *input,
    float *hidden,
    float *output,
    float *target,
    float eta
) {
    float delta_output[output_size];
    float delta_hidden[hidden_size];

    // calcul gradient output
    for (int i = 0; i < output_size; i++) {

        delta_output[i] =
            (output[i] - target[i])
            * output[i]
            * (1.0f - output[i]);
    }

    // calcul gradient hidden
    for (int h = 0; h < hidden_size; h++) {

        float sum = 0.0f;

        for (int i = 0; i < output_size; i++) {

            sum += W2[i * hidden_size + h] * delta_output[i];
        }

        delta_hidden[h] =
            hidden[h] * (1.0f - hidden[h]) * sum;
    }

    // calcul poids et biais hidden -> output
    for (int i = 0; i < output_size; i++) {

        for (int h = 0; h < hidden_size; h++) {

            W2[i * hidden_size + h] -=
                eta * delta_output[i] * hidden[h];
        }

        b2[i] -= eta * delta_output[i];
    }

    // calcul poids et biais input -> hidden
    for (int h = 0; h < hidden_size; h++) {

        for (int j = 0; j < input_size; j++) {

            W1[h * input_size + j] -=
                eta * delta_hidden[h] * input[j];
        }

        b1[h] -= eta * delta_hidden[h];
    }
}

void test_small_network(void) {

    // architecture : 2 entrées -> 2 neurones cachés -> 2 sorties

    float W1[2][2] = {
        {0.2f, 0.4f},
        {0.3f, 0.1f}
    };

    float b1[2] = {0.0f, 0.0f};

    float W2[2][2] = {
        {0.2f, 0.5f},
        {0.4f, 0.3f}
    };

    float b2[2] = {0.0f, 0.0f};

    float input[2] = {0.5f, 0.8f};
    float target[2] = {1.0f, 0.0f};

    float hidden[2];
    float output[2];

    float eta = 0.1f;

    // forward
    forward(
        &W1[0][0], b1,
        &W2[0][0], b2,
        2, 2, 2,
        input, hidden, output
    );

    printf("\n--- TEST RESEAU 2-2-2 ---\n");

    printf("Couche cachee : %.8f %.8f\n",
           hidden[0], hidden[1]);

    printf("Sortie : %.8f %.8f\n",
           output[0], output[1]);

    printf("Loss : %.8f\n",
           0.5f * (
               (target[0] - output[0]) * (target[0] - output[0]) +
               (target[1] - output[1]) * (target[1] - output[1])
           ));

    // backward
    backward(
        &W1[0][0], b1,
        &W2[0][0], b2,
        2, 2, 2,
        input, hidden, output, target, eta
    );

    printf("\nPoids apres apprentissage :\n");

    printf("W1:\n");
    for (int h = 0; h < 2; h++) {
        printf("%.8f %.8f\n", W1[h][0], W1[h][1]);
    }

    printf("W2:\n");
    for (int i = 0; i < 2; i++) {
        printf("%.8f %.8f\n", W2[i][0], W2[i][1]);
    }

    printf("b1 : %.8f %.8f\n", b1[0], b1[1]);
    printf("b2 : %.8f %.8f\n", b2[0], b2[1]);
}

void shuffle_indices(int indices[], int size) {

    for (int i = size - 1; i > 0; i--) {

        int j = rand() % (i + 1);

        int temp = indices[i];
        indices[i] = indices[j];
        indices[j] = temp;
    }
}

// lit image
void read_image(FILE *file, int index, float image[IMAGE_SIZE]) {

    long offset = 16L + (long)index * IMAGE_SIZE;

    if (fseek(file, offset, SEEK_SET) != 0) {
        fprintf(stderr, "Erreur de positionnement image\n");
        exit(EXIT_FAILURE);
    }

    unsigned char pixels[IMAGE_SIZE];

    if (fread(pixels, 1, IMAGE_SIZE, file) != IMAGE_SIZE) {
        fprintf(stderr, "Erreur de lecture image\n");
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < IMAGE_SIZE; i++) {
        image[i] = pixels[i] / 255.0f;
    }
}


// lit label
int read_label(FILE *file, int index) {

    if (fseek(file, 8L + index, SEEK_SET) != 0) {
        fprintf(stderr, "Erreur de positionnement label\n");
        exit(EXIT_FAILURE);
    }

    unsigned char label;

    if (fread(&label, 1, 1, file) != 1) {
        fprintf(stderr, "Erreur de lecture label\n");
        exit(EXIT_FAILURE);
    }

    return (int)label;
}

void train_epoch(
    NeuralNetwork *nn,
    FILE *images_file,
    FILE *labels_file,
    int indices[],
    int count,
    float eta
) {
    float image[INPUT_SIZE];
    float target[OUTPUT_SIZE];
    float hidden[HIDDEN_SIZE];
    float output[OUTPUT_SIZE];

    for (int k = 0; k < count; k++) {

        int index = indices[k];

        read_image(images_file, index, image);

        int label = read_label(labels_file, index);

        create_target(label, target);

        forward(
            &nn->W1[0][0], nn->b1,
            &nn->W2[0][0], nn->b2,
            INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE,
            image, hidden, output
        );

        backward(
            &nn->W1[0][0], nn->b1,
            &nn->W2[0][0], nn->b2,
            INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE,
            image, hidden, output, target, eta
        );
    }
}

Metrics evaluate(
    NeuralNetwork *nn,
    FILE *images_file,
    FILE *labels_file,
    int start_index,
    int count
) {
    float image[INPUT_SIZE];
    float target[OUTPUT_SIZE];
    float hidden[HIDDEN_SIZE];
    float output[OUTPUT_SIZE];

    float total_loss = 0.0f;
    int correct = 0;

    for (int k = 0; k < count; k++) {

        int index = start_index + k;

        read_image(images_file, index, image);

        int label = read_label(labels_file, index);

        create_target(label, target);

        forward(
            &nn->W1[0][0], nn->b1,
            &nn->W2[0][0], nn->b2,
            INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE,
            image, hidden, output
        );

        total_loss += compute_loss(output, target);

        if (predict(output) == label) {
            correct++;
        }
    }

    Metrics result;

    result.loss = total_loss / count;
    result.accuracy = 100.0f * correct / count;

    return result;
}


int main(void) {
//Question1
    float image[IMAGE_SIZE];
    float target[NUM_CLASSES];

    int index = 0;

    // Lecture de l'image
    load_image(
        "data/train-images-idx3-ubyte",
        index,
        image
    );

    // Lecture du label
    int label = load_label(
        "data/train-labels-idx1-ubyte",
        index
    );

    // Création du vecteur cible
    create_target(label, target);

    printf("Image MNIST numero : %d\n", index);
    printf("Label reel : %d\n\n", label);

    display_image(image);

    printf("\nVecteur cible :\n");

    for (int i = 0; i < NUM_CLASSES; i++) {
        printf("%.0f ", target[i]);
    }

    printf("\n");
// Fin question 1

//question 2
    srand(42);

    NeuralNetwork nn;

    initialize_network(&nn);

    printf("Initialisation du reseau terminee.\n");

    printf("W1[0][0] = %f\n", nn.W1[0][0]);
    printf("W2[0][0] = %f\n", nn.W2[0][0]);

    printf("b1[0] = %f\n", nn.b1[0]);
    printf("b2[0] = %f\n", nn.b2[0]);
//fin question 2

//question 3
    float hidden[HIDDEN_SIZE];
    float output[OUTPUT_SIZE];

    forward(
    &nn.W1[0][0],
    nn.b1,
    &nn.W2[0][0],
    nn.b2,
    INPUT_SIZE,
    HIDDEN_SIZE,
    OUTPUT_SIZE,
    image,
    hidden,
    output
    );

    printf("\nScores du reseau :\n");

    for (int i = 0; i < OUTPUT_SIZE; i++) {
        printf("Chiffre %d : %.6f\n", i, output[i]);
    }

    int prediction = predict(output);

    printf("\nPrediction : %d\n", prediction);
    printf("Label reel : %d\n", label);
//fin question 3

    // Question 6
    test_small_network();
    // fin question 6

    // Entraînement

    #define TRAIN_SIZE 5000
    #define VALIDATION_SIZE 1000
    #define EPOCHS 5

    float eta = 0.01f;

    // ouvrir les fichiers
    FILE *images_file = fopen("data/train-images-idx3-ubyte", "rb");
    FILE *labels_file = fopen("data/train-labels-idx1-ubyte", "rb");

    if (images_file == NULL || labels_file == NULL) {
        perror("Erreur ouverture fichiers MNIST");
        return EXIT_FAILURE;
    }

    // initialiser les indices
    int train_indices[TRAIN_SIZE];

    for (int i = 0; i < TRAIN_SIZE; i++) {
        train_indices[i] = i;
    }

    // save
    NeuralNetwork best_nn;
    float best_val_loss = FLT_MAX;

    printf("\n===== DEBUT ENTRAINEMENT MNIST =====\n");

    for (int epoch = 0; epoch < EPOCHS; epoch++) {

        shuffle_indices(train_indices, TRAIN_SIZE);

        train_epoch(
            &nn,
            images_file,
            labels_file,
            train_indices,
            TRAIN_SIZE,
            eta
        );

        Metrics train_metrics = evaluate(
            &nn,
            images_file,
            labels_file,
            0,
            TRAIN_SIZE
        );

        Metrics val_metrics = evaluate(
            &nn,
            images_file,
            labels_file,
            TRAIN_SIZE,
            VALIDATION_SIZE
        );

        printf("\nEpoque %d/%d\n", epoch + 1, EPOCHS);

        printf("Train      - Loss: %.6f | Accuracy: %.2f%%\n",
            train_metrics.loss,
            train_metrics.accuracy);

        printf("Validation - Loss: %.6f | Accuracy: %.2f%%\n",
            val_metrics.loss,
            val_metrics.accuracy);

        if (val_metrics.loss < best_val_loss) {

            best_val_loss = val_metrics.loss;
            best_nn = nn;

            printf("Nouveau meilleur modele !\n");
        }
    }

    nn = best_nn;

    printf("\nMeilleure loss validation : %.6f\n", best_val_loss);

    // Evaluation finale sur MNIST TEST

    FILE *test_images = fopen("data/t10k-images-idx3-ubyte", "rb");
    FILE *test_labels = fopen("data/t10k-labels-idx1-ubyte", "rb");

    if (test_images == NULL || test_labels == NULL) {
        perror("Erreur ouverture fichiers test");
        return EXIT_FAILURE;
    }

    Metrics test_metrics = evaluate(
        &nn,
        test_images,
        test_labels,
        0,
        10000
    );

    printf("\n===== EVALUATION FINALE MNIST =====\n");

    printf("Test Loss     : %.6f\n", test_metrics.loss);
    printf("Test Accuracy : %.2f%%\n", test_metrics.accuracy);

    fclose(test_images);
    fclose(test_labels);

    fclose(images_file);
    fclose(labels_file);

    printf("===== FIN ENTRAINEMENT MNIST =====\n");
    return 0;
}