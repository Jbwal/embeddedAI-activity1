#include <stdio.h>
#include <stdlib.h>

#define INPUT_SIZE 48

#define LEARNING_RATE 0.01f
#define INITIAL_BIAS -0.5f
#define RANDOM_SEED 42

/*
 * Lit un motif depuis un fichier.
 *
 * Format :
 * - 8 lignes de 6 pixels
 * - 1 ligne contenant la classe attendue
 *
 * '.' -> 0
 * '*' -> 1
 *
 * Retourne 1 si la lecture réussit, 0 sinon.
 */
int read_pattern(const char *filename,
                 float pixels[INPUT_SIZE],
                 int *target)
{
    FILE *file = fopen(filename, "r");

    if (file == NULL) {
        perror(filename);
        return 0;
    }

    char line[128];
    int index = 0;

    /* Lire les 8 lignes de pixels. */
    for (int row = 0; row < 8; row++) {

        if (fgets(line, sizeof(line), file) == NULL) {
            fprintf(stderr,
                    "Erreur : ligne %d manquante dans %s\n",
                    row + 1, filename);

            fclose(file);
            return 0;
        }

        int column = 0;

        while (line[column] != '\0' &&
               line[column] != '\n' &&
               line[column] != '\r') {

            if (line[column] == '.') {

                pixels[index++] = 0.0f;

            } else if (line[column] == '*') {

                pixels[index++] = 1.0f;

            } else {

                fprintf(stderr,
                        "Caractere invalide dans %s\n",
                        filename);

                fclose(file);
                return 0;
            }

            column++;
        }

        if (column != 6) {
            fprintf(stderr,
                    "Erreur : la ligne %d de %s "
                    "doit contenir 6 pixels\n",
                    row + 1, filename);

            fclose(file);
            return 0;
        }
    }

    /* Lire la classe attendue. */
    if (fgets(line, sizeof(line), file) == NULL) {
        fprintf(stderr,
                "Erreur : classe manquante dans %s\n",
                filename);

        fclose(file);
        return 0;
    }

    if (line[0] != '0' && line[0] != '1') {
        fprintf(stderr,
                "Erreur : classe invalide dans %s\n",
                filename);

        fclose(file);
        return 0;
    }

    *target = line[0] - '0';

    fclose(file);

    return 1;
}


/* Calcul du score du perceptron. */
float calculate_score(const float pixels[INPUT_SIZE],
                      const float weights[INPUT_SIZE],
                      float bias)
{
    float score = bias;

    for (int j = 0; j < INPUT_SIZE; j++) {
        score += weights[j] * pixels[j];
    }

    return score;
}


/* Transforme le score en classe prédite. */
int predict(float score)
{
    return (score >= 0.0f) ? 1 : 0;
}


/* Corrige les poids et le biais. */
void update_parameters(const float pixels[INPUT_SIZE],
                       float weights[INPUT_SIZE],
                       float *bias,
                       int target,
                       int prediction)
{
    float error = (float)(target - prediction);

    for (int j = 0; j < INPUT_SIZE; j++) {
        weights[j] += LEARNING_RATE * error * pixels[j];
    }

    *bias += LEARNING_RATE * error;
}

void process_example(const float pixels[INPUT_SIZE],
                     float weights[INPUT_SIZE],
                     float *bias,
                     int target)
{
    float score = calculate_score(pixels, weights, *bias);
    int prediction = predict(score);
    int error = target - prediction;

    printf("\n--- Traitement d'un exemple ---\n");
    printf("Classe attendue : %d\n", target);
    printf("Score           : %.4f\n", score);
    printf("Prediction      : %d\n", prediction);
    printf("Erreur          : %d\n", error);

    update_parameters(pixels,
                      weights,
                      bias,
                      target,
                      prediction);

    printf("Nouveau biais   : %.4f\n", *bias);
}


int main(void)
{
    float zero_pixels[INPUT_SIZE];
    float one_pixels[INPUT_SIZE];

    int zero_target;
    int one_target;

    float weights[INPUT_SIZE];
    float bias = INITIAL_BIAS;

    /* Initialisation reproductible des poids. */
    srand(RANDOM_SEED);

    for (int j = 0; j < INPUT_SIZE; j++) {
        weights[j] = -0.1f
                    + 0.2f * ((float)rand() / RAND_MAX);
    }

    /* Lecture des deux motifs. */
    if (!read_pattern("/home/jean/CoursAIEmbarque/Activite1/student-materials/patterns/zero.txt",
                      zero_pixels,
                      &zero_target)) {
        return EXIT_FAILURE;
    }

    if (!read_pattern("/home/jean/CoursAIEmbarque/Activite1/student-materials/patterns/un.txt",
                      one_pixels,
                      &one_target)) {
        return EXIT_FAILURE;
    }

    printf("Lecture des donnees reussie.\n");
    printf("Classe du zero : %d\n", zero_target);
    printf("Classe du un   : %d\n", one_target);

    printf("Biais initial : %.4f\n", bias);

    printf("\nPoids initiaux :\n");

    for (int j = 0; j < INPUT_SIZE; j++) {
        printf("w[%02d] = %.4f\n", j, weights[j]);
    }

    /*
     * La boucle d'apprentissage et les tests
     * seront ajoutes dans les prochaines questions.
     */

    return EXIT_SUCCESS;
}

