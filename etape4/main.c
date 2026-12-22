#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <time.h>
#include "reseau.h"

FILE *open_result(const char *filename) {

    FILE *file = fopen(filename, "w");

    if (file == NULL) {
        perror(filename);
        exit(EXIT_FAILURE);
    }

    return file;
}

int main(int argc, char *argv[]) {

    // Usage : ./mnist [eta] [graine]     (par defaut : 0.01 et 42)
    float eta = argc > 1 ? (float)atof(argv[1]) : 0.01f;
    unsigned int seed = argc > 2 ? (unsigned int)atoi(argv[2]) : 42;

    // Les resultats portent le nom du reglage, ex : resultats/poids_eta0.3_graine42.bin
    char weights_name[100], history_name[100], examples_name[100];
    sprintf(weights_name, "resultats/poids_eta%g_graine%u.bin", eta, seed);
    sprintf(history_name, "resultats/historique_eta%g_graine%u.csv", eta, seed);
    sprintf(examples_name, "resultats/exemples_eta%g_graine%u.csv", eta, seed);

    printf("Reglages : eta=%g graine=%u\n", eta, seed);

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
    srand(seed);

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

    FILE *history = open_result(history_name);
    fprintf(history, "epoque,train_loss,train_acc,val_loss,val_acc,secondes\n");

    printf("\n===== DEBUT ENTRAINEMENT MNIST =====\n");

    for (int epoch = 0; epoch < EPOCHS; epoch++) {

        shuffle_indices(train_indices, TRAIN_SIZE);

        // seul l'apprentissage est chronometre, pas l'evaluation
        clock_t start = clock();

        train_epoch(
            &nn,
            images_file,
            labels_file,
            train_indices,
            TRAIN_SIZE,
            eta
        );

        double seconds = (double)(clock() - start) / CLOCKS_PER_SEC;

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

        fprintf(history, "%d,%.6f,%.2f,%.6f,%.2f,%.3f\n", epoch + 1,
            train_metrics.loss, train_metrics.accuracy,
            val_metrics.loss, val_metrics.accuracy, seconds);

        if (val_metrics.loss < best_val_loss) {

            best_val_loss = val_metrics.loss;
            best_nn = nn;

            printf("Nouveau meilleur modele !\n");
        }
    }

    fclose(history);

    // Export, puis relecture dans un reseau vide : c'est le reseau RELU
    // qui passe le test final, donc le fichier est bien suffisant.
    save_network(weights_name, &best_nn);
    load_network(weights_name, &nn);

    if (memcmp(&nn, &best_nn, sizeof(NeuralNetwork)) != 0) {
        fprintf(stderr, "Les poids relus sont differents !\n");
        return EXIT_FAILURE;
    }

    printf("\nPoids exportes puis relus a l'identique : %s\n", weights_name);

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

    // Dix premiers exemples du test : reel / predit
    FILE *examples = open_result(examples_name);
    fprintf(examples, "indice,reel,predit,score\n");

    for (int i = 0; i < 10; i++) {
        read_image(test_images, i, image);
        forward(&nn.W1[0][0], nn.b1, &nn.W2[0][0], nn.b2,
                INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, image, hidden, output);
        prediction = predict(output);
        fprintf(examples, "%d,%d,%d,%.4f\n", i,
                read_label(test_labels, i), prediction, output[prediction]);
    }

    fclose(examples);

    // Une ligne par execution, ajoutee a la fin du tableau commun
    FILE *summary = fopen("resultats/test.csv", "a");
    if (summary == NULL) {
        perror("resultats/test.csv");
        return EXIT_FAILURE;
    }
    fprintf(summary, "%g,%u,%.6f,%.2f,10000\n", eta, seed,
            test_metrics.loss, test_metrics.accuracy);
    fclose(summary);

    fclose(test_images);
    fclose(test_labels);

    fclose(images_file);
    fclose(labels_file);

    printf("===== FIN ENTRAINEMENT MNIST =====\n");
    return 0;
}
