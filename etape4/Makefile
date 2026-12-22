CC = gcc
CFLAGS = -O2 -std=c11 -Wall -Wextra
.PHONY: tout court memoire recherche figures clean

tout: mnist quantification memoire_pico libreseau.so libquantification.so

mnist: main.c reseau.c reseau.h
	$(CC) $(CFLAGS) main.c reseau.c -o $@ -lm
quantification: quantification.c reseau.c reseau.h
	$(CC) $(CFLAGS) quantification.c reseau.c -o $@ -lm
memoire_pico: memoire.c reseau.h
	$(CC) $(CFLAGS) memoire.c -o $@
# Bibliotheques chargees par tests/test_reseau.py
libreseau.so: reseau.c reseau.h
	$(CC) $(CFLAGS) -shared -fPIC reseau.c -o $@ -lm
libquantification.so: quantification.c reseau.c reseau.h
	$(CC) $(CFLAGS) -shared -fPIC quantification.c reseau.c -o $@ -lm

# Execution courte : eta=0.01 puis campagne commune eta=0.3, graines 42 43 44
court: mnist
	mkdir -p resultats
	echo "eta,graine,test_loss,test_acc,n" > resultats/test.csv
	./mnist 0.01 42 > resultats/execution_eta0.01_graine42.txt
	for g in 42 43 44; do ./mnist 0.3 $$g > resultats/execution_eta0.3_graine$$g.txt || exit 1; done
	cat resultats/test.csv

memoire: memoire_pico
	mkdir -p resultats
	./memoire_pico | tee resultats/memoire.md

# A lancer APRES le commit de experiments/hypothesis.md
recherche: quantification
	./quantification | tee resultats/quantification.csv

figures:
	python3 tracer_resultats.py

clean:
	rm -f mnist quantification memoire_pico *.so
