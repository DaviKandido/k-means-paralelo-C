/**
 * @brief Programa principal do projeto de k-means.
 *
 * @authors: Davi Cândido de Almeida - 857859
 *           Vitor Leite Setragni - 857043
 *
 * RESULTADOS:
 *
 * obs:(versão com normalização no PC próprio)
 * Sequencial : ~89,1 s (referência, speedup 1,00)
 *
 * OpenMP     : 1 thread  = 46,9 s (1,82x)
 *              2 threads = 28,0 s (3,12x)
 *              4 threads = 16,7 s (5,35x)
 *              8 threads = 11,5 s (7,84x)
 *             16 threads = 10,6 s (8,44x)
 *             32 threads =  9,5 s (9,64x)
 *             64 threads =  9,7 s (9,41x)
 *
 * RESULTADOS (versão com normalização no Colab)
 * Sequencial : ~156,7 s (referência, speedup 1,00)
 *
 * OpenMP     : 1 thread  = 86,0 s (1,82x)
 *              2 threads = 53,9 s (2,92x)
 *              4 threads = 53,9 s (2,90x)
 *              8 threads = 54,7 s (2,87x)
 *
 * CUDA       : ~13,4 s (~11,66x mais rápido que o sequencial)
 */


#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <limits.h>
#include <omp.h>

#include "help.h"
#include "kmeans.h"

typedef int* (*FuncaoKMeans)(const double* const, const int, const int, const int);

// ---------- Base de teste rápida ----------
#define BASE_TESTE_NOME  "mnist"
#define BASE_TESTE_DADOS "datasets/mnist/data.txt"
#define BASE_TESTE_IDEAL "datasets/mnist/res.txt"
#define BASE_TESTE_N 70000
#define BASE_TESTE_M 784
#define BASE_TESTE_K 10

#define QTD_METODOS 6
static const char *nomes_metodos[QTD_METODOS] = {"sequencial","sequen_s_nor.", "openmp", "openmp_s_nor.", "cuda", "cuda_s_nor."};
static const FuncaoKMeans funcoes_metodos[QTD_METODOS] = {kmeans_sequencial, kmeans_sequencial_sem_normalizacao, kmeans_openmp, kmeans_openmp_sem_normalizacao, kmeans_cuda, kmeans_cuda_sem_normalizacao};

// Lê uma linha digitada no teclado
static void ler_linha(char *texto, int tamanho) {
	if (!fgets(texto, tamanho, stdin)) {
		puts("\nEntrada encerrada.");
		exit(1);
	}
	texto[strcspn(texto, "\r\n")] = '\0';
}

// Faz uma pergunta e guarda a resposta em texto. Se o usuário só apertar ENTER, a resposta fica vazia.
static void perguntar_texto(const char *pergunta, char *resposta, int tamanho) {
	printf("%s", pergunta);
	ler_linha(resposta, tamanho);
}

// Pergunta um número inteiro entre minimo e maximo e repete a pergunta até receber um valor válido.
static int perguntar_inteiro(const char *pergunta, int minimo, int maximo) {
	char texto[64];
	while (1) {
		printf("%s", pergunta);
		ler_linha(texto, sizeof(texto));
		char *fim;
		const long valor = strtol(texto, &fim, 10);
		if (fim != texto && *fim == '\0' && valor >= minimo && valor <= maximo) return (int)valor;
		printf("Valor inválido: digite um número entre %d e %d.\n", minimo, maximo);
	}
}

int main(void) {
	char arquivo_dados[1024], arquivo_ideal[1024], arquivo_saida[1024], resposta[64];

	// ---------- Perguntas ----------
	int n, m, k;
	perguntar_texto("Usar a base de teste rápida (" BASE_TESTE_NOME ")? Digite s para pular os parâmetros, ou ENTER para informar os dados: ", resposta, sizeof(resposta));
	if (resposta[0] == 's' || resposta[0] == 'S') {

		// Preenche tudo sozinho: arquivo de dados, n, m, k e rótulos corretos (sem gravar resultado em arquivo)
		strcpy(arquivo_dados, BASE_TESTE_DADOS);
		strcpy(arquivo_ideal, BASE_TESTE_IDEAL);
		arquivo_saida[0] = '\0';
		n = BASE_TESTE_N;
		m = BASE_TESTE_M;
		k = BASE_TESTE_K;
		printf("Base de teste: %s (n = %d, m = %d, k = %d)\n", BASE_TESTE_NOME, n, m, k);
	} else {
		do {
			perguntar_texto("Arquivo de dados (ex.: datasets/iris/data.txt): ", arquivo_dados, sizeof(arquivo_dados));
		} while (arquivo_dados[0] == '\0');
		n = perguntar_inteiro("Quantidade de pontos (n): ", 1, INT_MAX);
		m = perguntar_inteiro("Quantidade de atributos (m): ", 1, INT_MAX);
		k = perguntar_inteiro("Quantidade de clusters (k): ", 1, n);
		perguntar_texto("Arquivo com os rótulos corretos, para calcular a precisão (ENTER para pular): ", arquivo_ideal, sizeof(arquivo_ideal));
		perguntar_texto("Arquivo para gravar o resultado (ENTER para não gravar): ", arquivo_saida, sizeof(arquivo_saida));
	}

	puts("Método: 1) Sequencial   2) Sequencial s/normalização  3) Openmp  4) OpenMP s/normalização  5) Cuda  6) Cuda s/normalização  7) todos (compara todos) 8) Todos PC (SEM CUDA)");
	const int opcao = perguntar_inteiro("Escolha (1-8): ", 1, 8);
	const int todos = (opcao == 7 || opcao == 8);
	const int metodo_escolhido = opcao - 1; // posição em nomes_metodos (só vale quando não é "todos")

	int MENO_METODOS = 0;
	if (opcao == 8) {
		MENO_METODOS = 2;
	}

	if (todos || metodo_escolhido == 2 || metodo_escolhido == 3) {
		perguntar_texto("Número de threads do OpenMP (ENTER para o padrão): ", resposta, sizeof(resposta));
		if (atoi(resposta) > 0) omp_set_num_threads(atoi(resposta));
	}
	perguntar_texto("Semente do sorteio dos centroides (ENTER para aleatória): ", resposta, sizeof(resposta));
	const unsigned int semente = (resposta[0] != '\0') ? (unsigned int)strtoul(resposta, NULL, 10) : (unsigned int)time(NULL);

	// ---------- Leitura dos arquivos ----------
	double *x = (double*)malloc(n * m * sizeof(double));
	if (!x) {
		puts("Erro de alocação de memória (talvez não haja memória suficiente para o método escolhido)...");
		exit(1);
	}
	scanner_data(arquivo_dados, x, n * m);

	int *ideal = NULL;
	if (arquivo_ideal[0] != '\0') {
		ideal = (int*)malloc(n * sizeof(int));
		if (ideal) scanner_ideal_rotulos(arquivo_ideal, ideal, n);
	}

	// ---------- Execução ----------
	// Executa cada método escolhido. Antes de cada um, srand(semente) garante os MESMOS centroides iniciais.
	int *rotulos[QTD_METODOS] = {NULL, NULL, NULL};
	double tempos[QTD_METODOS] = {0.0, 0.0, 0.0};
	for (int i = 0; i < QTD_METODOS - MENO_METODOS; ++i) {
		if (!todos && i != metodo_escolhido) continue;
		srand(semente);
		const double inicio = omp_get_wtime(); // tempo real (clock() somaria o tempo de todas as threads)
		rotulos[i] = funcoes_metodos[i](x, n, m, k);
		tempos[i] = omp_get_wtime() - inicio;
		if (!rotulos[i]) {
			puts("Erro de alocação de memória (talvez não haja memória suficiente para o método escolhido)...");
			exit(1);
		}
	}

	// ---------- Tabela de comparação ----------
	printf("\n\nsemente = %u | threads OpenMP = %d | n = %d, m = %d, k = %d\n", semente, omp_get_max_threads(), n, m, k);
	printf("Arquivo de dados: %s\n\n", arquivo_dados);
	printf("%-16s %-16s %-14s %-14s %s\n", "Metodo", "Tempo (s)", "Speedup", "Precisao", "Rotulos diferentes do sequencial com normalização");
	for (int i = 0; i < QTD_METODOS - MENO_METODOS; ++i) {
		if (!rotulos[i]) continue;
		printf("%-16s %-16.6f", nomes_metodos[i], tempos[i]);
		if (rotulos[0]) printf(" %-14.2f", tempos[0] / tempos[i]);
		else printf(" %-14s", "-");
		if (ideal) printf(" %-14.5f", get_precision(ideal, rotulos[i], n));
		else printf(" %-14s", "-");
		if (rotulos[0]) printf(" %d\n", contar_rotulos_diferentes(rotulos[0], rotulos[i], n));
		else printf(" -\n");
	}

	// ---------- Gravação ----------
	// Grava o resultado de cada método (no modo "todos" o nome do método é acrescentado ao arquivo)
	if (arquivo_saida[0] != '\0') {
		for (int i = 0; i < QTD_METODOS - MENO_METODOS; ++i) {
			if (!rotulos[i]) continue;
			char nome_saida[1100];
			if (todos) snprintf(nome_saida, sizeof(nome_saida), "%s.%s", arquivo_saida, nomes_metodos[i]);
			else snprintf(nome_saida, sizeof(nome_saida), "%s", arquivo_saida);
			if (ideal) printf_full_result(nome_saida, rotulos[i], n, get_precision(ideal, rotulos[i], n));
			else printf_result(nome_saida, rotulos[i], n);
		}
	}

	for (int i = 0; i < QTD_METODOS - MENO_METODOS; ++i) free(rotulos[i]);
	free(ideal);
	free(x);
	return 0;
}