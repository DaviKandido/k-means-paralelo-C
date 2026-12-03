#include "kmeans.h"

// Calcula a distância euclidiana ao quadrado entre dois pontos (ponto_a e ponto_b) de dimensão qtd_dimensoes
static double get_distancia_euclidiana_quadrada(const double *ponto_a, const double *ponto_b, int qtd_dimensoes){
  double soma = 0.0;

  /**
   * Paralelizado:
   * 1) Laço que calcula a distância euclidiana ao quadrado entre dois pontos (ponto_a e ponto_b) de dimensão qtd_dimensoes
   * 2) A diretiva `#pragma omp simd reduction(+:soma)` foi utilizada para permitir a vetorização do laço e garantir que a soma seja corretamente acumulada
   * 3) simd autoriza explicitamento o compilador a realizar essas somas parciais nos canais vetoriais
   */
  #pragma omp simd reduction(+:soma)
  for (int d = 0; d < qtd_dimensoes; ++d) {
    const double diferenca = ponto_a[d] - ponto_b[d];
    soma += diferenca * diferenca;
  }
  return soma;
}

// Normaliza os dados (matriz qtd_pontos x qtd_dimensoes): (valor - média) / desvio padrão, coluna por coluna
static void normalizar_colunas(double* const dados, const int qtd_pontos, const int qtd_dimensoes){

  double *media = (double*)calloc(qtd_dimensoes, sizeof(double));
  double *fator = (double*)calloc(qtd_dimensoes, sizeof(double)); // acumula soma dos quadrados e depois guarda 1/desvio


  #pragma omp parallel
  {
    /**
     * Paralelizado:
     * 1) Acumula somas e somas dos quadrados percorrendo os PONTOS em paralelo
     */
    
    #pragma omp for reduction(+:media[:qtd_dimensoes], fator[:qtd_dimensoes])
    for (int i = 0; i < qtd_pontos; ++i) {
      const double *ponto = dados + i * qtd_dimensoes;
      for (int j = 0; j < qtd_dimensoes; ++j) {
        const double valor = ponto[j];
        media[j] += valor;
        fator[j] += valor * valor;
      }
    }


    //Calcula média e inverso do desvio padrão para cada coluna
    // A primeira thread que chegar aqui faz o cálculo, as outras esperam (single)
    #pragma omp single
    {
      for (int j = 0; j < qtd_dimensoes; ++j) {
        const double m = media[j] / qtd_pontos;
        const double mq = fator[j] / qtd_pontos;
        double desvio = fabs(mq - m * m);
        if (desvio == 0.0) desvio = 1.0;
        media[j] = m;
        fator[j] = 1.0 / sqrt(desvio);
      }
    }

    
    /**
     * Paralelizado:
     * 3) Normaliza todos os pontos em paralelo (cada thread escreve em linhas exclusivas: zero false sharing)
     */
    #pragma omp for
    for (int i = 0; i < qtd_pontos; ++i) {
      double *ponto = dados + i * qtd_dimensoes;
      #pragma omp simd
      for (int j = 0; j < qtd_dimensoes; ++j) {
        ponto[j] = (ponto[j] - media[j]) * fator[j];
      }
    }

  }
  free(media);
  free(fator);
}

// Verifica se 'valor' aparece entre os 'tamanho' primeiros elementos de 'lista'.
static char contem_valor(const int *indices_sorteados, const int valor, int tamanho){
  for (; tamanho > 0; --tamanho) {
    if (*indices_sorteados == valor){
      return 1;
    }
    ++indices_sorteados;
  }
  return 0;
}

// Escolhe os k centros iniciais sorteando k pontos distintos dos dados.
static void definir_centroides_iniciais(const double* const dados, double* const centroides, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){
  int *indices_sorteados = (int*)malloc(qtd_clusters * sizeof(int));

  // Escolhe um centro por iteração (garantindo que seja distinto dos já escolhidos)
  int i;
  for (i = 0; i < qtd_clusters; ++i) {
    int sorteado = rand() % qtd_pontos;
    while (contem_valor(indices_sorteados, sorteado, i)) { // Verifica se já foi escolhido como centro
      sorteado = rand() % qtd_pontos;
    }
    indices_sorteados[i] = sorteado;
    memcpy(centroides + i * qtd_dimensoes, dados + sorteado * qtd_dimensoes, qtd_dimensoes * sizeof(double));
  }
  free(indices_sorteados);
}

// Determina a qual cluster o ponto pertence (o do centroide mais próximo), dados os k centroides.
static int get_cluster_mais_proximo(const double* const ponto, const double* const centroides, const int qtd_dimensoes, int qtd_clusters){

  int cluster_mais_proximo = --qtd_clusters;
  double menor_distancia = get_distancia_euclidiana_quadrada(ponto, centroides + qtd_clusters * qtd_dimensoes, qtd_dimensoes);
  while (qtd_clusters > 0) {
    --qtd_clusters;
    const double distancia_atual = get_distancia_euclidiana_quadrada(ponto, centroides + qtd_clusters * qtd_dimensoes, qtd_dimensoes);
    if (distancia_atual < menor_distancia) {
      menor_distancia = distancia_atual;
      cluster_mais_proximo = qtd_clusters;
    }
  }
  return cluster_mais_proximo;
}

// Determina a partição inicial (rotulos) e o número de elementos em cada cluster (qtd_por_cluster) a partir dos centroides.
static int* definir_particao_inicial(const double* const dados, const double* const centroides, int* const qtd_por_cluster, int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  int *rotulos = (int*)malloc(qtd_pontos * sizeof(int));
  if (!rotulos) return NULL;
  memset(qtd_por_cluster, 0, qtd_clusters * sizeof(int));
  int i;

  /**
   * Paralelizado:
   * 1) O laço que atribui cada ponto ao centroide mais próximo e recontabiliza os tamanhos dos clusters
   * 2) A diretiva `reduction(+:qtd_por_cluster[:qtd_clusters])` foi utilizada para garantir que a contagem de pontos por cluster seja corretamente acumulada
   *     mesmo quando múltiplas threads estão atualizando o vetor `qtd_por_cluster` simultaneamente.
   */

  #pragma omp parallel for reduction(+:qtd_por_cluster[:qtd_clusters])
  for (i = 0; i < qtd_pontos; ++i) {
    const int cluster = get_cluster_mais_proximo(dados + i * qtd_dimensoes, centroides, qtd_dimensoes, qtd_clusters);
    rotulos[i] = cluster;
    ++qtd_por_cluster[cluster];
  }

  return rotulos;
}

// Executa uma iteração do k-means: recalcula os centroides e reatribui os pontos.
// Retorna 1 se algum ponto mudou de cluster (continua iterando) e 0 se nada mudou (terminou).
static char atualizar_particao(const double* const dados, double* const centroides, int* const rotulos, int* const qtd_por_cluster, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){
  memset(centroides, 0, qtd_clusters * qtd_dimensoes * sizeof(double));
  char mudou = 0;


  #pragma omp parallel
  {

    /**
     * Paralelizado:
     * 1) O laço que soma os pontos de cada cluster dentro do centroide
     * 2) A diretiva `reduction(+:centroides[:qtd_clusters*qtd_dimensoes])` foi utilizada para garantir que a soma dos pontos em cada cluster seja corretamente acumulada
     *    mesmo quando múltiplas threads estão atualizando o vetor `centroides`
     */
    #pragma omp for reduction(+:centroides[:qtd_clusters * qtd_dimensoes])
    for (int i = 0; i < qtd_pontos; ++i) {

      double* const centroide_do_cluster = centroides + rotulos[i] * qtd_dimensoes;
      const double* const ponto = dados + i * qtd_dimensoes;

      #pragma omp simd
      for (int j = 0; j < qtd_dimensoes; ++j) {
        centroide_do_cluster[j] += ponto[j]; // Modificação indiretamente do ponteiro do centroide
      }

    }

    // Divide pela quantidade de pontos do cluster: soma / quantidade = média
    // Apenas uma thread faz o cálculo, as outras esperam (single)
    #pragma omp single
    {
      for (int i = 0; i < qtd_clusters; ++i) {
        const double tamanho_do_cluster = qtd_por_cluster[i];
        double* const centroide = centroides + i * qtd_dimensoes;
        for (int j = 0; j < qtd_dimensoes; ++j) {
          centroide[j] /= tamanho_do_cluster;
        }
      }
      memset(qtd_por_cluster, 0, qtd_clusters * sizeof(int));  // Reatribui cada ponto ao centroide mais próximo e recontabiliza os tamanhos

    }


    /**
     * Paralelizado:
     * 1) O laço que reatribui cada ponto ao centroide mais próximo e recontabiliza os tamanhos dos clusters
     * 2) A diretiva `reduction(|:mudou)` foi utilizada para garantir que a variável `mudou` seja corretamente acumulada, indicando se algum ponto mudou de cluster
     * 3) A diretiva `reduction(+:qtd_por_cluster[:qtd_clusters])` foi utilizada para garantir que a contagem de pontos por cluster seja corretamente acumulada
     *    mesmo quando múltiplas threads estão atualizando o vetor `qtd_por_cluster` simultaneamente.
     */
    #pragma omp for reduction(|:mudou) reduction(+:qtd_por_cluster[:qtd_clusters])
    for (int i = 0; i < qtd_pontos; ++i) {
      const int novo_cluster = get_cluster_mais_proximo(dados + i * qtd_dimensoes, centroides, qtd_dimensoes, qtd_clusters);
      if (rotulos[i] != novo_cluster) {
        mudou = 1;
      }
      rotulos[i] = novo_cluster;
      ++qtd_por_cluster[novo_cluster];
    }
  }
  return mudou;
}



// k-means openmp (com normalização). Retorna os rótulos
int* kmeans_openmp(const double* const dados_originais, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  double *dados = (double*)malloc(qtd_pontos * qtd_dimensoes * sizeof(double));
  memcpy(dados, dados_originais, qtd_pontos * qtd_dimensoes * sizeof(double));
  normalizar_colunas(dados, qtd_pontos, qtd_dimensoes);
  double *centroides = (double*)malloc(qtd_clusters * qtd_dimensoes * sizeof(double));

  definir_centroides_iniciais(dados, centroides, qtd_pontos, qtd_dimensoes, qtd_clusters);

  int *qtd_por_cluster = (int*)malloc(qtd_clusters * sizeof(int));
  int *rotulos = definir_particao_inicial(dados, centroides, qtd_por_cluster, qtd_pontos, qtd_dimensoes, qtd_clusters);

  if (!rotulos) return NULL;
  while (atualizar_particao(dados, centroides, rotulos, qtd_por_cluster, qtd_pontos, qtd_dimensoes, qtd_clusters));

  free(dados);
  free(centroides);
  free(qtd_por_cluster);
  return rotulos;
}



// Executa o k-means openmp sem normalizar os dados.
int* kmeans_openmp_sem_normalizacao(const double* const dados, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  double *centroides = (double*)malloc(qtd_clusters * qtd_dimensoes * sizeof(double));
  definir_centroides_iniciais(dados, centroides, qtd_pontos, qtd_dimensoes, qtd_clusters);
  int *qtd_por_cluster = (int*)malloc(qtd_clusters * sizeof(int));

  int *rotulos = definir_particao_inicial(dados, centroides, qtd_por_cluster, qtd_pontos, qtd_dimensoes, qtd_clusters);

  if (!rotulos) return NULL;
  while (atualizar_particao(dados, centroides, rotulos, qtd_por_cluster, qtd_pontos, qtd_dimensoes, qtd_clusters));

  free(centroides);
  free(qtd_por_cluster);
  return rotulos;
}
