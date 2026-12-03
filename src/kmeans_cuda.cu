#include <cuda_runtime.h>

// Compatibilidade entre NVCC e GCC.
extern "C" int* kmeans_cuda(const double*, int, int, int);
extern "C" int* kmeans_cuda_sem_normalizacao(const double*, int, int, int);

#include "kmeans.h"

#define THREADS_POR_BLOCO 256

// Calcula a distância euclidiana ao quadrado.
// agora a função é utilizada somente na GPU.
__device__ static double get_distancia_euclidiana_quadrada(const double *ponto_a, const double *ponto_b, int qtd_dimensoes){
  double diferenca, soma = 0.0;

for (int i = 0; i < qtd_dimensoes; ++i) {
    diferenca = ponto_a[i] - ponto_b[i];
    soma += diferenca * diferenca;
}

  return soma;
}

// Normaliza os dados coluna por coluna.
// cada thread normaliza uma coluna da matriz.
__global__ void normalizar_colunas(double* const dados, const int qtd_pontos, const int qtd_dimensoes){

  // substitui o for externo pelo índice da thread.
  int j = blockIdx.x * blockDim.x + threadIdx.x;

  if (j < qtd_dimensoes) {
    double valor, desvio_padrao, media = 0.0, media_dos_quadrados = 0.0;

    // Acumula os valores da coluna e seus quadrados.
    for (int i = 0; i < qtd_pontos; ++i) {
      valor = dados[i * qtd_dimensoes + j];
      media += valor;
      media_dos_quadrados += valor * valor;
    }

    // Calcula a média e a média dos quadrados.
    media_dos_quadrados /= qtd_pontos;
    media /= qtd_pontos;

    // Calcula o inverso do desvio padrão.
    desvio_padrao = fabs(media_dos_quadrados - media * media);

    if (desvio_padrao == 0.0)
      desvio_padrao = 1.0;

    desvio_padrao = 1.0 / sqrt(desvio_padrao);

    // Normaliza os valores da coluna.
    for (int i = 0; i < qtd_pontos; ++i) {
      dados[i * qtd_dimensoes + j] =
          (dados[i * qtd_dimensoes + j] - media) * desvio_padrao;
    }
  }
}

// Verifica se 'valor' aparece entre os primeiros elementos da lista.
static char contem_valor(const int *lista, const int valor, int tamanho){
  for (; tamanho > 0; --tamanho) {
    if (*lista == valor) return 1;
    ++lista;
  }

  return 0;
}

// monta os centroides iniciais na GPU.
// Cada thread copia um atributo de um ponto sorteado.
__global__ void copiar_centroides_kernel(const double* const dados, double* const centroides, const int* const indices_sorteados, const int qtd_dimensoes, const int qtd_clusters){

  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < qtd_clusters * qtd_dimensoes) {

    int cluster = i / qtd_dimensoes;
    int dimensao = i % qtd_dimensoes;

    centroides[i] =
        dados[indices_sorteados[cluster] * qtd_dimensoes + dimensao];
  }
}

// Escolhe os k centros iniciais sorteando k pontos distintos.
// Mantém o sorteio original na CPU para garantir os mesmos
// índices iniciais das versões sequencial e OpenMP.
static void definir_centroides_iniciais(const double* const dados, double* const centroides, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  int *indices_sorteados = (int*)malloc(qtd_clusters * sizeof(int));

  int i;

  for (i = 0; i < qtd_clusters; ++i) {
    int sorteado = rand() % qtd_pontos;

    while (contem_valor(indices_sorteados, sorteado, i)) {
      sorteado = rand() % qtd_pontos;
    }

    indices_sorteados[i] = sorteado;
  }

  // transfere somente os índices sorteados.
  int *d_indices_sorteados;

  cudaMalloc((void**)&d_indices_sorteados,
             qtd_clusters * sizeof(int));

  cudaMemcpy(d_indices_sorteados, indices_sorteados,
             qtd_clusters * sizeof(int),
             cudaMemcpyHostToDevice);

  int qtd_blocos =
      (qtd_clusters * qtd_dimensoes - 1) / THREADS_POR_BLOCO + 1;

  // monta os centroides diretamente na GPU.
  copiar_centroides_kernel<<<qtd_blocos, THREADS_POR_BLOCO>>>(
      dados, centroides, d_indices_sorteados,
      qtd_dimensoes, qtd_clusters
  );

  cudaFree(d_indices_sorteados);
  free(indices_sorteados);
}

// Determina a qual cluster o ponto pertence.
// função utilizada somente na GPU.
__device__ static int get_cluster_mais_proximo(const double* const ponto, const double* const centroides, const int qtd_dimensoes, int qtd_clusters){

  int cluster_mais_proximo = --qtd_clusters;

  double menor_distancia =
      get_distancia_euclidiana_quadrada(
          ponto,
          centroides + qtd_clusters * qtd_dimensoes,
          qtd_dimensoes
      );

  while (qtd_clusters > 0) {
    --qtd_clusters;

    const double distancia_atual =
        get_distancia_euclidiana_quadrada(
            ponto,
            centroides + qtd_clusters * qtd_dimensoes,
            qtd_dimensoes
        );

    if (distancia_atual < menor_distancia) {
      menor_distancia = distancia_atual;
      cluster_mais_proximo = qtd_clusters;
    }
  }

  return cluster_mais_proximo;
}

// Determina a partição inicial.
// cada thread classifica um ponto.
__global__ void definir_particao_inicial_kernel(const double* const dados, const double* const centroides, int* const rotulos, int* const qtd_por_cluster, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < qtd_pontos) {

    const int cluster = get_cluster_mais_proximo(
        dados + i * qtd_dimensoes,
        centroides,
        qtd_dimensoes,
        qtd_clusters
    );

    rotulos[i] = cluster;

    // evita condição de corrida na contagem.
    atomicAdd(&qtd_por_cluster[cluster], 1);
  }
}

// executa a classificação inicial na GPU.
static int* definir_particao_inicial(const double* const dados, const double* const centroides, int* const qtd_por_cluster, int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  int *rotulos;

  cudaMalloc((void**)&rotulos, qtd_pontos * sizeof(int));

  cudaMemset(qtd_por_cluster, 0, qtd_clusters * sizeof(int));

  int qtd_blocos =
      (qtd_pontos - 1) / THREADS_POR_BLOCO + 1;

  definir_particao_inicial_kernel<<<qtd_blocos, THREADS_POR_BLOCO>>>(
      dados, centroides, rotulos, qtd_por_cluster,
      qtd_pontos, qtd_dimensoes, qtd_clusters
  );

  return rotulos;
}

// cada thread soma os atributos de um ponto
// ao centroide do seu respectivo cluster.
__global__ void somar_centroides_kernel(const double* const dados, double* const centroides, const int* const rotulos, const int qtd_pontos, const int qtd_dimensoes){

  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < qtd_pontos) {

    double* const centroide_do_cluster =
        centroides + rotulos[i] * qtd_dimensoes;

    const double* const ponto =
        dados + i * qtd_dimensoes;

    int j;

    for (j = 0; j < qtd_dimensoes; ++j) {

      // evita condições de corrida na soma.
      atomicAdd(&centroide_do_cluster[j], ponto[j]);
    }
  }
}

// cada thread calcula a média de um cluster.
__global__ void calcular_media_centroides_kernel(double* const centroides, const int* const qtd_por_cluster, const int qtd_dimensoes, const int qtd_clusters){

  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < qtd_clusters) {

    const double tamanho_do_cluster = qtd_por_cluster[i];

    double* const centroide =
        centroides + i * qtd_dimensoes;

    int j;

    for (j = 0; j < qtd_dimensoes; ++j) {
      centroide[j] /= tamanho_do_cluster;
    }
  }
}

// cada thread reatribui um ponto
// ao centroide mais próximo.
__global__ void reatribuir_pontos_kernel(const double* const dados, const double* const centroides, int* const rotulos, int* const qtd_por_cluster, int* const mudou, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < qtd_pontos) {

    const int novo_cluster = get_cluster_mais_proximo(
        dados + i * qtd_dimensoes,
        centroides,
        qtd_dimensoes,
        qtd_clusters
    );

    // evita condição de corrida em mudou.
    if (rotulos[i] != novo_cluster) {
      atomicExch(mudou, 1);
    }

    rotulos[i] = novo_cluster;

    // evita condição de corrida na contagem.
    atomicAdd(&qtd_por_cluster[novo_cluster], 1);
  }
}

// Executa uma iteração do K-means.
// substitui os três laços externos
// pelas chamadas dos kernels.
static char atualizar_particao(const double* const dados, double* const centroides, int* const rotulos, int* const qtd_por_cluster, int* const d_mudou, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  int qtd_blocos_pontos =
      (qtd_pontos - 1) / THREADS_POR_BLOCO + 1;

  int qtd_blocos_clusters =
      (qtd_clusters - 1) / THREADS_POR_BLOCO + 1;

  // Zera os centroides na GPU.
  cudaMemset(centroides, 0,
             (size_t)qtd_clusters * qtd_dimensoes * sizeof(double));

  // Soma os pontos de cada cluster.
  somar_centroides_kernel<<<qtd_blocos_pontos, THREADS_POR_BLOCO>>>(
      dados, centroides, rotulos,
      qtd_pontos, qtd_dimensoes
  );

  // Calcula a média dos centroides.
  calcular_media_centroides_kernel<<<qtd_blocos_clusters, THREADS_POR_BLOCO>>>(
      centroides, qtd_por_cluster,
      qtd_dimensoes, qtd_clusters
  );

  // Zera a quantidade de pontos dos clusters.
  cudaMemset(qtd_por_cluster, 0,
             qtd_clusters * sizeof(int));

  cudaMemset(d_mudou, 0, sizeof(int));

  // Reatribui os pontos aos centroides mais próximos.
  reatribuir_pontos_kernel<<<qtd_blocos_pontos, THREADS_POR_BLOCO>>>(
      dados, centroides, rotulos,
      qtd_por_cluster, d_mudou,
      qtd_pontos, qtd_dimensoes, qtd_clusters
  );

  // retorna somente a variável de convergência
  // para a CPU, aguardando a conclusão dos kernels.
  int mudou = 0;

  cudaMemcpy(&mudou, d_mudou,
             sizeof(int), cudaMemcpyDeviceToHost);

  return mudou;
}

// função auxiliar para compartilhar a execução
// entre as versões com e sem normalização.
static int* executar_kmeans_cuda(const double* const dados_originais, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters, const int normalizar){

  // Ponteiros para a memória da GPU.
  double *d_dados;
  double *d_centroides;

  int *d_qtd_por_cluster;
  int *d_rotulos;
  int *d_mudou;

  // Alocação dos dados na GPU.
  cudaMalloc((void**)&d_dados,
             (size_t)qtd_pontos * qtd_dimensoes * sizeof(double));

  cudaMalloc((void**)&d_centroides,
             (size_t)qtd_clusters * qtd_dimensoes * sizeof(double));

  cudaMalloc((void**)&d_qtd_por_cluster,
             qtd_clusters * sizeof(int));

  cudaMalloc((void**)&d_mudou, sizeof(int));

  // transfere os dados antes da normalização.
  cudaMemcpy(d_dados, dados_originais,
             (size_t)qtd_pontos * qtd_dimensoes * sizeof(double),
             cudaMemcpyHostToDevice);

  // normalização paralela na GPU.
  if (normalizar) {

    int qtd_blocos =
        (qtd_dimensoes - 1) / THREADS_POR_BLOCO + 1;

    normalizar_colunas<<<qtd_blocos, THREADS_POR_BLOCO>>>(
        d_dados, qtd_pontos, qtd_dimensoes
    );
  }

  // montagem dos centroides na GPU.
  definir_centroides_iniciais(
      d_dados, d_centroides,
      qtd_pontos, qtd_dimensoes, qtd_clusters
  );

  // classificação inicial na GPU.
  d_rotulos = definir_particao_inicial(
      d_dados, d_centroides, d_qtd_por_cluster,
      qtd_pontos, qtd_dimensoes, qtd_clusters
  );

  // Mantém a condição de parada do código original.
  while (atualizar_particao(
      d_dados, d_centroides, d_rotulos,
      d_qtd_por_cluster, d_mudou,
      qtd_pontos, qtd_dimensoes, qtd_clusters
  ));

  // Aloca os rótulos finais na CPU.
  int *rotulos = (int*)malloc(qtd_pontos * sizeof(int));

  // Transfere os resultados finais da GPU para a CPU.
  if (rotulos) {
    cudaMemcpy(rotulos, d_rotulos,
               qtd_pontos * sizeof(int),
               cudaMemcpyDeviceToHost);
  }

  // Libera a memória da GPU.
  cudaFree(d_dados);
  cudaFree(d_centroides);
  cudaFree(d_qtd_por_cluster);
  cudaFree(d_rotulos);
  cudaFree(d_mudou);

  return rotulos;
}

// K-means CUDA com normalização.
int* kmeans_cuda(const double* const dados_originais, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  return executar_kmeans_cuda(
      dados_originais, qtd_pontos,
      qtd_dimensoes, qtd_clusters, 1
  );
}

// K-means CUDA sem normalização.
int* kmeans_cuda_sem_normalizacao(const double* const dados, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  return executar_kmeans_cuda(
      dados, qtd_pontos,
      qtd_dimensoes, qtd_clusters, 0
  );
}