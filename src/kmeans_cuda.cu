#include <cuda_runtime.h>
#include <stdio.h>

// compatibilidade entre NVCC e GCC.
extern "C" int* kmeans_cuda(const double*, int, int, int);
extern "C" int* kmeans_cuda_sem_normalizacao(const double*, int, int, int);

#include "kmeans.h"

// quantidade de threads por bloco.
#define THREADS_POR_BLOCO 256

static int existe_gpu(void){
  int qtd_dispositivos = 0;
  return cudaGetDeviceCount(&qtd_dispositivos) == cudaSuccess && qtd_dispositivos > 0;
}

// Calcula a distância euclidiana ao quadrado entre dois pontos.
// __host__ e __device__ permitem executar
// esta função tanto na CPU quanto na GPU.
__host__ __device__ static double get_distancia_euclidiana_quadrada(const double *ponto_a, const double *ponto_b, int qtd_dimensoes){
  double diferenca, soma = 0.0;

  for (; qtd_dimensoes > 0; --qtd_dimensoes) {
    diferenca = *ponto_a - *ponto_b;
    soma += diferenca * diferenca;
    ++ponto_a;
    ++ponto_b;
  }

  return soma;
}

// Normaliza os dados (matriz qtd_pontos x qtd_dimensoes):
// (valor - média) / desvio padrão, coluna por coluna.
// Mantida a implementação original sequencial.
static void normalizar_colunas(double* const dados, const int qtd_pontos, const int qtd_dimensoes){
  const double* const fim = dados + qtd_pontos * qtd_dimensoes;
  int j;

  // Processa cada coluna independentemente.
  for (j = 0; j < qtd_dimensoes; ++j) {
    double valor, desvio_padrao, media = 0.0, media_dos_quadrados = 0.0, *ponteiro;

    // Acumula os valores da coluna e seus quadrados.
    for (ponteiro = dados + j; ponteiro < fim; ponteiro += qtd_dimensoes) {
      valor = *ponteiro;
      media += valor;
      media_dos_quadrados += valor * valor;
    }

    // Calcula a média e a média dos quadrados da coluna.
    media_dos_quadrados /= qtd_pontos;
    media /= qtd_pontos;

    // Calcula o inverso do desvio padrão.
    desvio_padrao = fabs(media_dos_quadrados - media * media);
    if (desvio_padrao == 0.0) desvio_padrao = 1.0;
    desvio_padrao = 1.0 / sqrt(desvio_padrao);

    // Centraliza os valores pela média e os escala pelo desvio padrão.
    for (ponteiro = dados + j; ponteiro < fim; ponteiro += qtd_dimensoes) {
      *ponteiro = (*ponteiro - media) * desvio_padrao;
    }
  }
}

// Verifica se 'valor' aparece entre os 'tamanho'
// primeiros elementos de 'lista'.
static char contem_valor(const int *lista, const int valor, int tamanho){
  for (; tamanho > 0; --tamanho) {
    if (*lista == valor) return 1;
    ++lista;
  }

  return 0;
}

// Escolhe os k centros iniciais sorteando k pontos distintos.
// Mantida a implementação original sequencial.
static void definir_centroides_iniciais(const double* const dados, double* const centroides, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){
  int *indices_sorteados = (int*)malloc(qtd_clusters * sizeof(int));

  int i;

  for (i = 0; i < qtd_clusters; ++i) {
    int sorteado = rand() % qtd_pontos;

    while (contem_valor(indices_sorteados, sorteado, i)) {
      sorteado = rand() % qtd_pontos;
    }

    indices_sorteados[i] = sorteado;

    memcpy(centroides + i * qtd_dimensoes, dados + sorteado * qtd_dimensoes, qtd_dimensoes * sizeof(double));
  }

  free(indices_sorteados);
}

// Determina a qual cluster o ponto pertence.
// __host__ e __device__ permitem executar
// esta função tanto na CPU quanto na GPU.
__host__ __device__ static int get_cluster_mais_proximo(const double* const ponto, const double* const centroides, const int qtd_dimensoes, int qtd_clusters){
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

// Determina a partição inicial e o número de elementos em cada cluster.
// Mantida sequencial na CPU, pois é executada apenas uma vez.
static int* definir_particao_inicial(const double* const dados, const double* const centroides, int* const qtd_por_cluster, int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){
  int *rotulos = (int*)malloc(qtd_pontos * sizeof(int));

  if (!rotulos) return NULL;

  memset(qtd_por_cluster, 0, qtd_clusters * sizeof(int));

  int i;

  for (i = 0; i < qtd_pontos; ++i) {
    const int cluster = get_cluster_mais_proximo(dados + i * qtd_dimensoes, centroides, qtd_dimensoes, qtd_clusters);

    rotulos[i] = cluster;

    ++qtd_por_cluster[cluster];
  }

  return rotulos;
}

// kernel responsável por somar os pontos
// de cada cluster. Cada thread processa um ponto.
__global__ void somar_centroides_kernel(const double* const dados, double* const centroides, const int* const rotulos, const int qtd_pontos, const int qtd_dimensoes){

  // substitui o laço externo pelo índice da thread.
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  // evita acessar pontos inexistentes.
  if (i < qtd_pontos) {
    double* const centroide_do_cluster = centroides + rotulos[i] * qtd_dimensoes;

    const double* const ponto = dados + i * qtd_dimensoes;

    int j;

    for (j = 0; j < qtd_dimensoes; ++j) {

      // utiliza atomicAdd para evitar condições
      // de corrida quando várias threads somam valores
      // ao mesmo centroide simultaneamente.
      atomicAdd(&centroide_do_cluster[j], ponto[j]);
    }
  }
}

// kernel responsável por calcular a média
// dos centroides. Cada thread processa um cluster.
__global__ void calcular_media_centroides_kernel(double* const centroides, const int* const qtd_por_cluster, const int qtd_dimensoes, const int qtd_clusters){

  // substitui o laço externo pelo índice da thread.
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < qtd_clusters) {
    const double tamanho_do_cluster = qtd_por_cluster[i];

    double* const centroide = centroides + i * qtd_dimensoes;

    int j;

    // Não necessita de operações atômicas, pois cada thread
    // trabalha em um centroide diferente.
    for (j = 0; j < qtd_dimensoes; ++j) {
      centroide[j] /= tamanho_do_cluster;
    }
  }
}

// kernel responsável por reatribuir os pontos.
// Cada thread determina o novo cluster de um ponto.
__global__ void reatribuir_pontos_kernel(const double* const dados, const double* const centroides, int* const rotulos, int* const qtd_por_cluster, int* const mudou, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  // substitui o laço externo pelo índice da thread.
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < qtd_pontos) {
    const int novo_cluster = get_cluster_mais_proximo(dados + i * qtd_dimensoes, centroides, qtd_dimensoes, qtd_clusters);

    // atomicExch evita condições de corrida
    // quando várias threads tentam alterar a variável mudou.
    if (rotulos[i] != novo_cluster) {
      atomicExch(mudou, 1);
    }

    // Não necessita de operação atômica, pois cada thread
    // altera apenas o rótulo do seu próprio ponto.
    rotulos[i] = novo_cluster;

    // atomicAdd evita condições de corrida
    // quando vários pontos são atribuídos ao mesmo cluster.
    atomicAdd(&qtd_por_cluster[novo_cluster], 1);
  }
}

// Executa uma iteração do k-means: recalcula os centroides
// e reatribui os pontos.
// Retorna 1 se algum ponto mudou de cluster e 0 caso contrário.

// os três laços sequenciais foram substituídos
// por chamadas de kernels paralelos.
static char atualizar_particao(const double* const dados, double* const centroides, int* const rotulos, int* const qtd_por_cluster, int* const d_mudou, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  // calcula a quantidade de blocos necessários
  // para processar todos os pontos e clusters.
  int qtd_blocos_pontos = (qtd_pontos - 1) / THREADS_POR_BLOCO + 1;

  int qtd_blocos_clusters = (qtd_clusters - 1) / THREADS_POR_BLOCO + 1;

  // substitui memset por cudaMemset
  // para zerar os centroides na memória da GPU.
  cudaMemset(centroides, 0, (size_t)qtd_clusters * qtd_dimensoes * sizeof(double));

  // soma os pontos de cada cluster
  // utilizando várias threads da GPU.
  somar_centroides_kernel<<<qtd_blocos_pontos, THREADS_POR_BLOCO>>>(
    dados, centroides, rotulos, qtd_pontos, qtd_dimensoes
  );

  // calcula a média dos centroides em paralelo.
  // Os kernels executam em ordem no mesmo stream, garantindo
  // que a soma termine antes do cálculo da média.
  calcular_media_centroides_kernel<<<qtd_blocos_clusters, THREADS_POR_BLOCO>>>(
    centroides, qtd_por_cluster, qtd_dimensoes, qtd_clusters
  );

  // zera a contagem dos clusters na GPU.
  cudaMemset(qtd_por_cluster, 0, qtd_clusters * sizeof(int));

  char mudou = 0;

  // zera a variável mudou na GPU.
  // Na GPU utiliza-se int para permitir a operação atomicExch.
  cudaMemset(d_mudou, 0, sizeof(int));

  // reatribui os pontos aos centroides
  // mais próximos utilizando várias threads da GPU.
  reatribuir_pontos_kernel<<<qtd_blocos_pontos, THREADS_POR_BLOCO>>>(
    dados, centroides, rotulos, qtd_por_cluster, d_mudou,
    qtd_pontos, qtd_dimensoes, qtd_clusters
  );

  // copia o resultado da variável mudou
  // da GPU para a CPU e aguarda os kernels anteriores.
  int mudou_gpu = 0;

  cudaMemcpy(&mudou_gpu, d_mudou, sizeof(int), cudaMemcpyDeviceToHost);

  mudou = mudou_gpu;

  return mudou;
}

// K-means CUDA com normalização.
// Retorna os rótulos (quem chama dá free).
int* kmeans_cuda(const double* const dados_originais, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  if (!existe_gpu()) {
  fprintf(stderr, "Nenhuma GPU NVIDIA encontrada.\n");
  return NULL;
}

  double *dados = (double*)malloc((size_t)qtd_pontos * qtd_dimensoes * sizeof(double));

  if (!dados) return NULL;

  memcpy(dados, dados_originais, (size_t)qtd_pontos * qtd_dimensoes * sizeof(double));

  // A normalização permanece sequencial na CPU.
  normalizar_colunas(dados, qtd_pontos, qtd_dimensoes);

  // reutiliza a função sem normalização
  // para evitar duplicação das operações de memória da GPU.
  int *rotulos = kmeans_cuda_sem_normalizacao(dados, qtd_pontos, qtd_dimensoes, qtd_clusters);

  free(dados);

  return rotulos;
}

// Executa o k-means CUDA sem normalizar os dados.
int* kmeans_cuda_sem_normalizacao(const double* const dados, const int qtd_pontos, const int qtd_dimensoes, const int qtd_clusters){

  if (!existe_gpu()) {
  fprintf(stderr, "Nenhuma GPU NVIDIA encontrada.\n");
  return NULL;
}

  double *centroides = (double*)malloc((size_t)qtd_clusters * qtd_dimensoes * sizeof(double));

  if (!centroides) return NULL;

  // Sorteia os centroides iniciais sequencialmente na CPU.
  definir_centroides_iniciais(dados, centroides, qtd_pontos, qtd_dimensoes, qtd_clusters);

  int *qtd_por_cluster = (int*)malloc(qtd_clusters * sizeof(int));

  if (!qtd_por_cluster) {
    free(centroides);
    return NULL;
  }

  // Define a partição inicial sequencialmente na CPU.
  int *rotulos = definir_particao_inicial(dados, centroides, qtd_por_cluster, qtd_pontos, qtd_dimensoes, qtd_clusters);

  if (!rotulos) {
    free(centroides);
    free(qtd_por_cluster);
    return NULL;
  }

  // declaração dos ponteiros
  // para a memória da GPU.
  double *d_dados;
  double *d_centroides;
  int *d_qtd_por_cluster;
  int *d_rotulos;
  int *d_mudou;

  // alocação de memória na GPU.
  cudaMalloc((void**)&d_dados, (size_t)qtd_pontos * qtd_dimensoes * sizeof(double));

  cudaMalloc((void**)&d_centroides, (size_t)qtd_clusters * qtd_dimensoes * sizeof(double));

  cudaMalloc((void**)&d_qtd_por_cluster, qtd_clusters * sizeof(int));

  cudaMalloc((void**)&d_rotulos, qtd_pontos * sizeof(int));

  cudaMalloc((void**)&d_mudou, sizeof(int));

  // transferência dos dados da CPU para a GPU.
  cudaMemcpy(d_dados, dados, (size_t)qtd_pontos * qtd_dimensoes * sizeof(double), cudaMemcpyHostToDevice);

  // transferência dos centroides iniciais.
  cudaMemcpy(d_centroides, centroides, (size_t)qtd_clusters * qtd_dimensoes * sizeof(double), cudaMemcpyHostToDevice);

  // transfere os rótulos iniciais
  // calculados sequencialmente na CPU.
  cudaMemcpy(d_rotulos, rotulos, qtd_pontos * sizeof(int), cudaMemcpyHostToDevice);

  // transfere a quantidade inicial
  // de pontos de cada cluster.
  cudaMemcpy(d_qtd_por_cluster, qtd_por_cluster, qtd_clusters * sizeof(int), cudaMemcpyHostToDevice);

  // executa as iterações utilizando a GPU.
  // A condição de parada permanece igual ao código original.
  while (atualizar_particao(d_dados, d_centroides, d_rotulos, d_qtd_por_cluster, d_mudou, qtd_pontos, qtd_dimensoes, qtd_clusters));

  // transfere os rótulos finais da GPU para a CPU.
  cudaMemcpy(rotulos, d_rotulos, qtd_pontos * sizeof(int), cudaMemcpyDeviceToHost);

  // libera a memória alocada na GPU.
  cudaFree(d_dados);
  cudaFree(d_centroides);
  cudaFree(d_qtd_por_cluster);
  cudaFree(d_rotulos);
  cudaFree(d_mudou);

  // Libera a memória alocada na CPU.
  free(centroides);
  free(qtd_por_cluster);

  return rotulos;
}