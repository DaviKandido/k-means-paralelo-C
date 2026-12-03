==============================================================================
K-MEANS PARALELO EM C (sequencial, OpenMP e CUDA)
==============================================================================

1. SOBRE A APLICAÇÃO
--------------------
K-means é um algoritmo de agrupamento (clustering) não supervisionado: dado um
conjunto de n pontos com m atributos cada, ele os separa em k grupos (clusters)
de pontos parecidos entre si.

O algoritmo repete dois passos até convergir (Não há mais mudanças nos rótulos dos pontos ou atinge o limite de iterações):
  1) Atribuição: cada ponto é associado ao centroide mais próximo (distância
     euclidiana). É o passo mais custoso: n pontos x k centroides x m atributos.
  2) Atualização: cada centroide passa a ser a média dos pontos associados a ele.
     Para quando os rótulos deixam de mudar (ou ao atingir o limite de iterações).

Os centroides iniciais são sorteados com uma semente (seed) informada pelo
usuário, para que todas as versões partam do mesmo ponto e possam ser
comparadas.

Versões implementadas:
  - Sequencial : versão de referência, uma única thread na CPU.

  - OpenMP     : paraleliza o trabalho entre os núcleos da CPU (multicore).
                 O passo de atribuição é dividido entre as threads, pois cada
                 ponto pode ser processado de forma independente.

  - CUDA       : executa na GPU NVIDIA, com 3 kernels (256 threads por bloco):
                 reatribuir_pontos (1 thread por ponto), somar_centroides
                 (1 thread por ponto) e calcular_media_centroides (1 thread por
                 cluster). A normalização e o sorteio dos centroides iniciais
                 continuam sequenciais na CPU.

Também existem as variantes "sem normalização" (s_nor.) das três versões, que
usam os dados originais, sem normalizá-los antes do agrupamento.

As mudanças feitas para a paralelização estão comentadas no código-fonte.

Base de dados usada nos testes: MNIST (dados reais de imagens de dígitos)
  n = 70000 pontos, m = 784 atributos, k = 10 clusters
  Arquivo: datasets/mnist/data.txt

2. REQUISITOS
-------------
  - Compilador C com suporte a OpenMP (gcc) e make
  - Para CUDA: GPU NVIDIA e CUDA Toolkit (nvcc). No Colab, selecionar
    Ambiente de execução > Alterar tipo de ambiente > GPU (T4).

3. COMPILAÇÃO
-------------
Estrutura do projeto:
  Makefile
  src/        código-fonte (.c)
  datasets/   bases de dados (ex.: datasets/mnist/data.txt)

Na pasta raiz do projeto (onde está o Makefile):

  make            compila (CPU: sequencial e OpenMP) e gera bin/k-means-paralelo-C

  make cuda       compila com a GPU: usa src/kmeans_cuda.cu (nvcc) no lugar de
                  src/kmeans_cuda.c e gera bin/k-means-paralelo-C-cuda
                  
  make windows    gera bin/k-means-paralelo-C.exe (Windows, com MinGW)

"make" usa gcc -Wall -std=c99 -O2 -fopenmp ... -lm. Nessa versão a opção
"cuda" é a cópia em C (kmeans_cuda.c), que roda só na CPU (útil em máquinas sem
GPU NVIDIA).

"make cuda" usa nvcc -O2 -arch=sm_75 --fmad=false (sm_75 = Tesla T4 do Colab;
em outra GPU, ajustar o -arch no Makefile). O --fmad=false mantém o resultado
da GPU igual ao da CPU. No Google Colab, ative a GPU antes de compilar.
Equivalente manual (Colab, arquivos na mesma pasta):
  gcc -O2 -std=c11 -fopenmp -c main.c help.c kmeans_sequencial.c kmeans_openMP.c
  nvcc -O2 -arch=sm_75 --fmad=false -c kmeans_cuda.cu
  nvcc -Xcompiler=-fopenmp main.o help.o kmeans_sequencial.o kmeans_openMP.o \
       kmeans_cuda.o -lm -o kmeans


> Observação sobre a base MNIST: o arquivo `data.txt` da base MNIST ultrapassa 100 MB e não pôde ser enviado ao GitHub.
Por isso, a base está compactada em `.zip`. Antes de executar com a base MNIST, descompacte o arquivo em `datasets/mnist/`
e deixe `data.txt` e `res.txt` diretamente na raiz dessa pasta, ficando assim:

> - `datasets/mnist/data.txt`
> - `datasets/mnist/res.txt`

4. EXECUÇÃO
-----------
Execute a partir da pasta raiz do projeto (os caminhos dos dados são relativos
a ela):

  ./bin/k-means-paralelo-C

O programa é interativo e pergunta, nesta ordem:
  1) Usar a base de teste rápida (MNIST)? Digite s para pular os parâmetros,
     ou ENTER para informar os dados manualmente:
       - arquivo de dados, quantidade de pontos (n), de atributos (m) e de
         clusters (k)
       - arquivo com os rótulos corretos (opcional, para calcular a precisão)
       - arquivo para gravar o resultado (opcional)
  2) Método a executar:
       1) sequencial
       2) openmp
       3) cuda
       4) cuda sem normalização
       5) openmp sem normalização
       6) sequencial sem normalização
       7) todos (executa e compara todos)
  3) Número de threads do OpenMP (ENTER para o padrão)
  4) Semente do sorteio dos centroides (ENTER para aleatória; usamos 7)

Exemplo (MNIST, todos os métodos, 8 threads, semente 7):
  Usar a base de teste rápida? s
  Escolha: 7
  Número de threads do OpenMP: 8
  Semente: 7

A saída é uma tabela com: tempo (s), speedup em relação ao sequencial,
precisão e número de rótulos diferentes do sequencial.

5. RESULTADOS (resumo)
----------------------
Detalhes completos nos arquivos Tempos_PC_Seq_openMP.txt e
Tempos_Colab_Seq_Cuda.txt.

PC (AMD Ryzen 7 5700U, 8 núcleos / 16 threads, 32 GB, sem GPU NVIDIA):
  Sequencial ~89,1 s (média).
  OpenMP: 1 thread 1,82x (46,89 s) | 2 threads 3,12x (28,03 s) |
          4 threads 5,35x (16,70 s) | 8 threads 7,84x (11,48 s) |
          16 threads 8,44x (10,63 s) | 32 threads 9,64x (9,46 s).
          Acima de 32 threads não há ganho (64 threads: 9,41x / 9,68 s),
          pois o hardware já atingiu sua saturação.
  O OpenMP escala conforme o limite de hardware (já partindo de 1,82x com 1
  thread pela vetorização SIMD); o speedup fica abaixo do linear ideal por
  causa do hyper-threading (8 núcleos físicos / 16 threads), da memória e dos
  trechos sequenciais.

Google Colab (2 vCPUs, GPU Tesla T4):
  Sequencial ~156,7 s (média).
  OpenMP: 1 thread 1,82x (85,96 s) | 2 threads 2,92x (53,87 s);
          4 e 8 threads ficam em ~53,9 s a ~54,7 s (~2,90x), porque a VM só
          tem 2 vCPUs.
  CUDA: ~13,4 s, cerca de 11,66x mais rápido que o sequencial.

Conclusão: o OpenMP escala conforme os núcleos disponíveis (PC) e a GPU
entrega o maior ganho (~11,66x no Colab). Em todos os casos, sequencial, OpenMP e
CUDA geram os mesmos rótulos (0 diferenças), o que valida as versões paralelas.

Obs: No PC, a versão CUDA não dispoem de GPU NVIDIA e roda sem aceleração (~ sequencial)
por isso os testes de cuda foram feitos separadamente no colab.
