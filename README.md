# K-Means Paralelo em C

Implementação do algoritmo K-Means em C (C99), com seis versões para execução e comparação: sequencial, OpenMP (CPU multicore) e CUDA (GPU), com e sem normalização dos dados.

## Implementações

| Método | Execução | Normalização |
|---|---|---|
| `sequencial` | CPU, 1 thread | Sim |
| `openmp` | CPU, várias threads | Sim |
| `cuda` | GPU NVIDIA | Sim |
| `sequen_s_nor.` | CPU, 1 thread | Não |
| `openmp_s_nor.` | CPU, várias threads | Não |
| `cuda_s_nor.` | GPU NVIDIA | Não |

## Algoritmo

O K-Means agrupa `n` pontos com `m` atributos em `k` clusters.

1. Normalização dos dados (nas versões com normalização).
2. Sorteio de `k` pontos distintos para os centroides iniciais.
3. Atribuição de cada ponto ao centroide mais próximo.
4. Recálculo dos centroides com base na média dos pontos de cada cluster.
5. Repetição das etapas de atribuição e atualização até a estabilização dos clusters.

A distância utilizada é a euclidiana ao quadrado.

## Paralelização

As mudanças estão comentadas no código-fonte.

**OpenMP (`src/kmeans_openMP.c`):** utiliza `#pragma omp simd` no cálculo da distância euclidiana e na normalização, além de `#pragma omp for` com reduções (`reduction(+:...)` e `reduction(|:mudou)`) na normalização, na partição inicial, na soma dos centroides e na reatribuição dos pontos.

**CUDA (`src/kmeans_cuda.cu`):** kernels com 256 threads por bloco para normalização (`normalizar_colunas`), montagem dos centroides iniciais (`copiar_centroides_kernel`), partição inicial (`definir_particao_inicial_kernel`), soma dos centroides (`somar_centroides_kernel`), cálculo das médias (`calcular_media_centroides_kernel`) e reatribuição dos pontos (`reatribuir_pontos_kernel`). O sorteio dos índices iniciais permanece sequencial na CPU para manter os mesmos centros iniciais.

## Estrutura do projeto

| Arquivo | Descrição |
|---|---|
| `src/main.c` | Entrada de dados, seleção dos métodos, execução e comparação |
| `src/kmeans.h` | Declaração das seis implementações |
| `src/kmeans_sequencial.c` | Implementações sequenciais |
| `src/kmeans_openMP.c` | Implementações com OpenMP |
| `src/kmeans_cuda.cu` | Implementações com CUDA (GPU) |
| `src/kmeans_cuda.c` | Versão sequencial em C usada no `make` padrão quando não há GPU NVIDIA |
| `src/help.c` / `help.h` | Leitura de dados, gravação e cálculo de precisão |
| `datasets/` | Bases de dados e rótulos de referência |
| `Makefile` | Compilação do projeto |

## Compilação

No Linux, execute na raiz do projeto:

```bash
make
```
Compila com `gcc -O2 -std=c99 -fopenmp`. Nesta versão, os métodos `cuda` usam `kmeans_cuda.c` e rodam apenas na CPU (para máquinas sem GPU NVIDIA).

Para usar a GPU (requer CUDA Toolkit e `nvcc`):

```bash
make cuda
```

Compila `kmeans_cuda.cu` com `nvcc -O2 -arch=sm_75 --fmad=false`. O `sm_75` corresponde à Tesla T4 (Google Colab); em outra GPU, ajuste o `-arch` no `Makefile`. O `--fmad=false` mantém o resultado da GPU igual ao da CPU.

No Windows, com um compilador compatível com OpenMP:

```bash
make windows
```

Executável gerado:

- Linux: `bin/k-means-paralelo-C`
- Linux, com GPU (`make cuda`): `bin/k-means-paralelo-C-cuda`
- Windows: `bin/k-means-paralelo-C.exe`

## Execução

Inicie o programa:

```bash
./bin/k-means-paralelo-C
```

ou para `make cuda`:

```bash
./bin/k-means-paralelo-C-cuda
```

O programa apresenta perguntas interativas para configurar os testes.

### 1. Escolha da base de teste

Na primeira pergunta:

- Digite `s` para utilizar a base de teste rápida, preenchendo automaticamente os parâmetros.
- Pressione `ENTER` para informar os dados manualmente.

**Base de teste rápida:**

| Parâmetro | Valor |
| --- | --- |
| Base | `mnist` |
| Arquivo | `datasets/mnist/data.txt` |
| Rótulos de referência | `datasets/mnist/res.txt` |
| Pontos (`n`) | 70000 |
| Atributos (`m`) | 784 |
| Clusters (`k`) | 10 |

### 2. Configuração manual

Caso pressione `ENTER`, informe:

1. Caminho do arquivo de dados.
2. Quantidade de pontos (`n`).
3. Quantidade de atributos (`m`).
4. Quantidade de clusters (`k`).
5. Arquivo com os rótulos corretos (opcional: pressione `ENTER` para pular).
6. Arquivo para salvar os resultados (opcional: pressione `ENTER` para não gravar).

### 3. Escolha do método

| Opção | Execução |
| --- | --- |
| `1` | Sequencial |
| `2` | Sequencial sem normalização |
| `3` | OpenMP |
| `4` | OpenMP sem normalização |
| `5` | CUDA |
| `6` | CUDA sem normalização |
| `7` | Todos os seis métodos |
| `8` | Todos os métodos exceto os de CUDA |

Nas opções `7` e `8`, os métodos são executados utilizando a mesma semente para garantir os mesmos centroides iniciais.

### 4. Configurações adicionais

**Threads OpenMP:** informe a quantidade de threads desejada ou pressione `ENTER` para utilizar o padrão (quantidade de processadores disponíveis para a execução).

**Semente aleatória:** informe um número para reproduzir o sorteio dos centroides iniciais. Pressione `ENTER` para utilizar uma semente baseada no horário atual.

## Comparação dos resultados

Ao finalizar a execução, o programa apresenta uma tabela com:

| Métrica | Descrição |
| --- | --- |
| Método | Implementação executada |
| Tempo (s) | Tempo de execução em segundos |
| Speedup | Tempo sequencial com normalização dividido pelo tempo do método |
| Precisão | Comparação com os rótulos de referência, quando informados |
| Rótulos diferentes | Quantidade de rótulos diferentes em relação à versão sequencial com normalização |

A comparação dos rótulos utiliza a implementação sequencial com normalização como referência.

## Gravação dos resultados

Se um arquivo de saída for informado:

- Na execução individual, o resultado é gravado no arquivo especificado.
- Na execução de vários métodos (opções `7` e `8`), o nome do método é acrescentado ao arquivo.

Exemplo:

resultado.txt.sequencial
resultado.txt.sequen_s_nor.
resultado.txt.openmp
resultado.txt.openmp_s_nor.
resultado.txt.cuda
resultado.txt.cuda_s_nor.

Quando os rótulos de referência são informados, o arquivo também registra a precisão calculada.

## Formato dos arquivos

- `data.txt`: contém os pontos, com `m` valores numéricos por linha.
- `res.txt`: contém os rótulos de referência, um inteiro por ponto.

Os caminhos dos arquivos devem ser informados em relação à raiz do projeto
(Exemplo: `datasets/mnist/data.txt`).

> **Observação sobre a base MNIST:** o arquivo `data.txt` da base MNIST ultrapassa 100 MB e não pôde ser enviado ao GitHub. Por isso, a base está compactada em `.zip`. Antes de executar com a base MNIST, descompacte o arquivo em `datasets/mnist/` e deixe `data.txt` e `res.txt` diretamente na raiz dessa pasta, ficando assim:
> * `datasets/mnist/data.txt`
> * `datasets/mnist/res.txt`

## Resultados

**Base dos testes:** MNIST (dados reais), `n = 70000`, `m = 784`, `k = 10`, semente `7`. Os tempos completos estão em `Tempos_PC_Seq_openMP.txt` e `Tempos_Colab_Seq_Cuda.txt`.

**Ambientes:**

|  | PC | Google Colab |
| --- | --- | --- |
| CPU | AMD Ryzen 7 5700U (8 núcleos / 16 threads) | 2 vCPUs |
| Memória | 32 GiB | — |
| GPU | Radeon integrada (sem NVIDIA) | NVIDIA Tesla T4 (15 GB) |
| Sistema | Zorin OS 18.1 Core | Colab (CUDA 13.0) |

### PC: sequencial e OpenMP (sequencial: ~89,1 s)

| Threads | Tempo (s) | Speedup |
| --- | --- | --- |
| 1 | 46,89 | 1,82 |
| 2 | 28,03 | 3,12 |
| 4 | 16,70 | 5,35 |
| 8 | 11,48 | 7,84 |
| 16 | 10,63 | 8,44 |
| 32 | 9,46 | 9,64 |
| 64 | 9,68 | 9,41 |

### Colab: sequencial, OpenMP e CUDA (sequencial: ~156,7 s)

| Método | Tempo (s) | Speedup |
| --- | --- | --- |
| OpenMP, 1 thread | 85,96 | 1,82 |
| OpenMP, 2 threads | 53,87 | 2,92 |
| OpenMP, 4 threads | 53,94 | 2,90 |
| OpenMP, 8 threads | 54,68 | 2,87 |
| CUDA | 13,37 a 13,54 | ~11,66 |

### Observações

- Mesmo com 1 thread, o OpenMP já atinge 1,82x de speedup no PC (46,89 s contra 85,20 s do sequencial naquela execução) graças à vetorização SIMD. O maior ganho vai até 8 threads (8 núcleos físicos, 7,84x), atingindo o pico de 9,64x (9,46 s) em 32 threads e estabilizando em 64 threads. O speedup fica abaixo do ideal por causa do hyper-threading (16 threads em 8 núcleos), da memória e de trechos sequenciais.
- No Colab o OpenMP já atinge 1,82x com 1 thread (SIMD) e sobe para 2,92x com 2 threads (53,87 s), estacionando aí porque a VM tem só 2 vCPUs.
- A CUDA com a Tesla T4 (~13,4 s) é cerca de 11,66x mais rápida que a versão sequencial (~156,7 s).
- Sequencial, OpenMP e CUDA geram os mesmos rótulos (0 diferenças). As versões sem normalização (`_s_nor.`) diferem das versões normalizadas em 54456 rótulos (semente 7), o que é esperado, pois usam dados diferentes.
- No PC, a coluna `cuda` roda sem GPU (cópia sequencial em C) e não representa desempenho de GPU.