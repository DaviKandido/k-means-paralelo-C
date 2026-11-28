# K-Means Paralelo em C

Implementação do algoritmo K-Means em C (C99), com seis versões para execução e comparação: sequencial, OpenMP e CUDA, com e sem normalização dos dados.

## Implementações

| Método | Normalização |
|---|---|
| `sequencial` | Sim |
| `openmp` | Sim |
| `cuda` | Sim |
| `sequen_s_nor.` | Não |
| `openmp_s_nor.` | Não |
| `cuda_s_nor.` | Não |

## Algoritmo

O K-Means agrupa `n` pontos com `m` atributos em `k` clusters.

1. Normalização dos dados (nas versões com normalização).
2. Sorteio de `k` pontos distintos para os centroides iniciais.
3. Atribuição de cada ponto ao centroide mais próximo.
4. Recalculo dos centroides com base na média dos pontos de cada cluster.
5. Repetição das etapas de atribuição e atualização até a estabilização dos clusters.

A distância utilizada é a euclidiana ao quadrado.

## Estrutura do projeto

| Arquivo | Descrição |
|---|---|
| `src/main.c` | Entrada de dados, seleção dos métodos, execução e comparação |
| `src/kmeans.h` | Declaração das seis implementações |
| `src/kmeans_sequencial.c` | Implementações sequenciais |
| `src/kmeans_openMP.c` | Implementações com OpenMP |
| `src/kmeans_cuda.c` | Implementações com CUDA |
| `src/help.c` / `help.h` | Leitura de dados, gravação e cálculo de precisão |
| `datasets/` | Bases de dados e rótulos de referência |
| `Makefile` | Compilação do projeto |

## Compilação

No Linux, execute na raiz do projeto:

```bash
make
```

No Windows, com um compilador compatível com OpenMP:

```bash
make windows
```

Executável gerado:

- Linux: `bin/k-means-paralelo-C`
- Windows: `bin/k-means-paralelo-C.exe`

## Execução

Inicie o programa sem argumentos:

```bash
./bin/k-means-paralelo-C
```

O programa apresenta perguntas interativas para configurar os testes.

### 1. Escolha da base de teste

Na primeira pergunta:

- Digite `s` para utilizar a base de teste rápida, preenchendo automaticamente os parâmetros.
- Pressione `ENTER` para informar os dados manualmente.

**Base de teste rápida:**

| Parâmetro | Valor |
|---|---|
| Base | `letter_recognition` |
| Arquivo | `datasets/letter_recognition/data.txt` |
| Rótulos de referência | `datasets/letter_recognition/res.txt` |
| Pontos (`n`) | 20000 |
| Atributos (`m`) | 16 |
| Clusters (`k`) | 26 |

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
|---|---|
| `1` | Sequencial |
| `2` | OpenMP |
| `3` | CUDA |
| `4` | Todos os seis métodos |

Na opção `4`, as seis implementações são executadas utilizando a mesma semente para garantir os mesmos centroides iniciais.

### 4. Configurações adicionais

**Threads OpenMP:** informe a quantidade de threads desejada ou pressione `ENTER` para utilizar o padrão (Quantidade de processadores disponíveis para a execução).

**Semente aleatória:** informe um número para reproduzir o sorteio dos centroides iniciais. Pressione `ENTER` para utilizar uma semente baseada no horário atual.

## Comparação dos resultados

Ao finalizar a execução, o programa apresenta uma tabela com:

| Métrica | Descrição |
|---|---|
| Método | Implementação executada |
| Tempo (s) | Tempo de execução em segundos |
| Speedup | Tempo sequencial com normalização dividido pelo tempo do método |
| Precisão | Comparação com os rótulos de referência, quando informados |
| Rótulos diferentes | Quantidade de rótulos diferentes em relação à versão sequencial com normalização |

A comparação dos rótulos utiliza a implementação sequencial com normalização como referência.

## Gravação dos resultados

Se um arquivo de saída for informado:

- Na execução individual, o resultado é gravado no arquivo especificado.
- Na execução de todos os métodos, o nome do método é acrescentado ao arquivo.

Exemplo:

```text
resultado.txt.sequencial
resultado.txt.openmp
resultado.txt.cuda
resultado.txt.cuda_s_nor.
resultado.txt.openmp_s_nor.
resultado.txt.sequen_s_nor.
```

Quando os rótulos de referência são informados (arquivo com os rótulos corretos é informado), o arquivo também registra a precisão calculada.

## Formato dos arquivos

- `data.txt`: contém os pontos, com `m` valores numéricos por linha.
- `res.txt`: contém os rótulos de referência, um inteiro por ponto.

Os caminhos dos arquivos devem ser informados em relação à raiz do projeto 
(Exemplo: `datasets/letter_recognition/data.txt`).