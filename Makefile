TARGET       = k-means-paralelo-C

SRCDIR       = src
OBJDIR       = obj
BINDIR       = bin

# Mantido -O2 (os tempos medidos foram feitos com -O2).
CFLAGS       = -Wall -std=c99 -O2 -fopenmp -I./$(SRCDIR)

LDFLAGS      = -lm -fopenmp

C_SOURCES    = $(wildcard $(SRCDIR)/*.c)

C_OBJECTS    = $(C_SOURCES:$(SRCDIR)/%.c=$(OBJDIR)/%.o)

# --- CUDA (make cuda) ------------------------------------------------------
# Usa src/kmeans_cuda.cu (GPU) no lugar de src/kmeans_cuda.c (copia em C, sem GPU).
# -arch=sm_75 e para a Tesla T4 do Colab; --fmad=false mantem os resultados da GPU
# iguais aos da CPU. Em outra GPU, ajustar o -arch.
NVCC         = nvcc
NVCCFLAGS    = -O2 -arch=sm_75 --fmad=false -I./$(SRCDIR)
CU_SOURCES   = $(wildcard $(SRCDIR)/*.cu)
CU_OBJECTS   = $(CU_SOURCES:$(SRCDIR)/%.cu=$(OBJDIR)/%_cu.o)
C_OBJECTS_CUDA = $(filter-out $(OBJDIR)/kmeans_cuda.o,$(C_OBJECTS))

# Executa as regras em ordem (necessario porque "remove" apaga bin/ e obj/).
.NOTPARALLEL:

.PHONY: all cuda windows build_win clean remove

all: remove $(BINDIR)/$(TARGET) clean

$(BINDIR)/$(TARGET): $(C_OBJECTS) | $(BINDIR)
	$(CC) $(C_OBJECTS) $(LDFLAGS) -o $@

windows: remove build_win clean

build_win: $(C_OBJECTS) | $(BINDIR)
	$(CC) $(C_OBJECTS) $(LDFLAGS) -o $(BINDIR)/$(TARGET).exe

$(C_OBJECTS): $(OBJDIR)/%.o : $(SRCDIR)/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR):
	mkdir -p $@

$(BINDIR):
	mkdir -p $@

clean:
	rm -rf $(OBJDIR)

remove:
	rm -rf $(OBJDIR) $(BINDIR)

cuda: remove $(BINDIR)/$(TARGET)-cuda clean

$(BINDIR)/$(TARGET)-cuda: $(C_OBJECTS_CUDA) $(CU_OBJECTS) | $(BINDIR)
	$(NVCC) $(C_OBJECTS_CUDA) $(CU_OBJECTS) -Xcompiler=-fopenmp -lm -o $@

$(CU_OBJECTS): $(OBJDIR)/%_cu.o : $(SRCDIR)/%.cu | $(OBJDIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@