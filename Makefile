CC = g++
# CFLAGS = -O3 -march=native -ffast-math -funroll-loops -Wall -Wextra -std=c++17 -DACCELERATE
# LDFLAGS = -framework Accelerate

# Testing NEON implementation
# Accelerate and OpenMP
CFLAGS = -O3 -march=native -ffast-math -funroll-loops -Wall -Wextra -std=c++17 -DACCELERATE -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include
LDFLAGS = -framework Accelerate -L/opt/homebrew/opt/libomp/lib -lomp

TARGET = inference_engine
QUANTIZE = quantize
SRCS = main.cpp model.cpp tokenizer.cpp grammar_sampler.cpp
OBJS = $(SRCS:.cpp=.o)

all: $(TARGET) $(QUANTIZE)

$(TARGET): $(OBJS)
	$(CC) $(OBJS) -o $(TARGET) $(LDFLAGS)

$(QUANTIZE): quantize.cpp
	$(CC) $(CFLAGS) quantize.cpp -o $(QUANTIZE)

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET) $(QUANTIZE)

run: $(TARGET)
	./$(TARGET)
