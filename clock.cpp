#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_functions.h>

// Compute a parrallel reduction and evaluate the time it takes to do that for each block
__global__ static void timedReduction(const float *input, float *output, clock_t *timer)
{
    // Define the thread and block id, create a clock and assign to that block id
    //extern __shared__ float shared[2 * blockDim.x];
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    if (tid == 0) { timer[bid] = clock(); }

    // Copy input
    shared[tid] = input[tid];
    shared[tid + blockDim.x] = input[tid + blockDim.x];

    // Perform reduction to find min
    for (int d = blockDim.x; d > 0; d /= 2)
    {
        __syncthreads();
        if (tid < d)
        {
            float f0 = shared[tid];
            float f1 = shared[tid + d];
            if (f1 < f0) { shared[tid] = f1; }
        }
    }

    // Write result
    if (tid == 0) { output[bid] = shared[0]; }
    __syncthreads();
    if (tid == 0) { timer[bid + gridDim.x] = clock(); }
}

#define NUM_BLOCKS 100000
#define NUM_THREADS 256

int main(int argc, char **argv)
{
    printf("CUDA Clock Samples\n");

    // Pick best cuda device
    int dev = findCudaDevice(argc, (const char **)argv);
    int khz = 0;
    cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev);
    printf("CUDA Device Clock Rate: %d kHz\n", khz);

    // Initialize input and output arrays
    float *dinput = NULL;
    float *doutput = NULL;
    clock_t *dtimer = NULL;
    clock_t timer[NUM_BLOCKS * 2];
    float input[NUM_THREADS * 2];

    for (int i = 0; i < NUM_THREADS * 2; i++) { input[i] = (float)i; }

    // Allocate memory on the device for input, output and timer
    checkCudaErrors(cudaMalloc((void **)&dinput, sizeof(float) * NUM_THREADS * 2));
    checkCudaErrors(cudaMalloc((void **)&doutput, sizeof(float) * NUM_BLOCKS));
    checkCudaErrors(cudaMalloc((void **)&dtimer, sizeof(clock_t) * NUM_BLOCKS * 2));

    // Copy input to device (from cpu to gpu), launch kernel, copy timer back to host (from gpu to cpu) and compute average clocks per block
    checkCudaErrors(cudaMemcpy(dinput, input, sizeof(float) * NUM_THREADS * 2, cudaMemcpyHostToDevice));
    timedReduction<<<NUM_BLOCKS, NUM_THREADS, sizeof(float) * NUM_THREADS * 2>>>(dinput, doutput, dtimer);
    checkCudaErrors(cudaMemcpy(timer, dtimer, sizeof(clock_t) * NUM_BLOCKS * 2, cudaMemcpyDeviceToHost));

    // Free device memory
    checkCudaErrors(cudaFree(dinput));
    checkCudaErrors(cudaFree(doutput));
    checkCudaErrors(cudaFree(dtimer));

    // Compute average clocks per block
    long double avgElapsedClocks = 0;
    for (int i = 0; i < NUM_BLOCKS; i++) { avgElapsedClocks += (long double)(timer[i + NUM_BLOCKS] - timer[i]); }
    avgElapsedClocks = avgElapsedClocks / NUM_BLOCKS;
    printf("Average clocks/block = %Lf\n", avgElapsedClocks);
    printf("Ms per block = %Lf\n", avgElapsedClocks / (long double)khz);
    return EXIT_SUCCESS;
}