#include <assert.h>
#include <cuda_runtime.h>
#include <nvrtc_helper.h>
#include <stdint.h>
#include <stdio.h>
#include <helper_functions.h>

#define NUM_BLOCKS 64
#define NUM_THREADS 256

// nvcc -x cu -I ./include clockNvrtc.cpp -o clockNvrtc -lnvrtc -lcuda

int main(int argc, char **argv)
{
    printf("Start\n");
    typedef long clock_t;

    // Initialize input and output arrays
    clock_t timer[NUM_BLOCKS * 2];
    float input[NUM_THREADS * 2];
    for (int i = 0; i < NUM_THREADS * 2; i++) { input[i] = (float)i; } // Fill with dummy data

    char *cubin, *kernel_file;
    size_t cubinSize;

    // Load the kernel file and compile it to CUBIN using NVRTC
    kernel_file = sdkFindFilePath("clockKernel.cu", argv[0]);
    compileFileToCUBIN(kernel_file, argc, argv, &cubin, &cubinSize, 0);
    CUmodule module = loadCUBIN(cubin, argc, argv);
    
    // Get the kernel function address from the module
    CUfunction kernel_addr;
    checkCudaErrors(cuModuleGetFunction(&kernel_addr, module, "timededuction"));

    // Build shape of the grid and block for kernel launch
    dim3 cudaBlockSize(NUM_THREADS, 1, 1);
    dim3 cudaGridSize(NUM_BLOCKS, 1, 1);

    // Allocate device memory for input, output, and timer arrays and load input data to device (GPU)
    CUdeviceptr dinput, doutput, dtimer;
    checkCudaErrors(cuMemAlloc(&dinput, sizeof(float) * NUM_THREADS * 2));
    checkCudaErrors(cuMemAlloc(&doutput, sizeof(float) * NUM_BLOCKS));
    checkCudaErrors(cuMemAlloc(&dtimer, sizeof(clock_t) * NUM_BLOCKS * 2));
    checkCudaErrors(cuMemcpyHtoD(dinput, input, sizeof(float) * NUM_THREADS * 2)); // what is cu memcpy htod

    // Launch the kernel and synchronize the context, then copy the timer data back to host (CPU)
    void *arr[] = {(void *)&dinput, (void *)&doutput, (void *)&dtimer};
    checkCudaErrors(cuLaunchKernel(
        kernel_addr,
        cudaGridSize.x,
        cudaGridSize.y,
        cudaGridSize.z,
        cudaBlockSize.x,
        cudaBlockSize.y,
        cudaBlockSize.z,
        sizeof(float) * 2 * NUM_THREADS,
        0,
        &arr[0],
        0
    ));
    checkCudaErrors(cuCtxSynchronize()); // Wait for kernel to finish
    checkCudaErrors(cuMemcpyDtoH(timer, dtimer, sizeof(clock_t) * NUM_BLOCKS * 2));

    // Free device memory
    checkCudaErrors(cuMemFree(dinput));
    checkCudaErrors(cuMemFree(doutput));
    checkCudaErrors(cuMemFree(dtimer));

    // Compute average clocks per block and print results
    long double avgTimePassed = 0;
    for (int i = 0; i < NUM_BLOCKS; i++)
    { 
        avgTimePassed += (long double)(timer[i + NUM_BLOCKS] - timer[i]);
    }
    avgTimePassed = avgTimePassed / NUM_BLOCKS;
    printf("Average clocks per block = %Lf\n", avgTimePassed);
    printf("End\n");
    return EXIT_SUCCESS;
}