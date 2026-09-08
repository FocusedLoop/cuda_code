#include <stdio.h>
#include <cuda_runtime.h>
#include <helper_cuda.h>

// nvcc -x cu -I ./include vectorAdd.cpp -o vectorAdd

// Compute the vector addition of A and B into C given the 3 vectors have the same number of elements numElements
__global__ void vectorAdd(const float *A, const float *B, float *C, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < numElements)
    {
        C[i] = A[i] + B[i] + 0.0f;
    }
}

int main(void)
{
    // Error code to check returns from cuda calls
    cudaError_t error = cudaSuccess;

    // Print the vector length to be used, and compute its size
    int numElements = 50000;
    size_t size = numElements * sizeof(float);
    printf("[Vector addition %d elements]\n", numElements);

    // Allocate the host input vectors A and B
    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    float *h_C = (float *)malloc(size);
    if (h_A == NULL || h_B == NULL || h_C == NULL)
    {
        fprintf(stderr, "Failed to allocate host vectors!\n");
        exit(EXIT_FAILURE);
    }

    // Initialize the host input vectors
    for (int i = 0; i < numElements; ++i)
    {
        h_A[i] = rand() / (float)RAND_MAX;
        h_B[i] = rand() / (float)RAND_MAX;
    }

    // Allocate the device input vectors A, B and C
    float *d_A = NULL;
    error = cudaMalloc((void **)&d_A, size);
    if (error != cudaSuccess)
    {
        fprintf(stderr, "Failed to allocate device vector A (error code %s)!\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }

    float *d_B = NULL;
    error = cudaMalloc((void **)&d_B, size);
    if (error != cudaSuccess)
    {
        fprintf(stderr, "Failed to allocate device vector B (error code %s)!\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }

    float *d_C = NULL;
    error = cudaMalloc((void **)&d_C, size);
    if (error != cudaSuccess)
    {
        fprintf(stderr, "Failed to allocate device vector C (error code %s)!\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }

    // Copy the host input vectors A and B in host memory to the device input vectors in device memory
    printf("Copy input data from the host memory to the CUDA device\n");
    error = cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        fprintf(stderr, "Failed to copy vector A from host to device (error code %s)!\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }

    error = cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        fprintf(stderr, "Failed to copy vector B from host to device (error code %s)!\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }

    // Launch the Vector Add Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock  - 1) / threadsPerBlock;
    printf("CUDA kernal launch with %d blocks of %d threads\n", blocksPerGrid, threadsPerBlock);
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, numElements);
    error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        fprintf(stderr, "Failed to launch vectorAdd kernel (error code %s)!\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }

    // Copy the device result vector in device memory to the host result vector in host memory
    printf("Copy output data from the CUDA device to the host memory\n");
    error = cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
    if(error != cudaSuccess)
    {
        fprintf(stderr, "Failed to copy vector C from device to host (error code %s)!\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }

    // Verify the result
    for (int i = 0; i < numElements; i++)
    {
        if (fabs(h_A[i] + h_B[i] - h_C[i]) > 1e-5)
        {
            fprintf(stderr, "Result verification failed at element %d!\n", i);
            exit(EXIT_FAILURE);
        }
    }
    printf("Test PASSED\n");

    // Free device global memory
    error = cudaFree(d_A);
    if (error != cudaSuccess)
    {
        fprintf(stderr, "Failed to free device vector A (error %s)!\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }

    error = cudaFree(d_B);
    if (error != cudaSuccess)
    {
        fprintf(stderr, "Failed to free device vector B (error %s)!\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }

    error = cudaFree(d_C);
    if (error != cudaSuccess)
    {
        fprintf(stderr, "Failed to free device vector C (error %s)!\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }

    // Free host memory
    free(h_A);
    free(h_B);
    free(h_C);

    printf("Done\n");
    return 0; // Could ise use the EXIT macro instead?
}