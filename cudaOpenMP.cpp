#include <helper_cuda.h>
#include <omp.h>
#include <stdio.h>

// nvcc -x cu -I ./include cudaOpenMP.cpp -o cudaOpenMP -Xcompiler -fopenmp

using namespace std;

// Add the constant b to every element of g_a, Launched with one thread per array element
__global__ void kernalAddConstant(int *g_a, const int b)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    g_a[idx] += b;
}

// Check if the output is correct
int correctResult(int *data, const int n, const int b)
{
    for (int i = 0; i < n; i++)
    {
        if (data[i] != i + b) { return 0; }
    }

    return 1;
}

int main(int argc, char *argv[])
{
    // Get the number of CUDA devices and CPU threads
    int number_of_gpus = 0;
    printf("%s Starting...\n\n", argv[0]);
    cudaGetDeviceCount(&number_of_gpus);
    if (number_of_gpus < 1)
    {
        printf("Yo got no CUDA devices dipshit\n");
        return 1;
    }

    // Print out the number of CPU threads and CUDA devices
    printf("Number of host CPUs:\t%d\n", omp_get_num_procs());
    printf("Number of CUDA devices:\t%d\n", number_of_gpus);
    for (int i = 0; i < number_of_gpus; i++) {
        cudaDeviceProp dprop;
        cudaGetDeviceProperties(&dprop, i);
        printf("   %d: %s\n", i, dprop.name);
    }
    printf("---------------------------\n");

    // Allocate and initialize the array on the CPU
    unsigned int n = number_of_gpus * 8192;
    unsigned int nbytes = n * sizeof(int);
    int *a = 0;
    int b = 3;
    a = (int *)malloc(nbytes);
    if (0 == a)
    {
        printf("Couldn't allocate CPU memory\n");
        return 1;
    }
    for (unsigned int i = 0; i < n; i++) { a[i] = i; }

    // Set the number of OpenMP threads to the number of CUDA devices
    omp_set_num_threads(16); //number_of_gpus
    #pragma omp parallel
    {
        // Get the CPU thread ID and the number of CPU threads
        unsigned int cpu_thread_id = omp_get_thread_num();
        unsigned int num_cpu_threads = omp_get_num_threads();

        // Set the CUDA device for this CPU thread
        int gpu_id = -1;
        checkCudaErrors(cudaSetDevice(cpu_thread_id % number_of_gpus));
        checkCudaErrors(cudaGetDevice(&gpu_id));
        printf("CPU thread %d (of %d) uses CUDA device %d\n", cpu_thread_id, num_cpu_threads, gpu_id);

        // Allocate device memory for this thread and copy the corresponding sub-array from host to device
        int *d_a = 0;
        int *sub_a = a + cpu_thread_id * n / num_cpu_threads;
        unsigned int nbytes_per_kernel = nbytes / num_cpu_threads;
        
        // Set the kernel launch configuration for this thread
        dim3 gpu_threads(128);
        dim3 gpu_blocks(n / (gpu_threads.x * num_cpu_threads));

        // Allocate device memory, copy the sub-array to the device, launch the kernel
        checkCudaErrors(cudaMalloc((void **)&d_a, nbytes_per_kernel));
        checkCudaErrors(cudaMemset(d_a, 0, nbytes_per_kernel));
        checkCudaErrors(cudaMemcpy(d_a, sub_a, nbytes_per_kernel, cudaMemcpyHostToDevice)); // cudaMemcpyHostToDevice where does that come from where is it initiated?
        kernalAddConstant<<<gpu_blocks, gpu_threads>>>(d_a, b); // what is b?
        
        // Copy the result back to the host and free device memory
        checkCudaErrors(cudaMemcpy(sub_a, d_a, nbytes_per_kernel, cudaMemcpyDeviceToHost));
        checkCudaErrors(cudaFree(d_a));
    }
    printf("---------------------------\n");

    // Where does cuda success come from?
    if (cudaSuccess != cudaGetLastError()) { printf("%s\n", cudaGetErrorString(cudaGetLastError())); }

    bool bResult = correctResult(a, n, b);

    if (a) { free(a); }

    exit(bResult ? EXIT_SUCCESS: EXIT_FAILURE);
}