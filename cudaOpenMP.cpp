#include <helper_cuda.h>
#include <omp.h>
#include <stdio.h>

// using namespace std;

__global__ void kernalAddConstant(int *g_a, const int b)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    g_a[idx] += b;
}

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
    int number_of_gpus = 0;
    printf("%s Starting...\n\n", argv[0]);

    cudaGetDeviceCount(number_of_gpus); // will need &
    if (number_of_gpus < 1)
    {
        printf("Yo got no CUDA devices dipshit\n");
        return 1;
    }

    printf("Number of host CPUs:\t%d\n", omp_get_num_procs());
    printf("Number of CUDA devices:\t%d\n", number_of_gpus);

    for (int i = 0; i < number_of_gpus; i++) {
        cudaDeviceProp dprop;
        cudaGetDeviceProperties(&dprop, i);
        printf("   %d: %s\n", i, dprop.name);
    }
    printf("---------------------------\n");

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



    omp_set_num_threads(number_of_gpus);
    #pragma omp parallel
    {
        unsigned int cpu_thread_id = omp_get_thread_num();
        unsigned int num_cpu_threads = omp_get_num_threads();


        int gpu_id = -1;
        checkCudaErrors(cudaSetDevice(cpu_thread_id % number_of_gpus));
        checkCudaErrors(cudaGetDevice(gpu_id)); // insert & here
        printf("CPU thread %d (of %d) uses CUDA device %d\n", cpu_thread_id, num_cpu_threads, gpu_id);

    }
}