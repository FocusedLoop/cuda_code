#include <stdio.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <helper_cuda.h>
#include <helper_functions.h>

// COMPILE WITH: 
// nvcc -x cu -I ./include cudaAsync.cpp -o asyncRunAPI
//
// RUN WITH:
// ./asyncRunAPI

__global__ void increment_kernel(int *global_data, int increment_value)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    global_data[idx] = global_data[idx] + increment_value;
}

bool correct_output(int *data, const int n, const int x)
{
    for (int i = 0; i < n; i++)
        if (data[i] != x) {
            printf("Error! data[%d] = %d, ref = %d\n", i, data[i], x);
            return false;
        }
    
        return true;
}

int main(int argc, char *argv[])
{
    int devId;
    cudaDeviceProp deviceProps;
    printf("[%s] - Starting\n", argv[0]);

    // Get cuda device and details
    devId = findCudaDevice(argc, (const char **)argv);
    checkCudaErrors(cudaGetDeviceProperties(&deviceProps, devId));
    printf("CUDA device [%s]\n", deviceProps.name);

    size_t n = 1024 * 1024 * 1024;
    size_t nbytes = n * sizeof(int);
    int value = 26;

    // Allocate host memory
    int *a;
    checkCudaErrors(cudaMallocHost((void **)&a, nbytes));
    memset(a, 0, nbytes);

    // Allocate device memory
    int *device_a;
    checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&device_a), nbytes));
    checkCudaErrors(cudaMemset(device_a, 255, nbytes));

    // Set kernel launch configuration
    dim3 threads = dim3(512, 1);
    dim3 blocks = dim3(n / threads.x, 1);

    // Create cuda event handles
    cudaEvent_t start, stop;
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

    StopWatchInterface *timer = NULL;
    sdkCreateTimer(&timer);
    sdkResetTimer(&timer);

    checkCudaErrors(cudaDeviceSynchronize());
    float gpu_time = 0.0f;

    // asynchronously issue work to the GPU (all to stream 0)
    checkCudaErrors(cudaProfilerStart());
    sdkStartTimer(&timer);
    cudaEventRecord(start, 0);
    cudaMemcpyAsync(device_a, a, nbytes, cudaMemcpyHostToDevice, 0);
    increment_kernel<<<blocks, threads, 0, 0>>>(device_a, value);
    cudaMemcpyAsync(a, device_a, nbytes, cudaMemcpyDeviceToHost, 0);
    cudaEventRecord(stop, 0);
    sdkStopTimer(&timer);
    checkCudaErrors(cudaProfilerStop());

    // Have CPU perform work while waiting
    unsigned long int counter = 0;
    while (cudaEventQuery(stop) == cudaErrorNotReady) {
        counter++;
    }
    checkCudaErrors(cudaEventElapsedTime(&gpu_time, start, stop));

    // Present results
    printf("Time spent executing by the GPU: %.2f\nTime spent by CPU in CUDA calls: %.2f\nCPU cycles while waiting: %lu\n", gpu_time, sdkGetTimerValue(&timer), counter);
    bool bFinalResults = correct_output(a, n, value);

    // Cleanup and release resources
    checkCudaErrors(cudaEventDestroy(start));
    checkCudaErrors(cudaEventDestroy(stop));
    checkCudaErrors(cudaFreeHost(a));
    checkCudaErrors(cudaFree(device_a));

    exit(bFinalResults ? EXIT_SUCCESS : EXIT_FAILURE);
}