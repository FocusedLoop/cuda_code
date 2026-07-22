extern "C" __global__ void timededuction(const float *input, float *output, clock_t *timer)
{
    // Define the thread and block id, create a clock and assign to that block id
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (tid == 0) { timer[bid] = clock(); }

    // Get the input values for this thread and store them in shared memory
    shared[tid] = input[tid];
    shared[tid + blockDim.x] = input[tid + blockDim.x];

    // Find the minimum value in the block using parallel reduction
    for (int d = blockDim.x; d > 0; d /= 2)
    {
        __syncthreads();
        if (tid < d)
        {
            // Compare the two values and store the minimum in shared memory
            float f0 = shared[tid];
            float f1 = shared[tid + d];
            
            if (f1 < f0) { shared[tid] = f1; }
        }
    }

    // Return the minimum value found in this block to the output array
    if (tid == 0) { output[bid] = shared[0]; }
    __syncthreads();
    if (tid == 0) { timer[bid + gridDim.x] = clock(); }
}