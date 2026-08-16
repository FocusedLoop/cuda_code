#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <thread>
#include <chrono>

// nvcc -x cu -I ./include waterSim.cpp -o waterSim

int WIDTH = 128;
int HEIGHT = 128;

enum Cell
{
    EMPTY = 0,
    WATER = 1,
    WALL = 2,
};

__global__ void simulateWater(const int* current, int* next, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    const int reach = 10;
    int leftDist = 0;
    int rightDist = 0;

    if (x >= width || y >= height) { return; }

    int index = y * width + x;
    next[index] = current[index];

    if (current[index] != WATER) { return; }

    // Try down
    if (y + 1 < height)
    {
        int below = (y + 1) * width + x;
        if (current[below] == EMPTY)
        {
            next[below] = WATER;
            next[index] = EMPTY;
            return;
        }
    }

    // Try down left
    if (x > 0 && y + 1 < height)
    {
        int downLeft = (y + 1) * width  + (x - 1);
        if (current[downLeft] == EMPTY)
        {
            next[downLeft] = WATER;
            next[index] = EMPTY;
            return;
        }
    }

    // Try down Right
    if (x + 1 < width && y + 1 < height)
    {
        int downRight = (y + 1) * width +  (x + 1);
        if (current[downRight] == EMPTY)
        {
            next[downRight] = WATER;
            next[index] = EMPTY;
            return;
        }
    }

    // Gravitate towards nearest EMPTY Cell bellow or WATER cell
    if (y + 1 < height)
    {
        // Check left
        for (int i = 2; i <= reach; ++i)
        {
            int nx = x - i;
            if (nx < 0) { break; }
            if (current[y * width + nx] == WALL) { break; }
            if (current[(y + 1) * width + nx] == EMPTY) { leftDist = i; break; }
        }

        // Check right
        for (int i = 2; i <= reach; ++i)
        {
            int nx = x + i;
            if (nx >= width) { break; }
            if (current[y * width + nx] == WALL) { break; }
            if (current[(y + 1) * width + nx] == EMPTY) { rightDist = i; break; }
        }
    }

    bool goLeft  = leftDist  > 0 && (rightDist == 0 || leftDist  <= rightDist);
    bool goRight = rightDist > 0 && (leftDist  == 0 || rightDist <  leftDist);

    // Try left
    if (goLeft && x > 0)
    {
        int left = y * width + (x - 1);
        if (current[left] == EMPTY)
        {
            next[left] = WATER;
            next[index] = EMPTY;
            return;
        }
    }

    // Try Right
    if (goRight && x + 1 < width)
    {
        int right = y * width + (x + 1);
        if (current[right] == EMPTY)
        {
            next[right] = WATER;
            next[index] = EMPTY;
            return;
        }
    }
}

const int VIEW_WIDTH = 40;
const int VIEW_HEIGHT = 40;

// Downsample the grid into a character ramp and repaint in place
void render(const int* grid, int width, int height)
{
    static const char ramp[] = " .:-=+*#%@";

    std::string out;
    out.reserve((VIEW_WIDTH + 1) * VIEW_HEIGHT + 8);
    out += "\033[H";

    for (int viewY = 0; viewY < VIEW_HEIGHT; ++viewY)
    {
        int y0 = viewY * height / VIEW_HEIGHT;
        int y1 = (viewY + 1) * height / VIEW_HEIGHT;

        for (int viewX = 0; viewX < VIEW_WIDTH; ++viewX)
        {
            int x0 = viewX * width / VIEW_WIDTH;
            int x1 = (viewX + 1) * width / VIEW_WIDTH;

            int water = 0;
            int wall = 0;
            int total = 0;

            for (int y = y0; y < y1; ++y)
            {
                for (int x = x0; x < x1; ++x)
                {
                    int cell = grid[y * width + x];
                    if (cell == WATER) { ++water; }
                    else if (cell == WALL) { ++wall; }
                    ++total;
                }
            }

            if (wall > 0) { out += '#'; }
            else if (water > 0) { out += ramp[1 + water * 8 / total]; }
            else { out += ' '; }
        }
        out += '\n';
    }

    std::cout << out << std::flush;
}

int main()
{
    const size_t bytes = WIDTH * HEIGHT * sizeof(int);
    int* hostGrid = new int [WIDTH * HEIGHT]{};

    // Place water at top
    for (int x = 50; x < 80; ++x) { hostGrid[10 * WIDTH + x] = WATER; }
    
    // Place water at floor
    for (int x = 0; x < WIDTH; ++x) { hostGrid[(HEIGHT - 1) * WIDTH + x] = WALL; }

    // One wall across the middle
    for (int y = 70; y < 73; ++y)
    {
        for (int x = 38; x < 71; ++x) { hostGrid[y * WIDTH + x] = WALL; }
    }

    int* deviceCurrent;
    int* deviceNext;
    cudaMalloc(&deviceCurrent, bytes);
    cudaMalloc(&deviceNext, bytes);
    cudaMemcpy(deviceCurrent, hostGrid, bytes, cudaMemcpyHostToDevice);

    dim3 threads(16, 16);
    dim3 blocks((WIDTH + threads.x - 1) / threads.x, (HEIGHT + threads.y - 1) / threads.y);

    std::cout << "\033[2J"; // clear screen

    for (int frame = 0; frame < 1000; ++frame)
    {
        simulateWater<<<blocks, threads>>>(deviceCurrent, deviceNext, WIDTH, HEIGHT);
        cudaDeviceSynchronize();

        // Swap buffers
        int* temp = deviceCurrent;
        deviceCurrent = deviceNext;
        deviceNext = temp;

        cudaMemcpy(hostGrid, deviceCurrent, bytes, cudaMemcpyDeviceToHost);
        render(hostGrid, WIDTH, HEIGHT);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }

    cudaMemcpy(hostGrid, deviceCurrent, bytes, cudaMemcpyHostToDevice);
    cudaFree(deviceCurrent);
    cudaFree(deviceNext);
    delete[] hostGrid;
}
